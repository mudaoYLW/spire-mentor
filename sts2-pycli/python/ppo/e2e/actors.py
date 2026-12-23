"""e2e rollout worker：管理 `n_envs` 个 `ppo.e2e.env.E2EEnv` 环境槽位（env slots），并在 CPU 上执行 tokenization。

每个槽位连续游玩各个 segment。由 `ppo.e2e.practice.SegmentSource` 决定下一个 segment：
当该槽位在 learner 的决策时钟下属于 practice slot 且存在激活的 cell 时，运行 practice
segment（plan §3.3）；否则运行完整 campaign 对局（`E2EEnv(seed)`，内部通过
`ppo.e2e.factory.new_run` 构造对局）。完整对局会向 worker 的 practice 队列输送捕获快照。
每个槽位拥有各自绑定到 worker 共享 `PracticeQueues` 上的 `SegmentSource`，从而各自维护
独立的 run-seed 序列。

worker 双工管道（duplex pipe）通信协议（使用 spawn 上下文；worker 代码驻留于此模块，
绝不放在 `python -c` 中）：

* worker -> learner：`("obs", wid, meta, r_prev, rows, extra, ends)`。每轮为每个 env
  slot 产生一条存储决策。`meta[i]` 为 `META_COLS`（int64）；`r_prev[i]` 是环境刚刚分配给
  同一 segment 中 `t - 1` 行的奖励（`E2EDecision.reward`；`t == 0` 时忽略）。`rows` 是
  本轮的 `contracts` 行批次（SCHEMA.md section 9），由 WP3b 的 tokenizer（`tokens.encode`、
  `tokens.row_batch`）构建：`run_uid` 为下述 segment uid，`t` 为该行在 segment 内的索引，
  `cell` 为 practice cell，`bootstrap` 标识 practice segment 的仅价值结束行；acting-time
  字段保留默认值（由 learner 填充）。战斗 `S_ctx` 块携带 combat teacher 的 RareMap
  （`cfg["teacher_rare"]`），使 teacher 可直接从行中读取输入（X-C）。`extra` 包含 worker
  的 `stamps`（wheel 与 py_src；learner 会拒绝 stamps 与自身不一致的 worker 批次），
  每隔 64 轮附带 worker 计数器（`stats`：practice 队列与 segment sources），并在 learner
  请求时附带 `feats`（OOC 行的 `run_teacher_features`），其余情况为 None。`ends` 保存自
  上次消息以来结束的每个 segment 的字典（`end_record`）；practice segment 的仅价值
  bootstrap 行（`meta.boot`）及其结束记录随同一条消息发出。
* learner -> worker：`("act", [每行的合并类别索引], info)` 或 `("stop",)`。
  `info["decisions"]` 为 learner 的决策时钟（用于驱动 practice 调度、队列过期时间，
  以及在 mix lane 中决定每局新 run 的角色：`cfg["mix"]`、`mix.draw_character`）；
  `info["feats"]` 指示是否需要生成 run teacher 的输入特征。

run seed 遵循 #1081 的槽位布局（plan §3.1 "Other seeds"）：
`run_seed_base + 7 * start_it + (wid * n_envs + slot) * 100,000 + run count`。
segment uid（行批次中的 `run_uid`）由 learner 分配，跨会话唯一：
`(session << 48) | (wid << 40) | (slot << 24) | segment count`，其中 `session` 是
learner 启动时的迭代号。断点续训的 learner 会保留未完结的暂存行（held rows），因此
新对局绝不能复用暂存对局的 uid；env 自带的 `run_uid`（即 run seed）不具备该性质。

环境外部发生故障时的处理遵循环境自身规则（`env.ends_segment`，GH #1097 A2）：在启动
segment 期间（构造 env 与 run、practice 启动、env 的首次 `run.reset()`）、tokenizer
读取决策期间（调用 Rust getters）或环境 step 期间发生的异常或 Rust panic（`BaseException`）
都会将该 segment 结束为一条错误记录（`error/<type>`）；启动连续失败上限为
`MAX_START_FAILS` 次。`sts2_client.GameVersionMismatch`（进程或引擎 build 错误，所有
segment 都会以同样方式失败）、`KeyboardInterrupt`、`SystemExit` 及其他所有
`BaseException` 会直接终止 worker，并由 learner 报告为 worker 死亡。

样本行通过对每个 `env.E2EDecision` 调用 `tokens.encode(d)` 生成：使用环境自身的意图日志
与战斗视图，以及当前打开选择界面的已选项（`d.sel`）。WP3b 的测试会校验其结果与环境驱动
`tokens.Tokenizer` 的路径（`EnvConfig.tokenizer`）完全一致。每当槽位开始新 segment 时，
会从 tokenizer 的 run-static 缓存中清除其上一局的条目，以免已结束对局的 RunManager 无法
释放；其他槽位的缓存条目保持不变。
"""

from __future__ import annotations

import os
import signal
import sys
import time
import traceback
from collections import Counter
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

META_COLS = (
    "slot",
    "uid",
    "t",
    "is_combat",
    "dtype",
    "cell",
    "unit_kind",
    "unit_idx",
    "n_classes",
    "boot",
    "practice",
)
M = {k: i for i, k in enumerate(META_COLS)}
UNIT_KIND = {"fight": 0, "act": 1}
#: worker 放弃前允许连续启动 segment 失败的最大次数（超过则视为引擎异常）。
MAX_START_FAILS = 20
#: segment uid 的位域布局。
UID_SESSION_SHIFT, UID_WID_SHIFT, UID_SLOT_SHIFT = 48, 40, 24
UID_SESSION_MASK = (1 << 14) - 1


def run_seed(cfg: dict[str, Any], wid: int, slot: int, count: int) -> int:
    return (
        int(cfg["run_seed_base"])
        + 7 * int(cfg["start_it"])
        + (wid * int(cfg["n_envs"]) + slot) * 100_000
        + int(count)
    )


def segment_uid(session: int, wid: int, slot: int, count: int) -> int:
    if not (0 <= wid < 256 and 0 <= slot < 1 << 16 and 0 <= count < 1 << 24):
        raise ValueError(f"segment uid out of range: wid {wid} slot {slot} count {count}")
    return (
        ((int(session) & UID_SESSION_MASK) << UID_SESSION_SHIFT)
        | (wid << UID_WID_SHIFT)
        | (slot << UID_SLOT_SHIFT)
        | count
    )


F9_SAMPLES = 8  # 单条结束记录携带的 F9 违规文本条数（`E2EEnv.f9_violations` 保留同等上限）
F9_SAMPLE_CHARS = 600


def f9_samples(env: Any) -> list[str]:
    """提取某 segment 对应 env 的前若干条 F9 违规文本（`E2EEnv.f9_violations`），截断至
    结束记录可携带的长度：配合 seed 可定位哪条不变量在何处被破坏。"""
    return [str(v)[:F9_SAMPLE_CHARS] for v in (getattr(env, "f9_violations", None) or [])][
        :F9_SAMPLES
    ]


def end_record(
    uid: int,
    slot: int,
    t_last: int,
    term: Any,
    kind: str,
    cell: str | None,
    stamps: dict[str, Any],
    *,
    f9_texts: list[str] | None = None,
    character: str | None = None,
    forced_card: str | None = None,
    human_start: dict[str, Any] | None = None,
    fallback: bool = False,
) -> dict[str, Any]:
    """从 `E2ETerminal` 提取 learner 所需字段（仅包含基础类型）。`f9_texts` 为该 segment
    的前若干条 F9 违规文本（`f9_samples`）；`character` 为该 segment 对局的角色
    （`E2EEnv.character`：mix lane 中各局角色不同，`ppo.e2e.mix`）；`forced_card` 为
    强制起始牌（GH #1541，`ppo.e2e.forced`），普通对局为 None；`human_start` 为其真人
    中途开局（`ppo.e2e.human`），记录中只保留其 key 和 act。"""
    counts = dict(term.counts) if term.counts is not None else {}
    return {
        "uid": uid,
        "slot": slot,
        "t_last": int(t_last),
        "r_last": float(term.reward),
        "outcome": str(term.outcome),
        "won": bool(term.won),
        "cap": term.cap,
        "floor": int(term.floor),
        "act": int(term.act),
        "bosses": int(term.bosses),
        "reached_boss2": bool(term.reached_boss2),
        "rows": int(term.rows),
        "steps": int(term.steps),
        "seed": int(term.seed),
        "kind": kind,
        "cell": cell,
        "fallback": bool(fallback),
        "character": character,
        "forced_card": forced_card,
        "human_key": human_start["key"] if human_start else None,
        "human_act": int(human_start["act"]) if human_start else None,
        "error": term.error,
        "total_reward": float(term.total_reward),
        "unassigned_reward": float(term.unassigned_reward),
        "f9_checks": int(counts.get("f9/checks", 0)),
        "f9_violations": int(counts.get("f9/violations", 0)),
        "f9_samples": list(f9_texts or []),
        "unknown": int(counts.get("unknown", 0)),
        "fights": int(sum(v for k, v in counts.items() if str(k).startswith("fights/"))),
        "counts": {str(k): int(v) for k, v in counts.items()},
        **stamps,
    }


_RUN_FEATURES: list[Any] = []


def run_teacher_features(d: Any, *, honest: bool = False) -> Any:
    """在 worker 侧构造 OOC 决策对应的 run teacher 输入特征：对原始 `run_obs`（R2 与 R3
    评测所用口径）调用 `featurize_row`；若开启 `honest`，则改用
    `contracts.honest_obs(run_obs)`（SCHEMA.md 开放问题 15 的回退方案，对应 learner 的
    `run_teacher_honest`）。与使用相同 `honest_previews` 的
    `teachers.RunTeacher.featurize_decision` 产出完全一致的特征。"""
    from ppo.encoder import featurize_row

    from . import contracts as C

    if not _RUN_FEATURES:
        from ppo import schema

        from .teachers import RUN_FEATURES

        _RUN_FEATURES.append(schema.parse_features(RUN_FEATURES))
    obs = C.honest_obs(d.run_obs) if honest else d.run_obs
    return featurize_row(obs, d.actions, d.metrics, features=_RUN_FEATURES[0])


def error_record(
    uid: int,
    slot: int,
    t_last: int,
    kind: str,
    cell: str | None,
    err: str,
    stamps: dict[str, Any],
    etype: str | None = None,
    *,
    env_counts: Mapping[str, int] | None = None,
    seed: int = -1,
    f9_texts: list[str] | None = None,
    character: str | None = None,
) -> dict[str, Any]:
    """记录由 worker 自身异常终止的 segment（发生在 env 之外；env 内部异常会自行产出
    `error` 终态）；`etype` 会记入 `error/<etype>`，与 env 记录错误原因的命名一致。
    `env_counts` 和 `seed` 取自该 segment 已有的 env 状态（`E2EEnv.counts`、
    `E2EEnv.seed`），以确保出错前采样到的 F9 违规仍能上报给 learner，且可用 seed 复现；
    `character` 为该局角色（尚未构造 env 时为 None）。"""
    counts: Counter = Counter({str(k): int(v) for k, v in (env_counts or {}).items()})
    if etype:
        counts[f"error/{etype}"] += 1
    return {
        "uid": uid,
        "slot": slot,
        "t_last": int(t_last),
        "r_last": 0.0,
        "outcome": "error",
        "won": False,
        "cap": None,
        "floor": 0,
        "act": 0,
        "bosses": 0,
        "reached_boss2": False,
        "rows": int(t_last + 1),
        "steps": 0,
        "seed": int(seed),
        "kind": kind,
        "cell": cell,
        "character": character,
        "error": err,
        "total_reward": 0.0,
        "unassigned_reward": 0.0,
        "f9_checks": int(counts.get("f9/checks", 0)),
        "f9_violations": int(counts.get("f9/violations", 0)),
        "f9_samples": list(f9_texts or []),
        "unknown": int(counts.get("unknown", 0)),
        "fights": int(sum(v for k, v in counts.items() if k.startswith("fights/"))),
        "counts": dict(counts),
        **stamps,
    }


def _snap_hp(rm: Any) -> tuple[int, int] | None:
    """读取 RunManager 的 (current_hp, max_hp)；无法读取时返回 None。"""
    if rm is None:
        return None
    hp = getattr(rm, "current_hp", None)
    mhp = getattr(rm, "max_hp", None)
    if hp is None or mhp is None:
        return None
    return int(hp), max(1, int(mhp))


class Slot:
    """单个 env 槽位：持有其 segment source、待处理决策以及当前 segment 的状态账本。"""

    def __init__(self, wid: int, k: int, source: Any) -> None:
        self.wid, self.k = wid, k
        self.source = source
        self.count = -1  # 已启动的 segment 计数（uid 计数器）
        self.env: Any = None
        self.d: Any = None  # 待处理的 E2EDecision 或 E2ETerminal；None 表示重新开局
        self.uid = -1
        self.t = 0
        self.kind = "run"
        self.cell: str | None = None
        self.fallback = False
        self.t0 = time.time()
        # 开启失败/重伤优先重打时，记录当前进行中的精英/Boss 战前快照：(entry, entry_hp, entry_max_hp, seen_combat)
        self.pending_cap: tuple[Any, int, int, bool] | None = None


def _char(env: Any) -> dict[str, str]:
    """构造动作日志记录的 `extra` 角色字段（供 `actionlog._segment_env` 按原角色回放）：
    仅当 env 对局的角色与进程默认角色不同时才写入（mix lane 对局），以保持单角色 lane 的
    日志格式不变；同时写入 forced run 的 `forced_card`。"""
    from . import factory

    c = getattr(env, "character", None)
    out = {} if c is None or c == factory.CHARACTER else {"character": str(c)}
    # GH #1541：forced run 的指定卡牌，回放时会将其加入初始牌组。
    if card := getattr(env, "forced_card", None):
        out["forced_card"] = str(card)
    # 完整记录真人中途开局：回放时无需依赖题库即可重建（`ppo.e2e.human`）。
    if start := getattr(env, "human_start", None):
        out["human_start"] = dict(start)
    return out


def _seeds(cfg: dict[str, Any], wid: int, slot: int) -> Iterator[int]:
    n = 0
    while True:
        yield run_seed(cfg, wid, slot, n)
        n += 1


def _group_seeds(cfg: dict[str, Any], wid: int, group: int) -> Iterator[int]:
    """在同一 worker 内按 `group` 份连续分发相同 run seed（同种子分组 RLOO/GRPO），
    所有槽位共享该迭代器以零等待同步起局。续训时按每轮槽位组数步进，避免重播旧局种子。"""
    stride = max(1, -(-int(cfg.get("n_envs", 1)) // max(1, group)))
    n = int(cfg.get("start_it", 0)) * stride
    while True:
        s = run_seed(cfg, wid, 0, n)
        for _ in range(group):
            yield s
        n += 1


def worker_main(wid: int, conn: Any, cfg: dict[str, Any]) -> None:
    import faulthandler

    faulthandler.enable()  # 原生崩溃时仍保留调用栈追踪
    # learner 负责处理 SIGINT/SIGTERM 并主动发送 `("stop",)` 停止 worker；
    # 若 learner 意外退出，worker 会感知到管道关闭。
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    os.environ.setdefault("RAYON_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from ppo.wheel_guard import python_source_digest, wheel_identity

    from . import contracts as C
    from . import tokens as TK
    from .env import E2EDecision, EnvConfig, ends_segment
    from .forced import ForcedCfg
    from .human import HumanCfg
    from .mix import MixCfg
    from .practice import PracticeQueues, SegmentSource
    from .rsenv import RsDecision, raw_row_batch, tok_of

    stamps = {"wheel": wheel_identity(), "py_src": python_source_digest()}
    # 动作日志（plan §3.2，评审发现 ENVR-1）：本 worker 结束的每个 segment 都会提交给
    # `actionlog.LogSink`，其会保留双 Boss 第二个 Boss、达到步数上限、报错以及 2% 的常规对局。
    sink = None
    if cfg.get("action_log_dir"):
        from .actionlog import LogSink

        sink = LogSink(
            cfg["action_log_dir"],
            worker=wid,
            seed=(int(cfg["seed"]) * 1_000_003 + int(cfg["start_it"])) & 0xFFFFFFFF,
        )
    rare = None
    if cfg.get("teacher_rare"):
        from ppo.combat_ctx.data import RareMap

        rare = RareMap.from_json(cfg["teacher_rare"])
    session = int(cfg["start_it"])
    clock = {"decisions": int(cfg["start_decisions"])}
    want = {"feats": False}
    queues = PracticeQueues(
        worker=wid,
        seed=(int(cfg["seed"]) * 1_000_003 + int(cfg["start_it"])) & 0xFFFFFFFF,
        enabled=bool(cfg["practice"]),
        mix=cfg.get("practice_mix") or None,
    )
    honest = bool(cfg.get("run_teacher_honest"))

    def feats_of(d: Any) -> Any:
        return run_teacher_features(d, honest=honest)

    n_envs = int(cfg["n_envs"])
    rust = bool(cfg.get("rust_env"))
    rust_rare = None
    if rust and cfg.get("teacher_rare"):
        import sts2_rs

        rust_rare = sts2_rs.E2eRareMap(cfg["teacher_rare"])
    distill_rare = None
    if rust and cfg.get("distill_shadow") and cfg.get("distill_rare"):
        import sts2_rs

        distill_rare = sts2_rs.E2eRareMap(cfg["distill_rare"])
    env_cfg = EnvConfig(
        f9_tolerate=tuple(cfg.get("f9_tolerate") or ()),
        rust=rust,
        rust_rare=rust_rare,
        distill_shadow=tuple(cfg.get("distill_shadow") or ()),
        distill_rare=distill_rare,
    )
    # 全角色 lane（GH #1197）：每局完整对局在 learner 的决策时钟下抽取角色
    # （`mix.draw_character`）；为 None 时使用进程默认角色。
    mix_cfg = MixCfg.from_dict(cfg["mix"]) if cfg.get("mix") else None
    # GH #1541：按一定比例让完整对局以一张从未选过的卡牌开局（`forced.draw_forced`）。
    forced_cfg = ForcedCfg.from_dict(cfg["forced"]) if cfg.get("forced") else None
    # 按一定比例让完整对局从真人玩家的中途状态开局（`human.draw_start`）。
    human_cfg = HumanCfg.from_dict(cfg["human"]) if cfg.get("human") else None

    def now() -> int:
        return clock["decisions"]

    seed_group = max(1, int(cfg.get("seed_group", 1)))
    shared_seeds = _group_seeds(cfg, wid, seed_group) if seed_group > 1 else None
    slots = [
        Slot(
            wid,
            k,
            SegmentSource(
                queues,
                shared_seeds if shared_seeds is not None else _seeds(cfg, wid, k),
                n_slots=n_envs,
                cfg=env_cfg,
                clock=now,
                mix=mix_cfg,
                forced=forced_cfg,
                human=human_cfg,
                fallback_seeds=_seeds(cfg, wid, k + n_envs) if shared_seeds is not None else None,
            ),
        )
        for k in range(n_envs)
    ]
    if queues.prioritized:
        for slot_item in slots:

            def _bind_on_entry(slot_obj: Slot) -> Any:
                def _on_entry(entry: Any) -> None:
                    if slot_obj.pending_cap is not None:
                        slot_obj.pending_cap[0].pending = False
                    entry.pending = True
                    hp_pair = _snap_hp(entry.cap.snap)
                    ehp, emhp = hp_pair if hp_pair is not None else (0, 1)
                    slot_obj.pending_cap = (entry, ehp, emhp, False)

                return _on_entry

            slot_item.source.on_entry = _bind_on_entry(slot_item)
    fails = {"start": 0}
    counters: Counter = Counter()
    rounds = 0

    def start(s: Slot) -> None:
        s.count += 1
        s.uid = segment_uid(session, wid, s.k, s.count)
        s.t = 0
        s.t0 = time.time()
        if s.pending_cap is not None:
            s.pending_cap[0].pending = False
        s.pending_cap = None
        # tokenizer 的 run-static 缓存以 RunManager 标识（`id(d.rm)`：E2EDecision 没有
        # `run_key`）为键并持有其引用。此处仅清除本槽位上一局的缓存条目，保证其他槽位的
        # 缓存保持预热，同时缓存中每个槽位最多保留一局。
        old = s.env
        s.env, s.kind, s.cell, s.fallback = None, "run", None, False
        if old is not None and not getattr(old, "rust", False):
            TK.clear_cache(id(old.rm))
        s.env = s.source.next(s.k, clock["decisions"])
        seg = s.env.segment
        s.kind, s.cell = seg.kind, seg.cell
        s.fallback = bool(getattr(s.source, "last_fallback", False))
        s.d = s.env.reset()

    # 尚未发送的 segment 结束记录；step 报错会暂存于此并随下一轮一并发出。
    ends: list[dict[str, Any]] = []
    slot = None
    if cfg.get("shm_rounds"):
        from multiprocessing import util as mp_util

        from .roundshm import RoundSlot

        slot = RoundSlot(owner=os.getppid())  # 以 learner 进程命名（供 `rowstore.sweep` 清理）
        mp_util.Finalize(slot, slot.close, exitpriority=10)  # 循环抛出异常退出时也确保关闭

    def log_end(s: Slot, term: Any) -> None:
        """将已结束的 segment 提交给动作日志。日志写入失败（如磁盘满）仅计入
        `log_errors`，绝不视为 segment 错误。"""
        if sink is None:
            return
        try:
            sink.offer(term, extra={"uid": s.uid, "decisions": clock["decisions"], **_char(s.env)})
        except BaseException as ex:
            if not ends_segment(ex):
                raise
            counters["log_errors"] += 1

    def fail(s: Slot, t_last: int) -> None:
        counters["errors"] += 1
        if s.pending_cap is not None:
            s.pending_cap[0].pending = False
        s.pending_cap = None
        err, ex = traceback.format_exc(limit=8), sys.exc_info()[1]
        etype = type(ex).__name__ if ex is not None else None
        env = s.env  # 在 env 创建之前就失败时为 None
        if sink is not None and hasattr(env, "log_idx") and not getattr(env, "_done", False):
            # 截至目前的决策序列可重放到出错的决策点（#1097）：予以保留。
            try:
                from .actionlog import worker_error_record

                sink.write(
                    worker_error_record(
                        env, err, extra={"uid": s.uid, "etype": etype, **_char(env)}
                    )
                )
            except BaseException as lex:
                if not ends_segment(lex):
                    raise
                counters["log_errors"] += 1
        ends.append(
            error_record(
                s.uid,
                s.k,
                t_last,
                s.kind,
                s.cell,
                err,
                stamps,
                etype,
                env_counts=getattr(env, "counts", None),
                seed=int(getattr(env, "seed", -1)),
                f9_texts=f9_samples(env),
                character=getattr(env, "character", None),
            )
        )
        s.d = None

    while True:
        toks: list[Any] = []
        all_raw = rust
        uids: list[int] = []
        ts: list[int] = []
        cells: list[int] = []
        boots: list[bool] = []
        metas: list[tuple[int, ...]] = []
        r_prev: list[float] = []
        feats: list[Any] = []
        t_idx: list[int] = []  # 带有蒸馏 shadow 行的位置索引（对应 `toks` 中的下标）
        t_toks: list[Any] = []
        for s in slots:
            while True:
                if s.d is None:
                    try:
                        start(s)
                        fails["start"] = 0
                    except BaseException as ex:  # Rust panic 属于 BaseException
                        if not ends_segment(ex):  # 版本不匹配或进程中断
                            raise
                        fails["start"] += 1
                        if fails["start"] > MAX_START_FAILS:
                            raise
                        fail(s, -1)
                        continue
                d = s.d
                if not isinstance(d, (E2EDecision, RsDecision)):  # E2ETerminal 终态
                    if s.pending_cap is not None and s.kind == "run":
                        entry, entry_hp, entry_max_hp, _ = s.pending_cap
                        s.pending_cap = None
                        if d.outcome != "error" and d.cap is None:
                            if not d.won:
                                queues.mark_outcome(entry, lost=True, hp_loss_frac=1.0)
                            else:
                                cur = getattr(s.env, "hp_pair", None)
                                if cur is None:
                                    cur = _snap_hp(getattr(s.env, "rm", None))
                                loss = (
                                    max(0, entry_hp - cur[0]) / max(1, entry_max_hp)
                                    if cur is not None
                                    else 0.0
                                )
                                queues.mark_outcome(entry, lost=False, hp_loss_frac=loss)
                        else:
                            entry.pending = False
                    ends.append(
                        end_record(
                            s.uid,
                            s.k,
                            s.t - 1,
                            d,
                            s.kind,
                            s.cell,
                            stamps,
                            f9_texts=f9_samples(s.env),
                            character=getattr(s.env, "character", None),
                            forced_card=getattr(s.env, "forced_card", None),
                            human_start=getattr(s.env, "human_start", None),
                            fallback=s.fallback,
                        )
                    )
                    log_end(s, d)
                    s.d = None
                    continue
                if s.pending_cap is not None and s.kind == "run":
                    entry, entry_hp, entry_max_hp, seen_combat = s.pending_cap
                    if d.is_combat:
                        if not seen_combat:
                            s.pending_cap = (entry, entry_hp, entry_max_hp, True)
                    elif seen_combat and entry.cap.cell != "BOSS_ACT3_DOUBLE":
                        s.pending_cap = None
                        cur = getattr(s.env, "hp_pair", None)
                        if cur is None:
                            cur = _snap_hp(getattr(s.env, "rm", None))
                        loss = (
                            max(0, entry_hp - cur[0]) / max(1, entry_max_hp)
                            if cur is not None
                            else 0.0
                        )
                        queues.mark_outcome(entry, lost=False, hp_loss_frac=loss)
                try:
                    if rust and isinstance(d, RsDecision):
                        tk = d.raw_tok
                        n_cls = len(tk["cls_tok"]) >> 1
                    else:
                        all_raw = False
                        tk = d.tok if rust else TK.encode(d, rare=rare, priv=True)
                        n_cls = tk.n_classes
                    if n_cls != d.n_classes:
                        raise C.SchemaError(f"{n_cls} token classes for {d.n_classes}")
                    f = feats_of(d) if (want["feats"] and not d.is_combat) else None
                except BaseException as ex:  # tokenizer 的 getters 会调用 Rust
                    if not ends_segment(ex):
                        raise
                    fail(s, s.t - 1)
                    continue
                unit_kind, unit_idx = d.unit
                metas.append(
                    (
                        s.k,
                        s.uid,
                        s.t,
                        int(d.is_combat),
                        int(d.dtype),
                        int(d.cell),
                        UNIT_KIND[unit_kind],
                        int(unit_idx),
                        int(d.n_classes),
                        int(bool(d.bootstrap)),
                        int(s.kind == "practice"),
                    )
                )
                r_prev.append(float(d.reward))
                toks.append(tk)
                uids.append(s.uid)
                ts.append(s.t)
                cells.append(int(d.cell))
                boots.append(bool(d.bootstrap))
                feats.append(f)
                tt = getattr(d, "tok_t", None)
                if tt is not None:
                    t_idx.append(len(toks) - 1)
                    t_toks.append(tt)
                s.t += 1
                if d.bootstrap:  # practice segment 的仅价值结束行
                    ends.append(
                        end_record(
                            s.uid,
                            s.k,
                            s.t - 1,
                            s.env.terminal,
                            s.kind,
                            s.cell,
                            stamps,
                            f9_texts=f9_samples(s.env),
                            character=getattr(s.env, "character", None),
                            forced_card=getattr(s.env, "forced_card", None),
                            human_start=getattr(s.env, "human_start", None),
                            fallback=s.fallback,
                        )
                    )
                    log_end(s, s.env.terminal)
                break
        stats = None
        if rounds % 64 == 0:
            src: Counter = Counter()
            for s in slots:
                src.update(s.source.stats)
            stats = {
                "practice": dict(queues.stats),
                "sources": dict(src),
                "worker": dict(counters),
                "cells": {c: queues.size(c) for c in C.CELLS},
                "actions": None
                if sink is None
                else {
                    "records": sink.records,
                    "bytes": sink.written,
                    "dropped": sink.dropped,
                    "full": bool(sink.full),
                },
            }
        extra = {"feats": feats if want["feats"] else None, "stats": stats, "stamps": stamps}
        if t_toks:
            # GH #1197：供 learner 蒸馏 teacher 打分的 chars-off shadow 行，每行对应本轮
            # 批次中 `idx` 位置的行（拥有相同的 run uid 和 t）。
            extra["distill"] = {
                "idx": np.asarray(t_idx, np.int64),
                "rb": TK.row_batch(
                    t_toks, run_uid=[uids[i] for i in t_idx], t=[ts[i] for i in t_idx]
                ),
            }
        if all_raw:
            rb = raw_row_batch(toks, run_uid=uids, t=ts, cell=cells, bootstrap=boots)
        else:
            rb = TK.row_batch(
                [tok_of(x) if isinstance(x, dict) else x for x in toks],
                run_uid=uids,
                t=ts,
                cell=cells,
                bootstrap=boots,
            )
        if cfg.get("compact_rows"):  # learner 存储、推理与训练均直接使用紧凑行格式
            rb = C.compact_rows(rb, verify=(rounds == 0))
        if slot is not None:  # `shm_rounds`：通过共享内存引用传递行数据（`roundshm`）
            rb = slot.write(rb)
        rounds += 1
        sent, ends = ends, []
        conn.send(
            (
                "obs",
                wid,
                np.asarray(metas, np.int64).reshape(-1, len(META_COLS)),
                np.asarray(r_prev, np.float64),
                rb,
                extra,
                sent,
            )
        )
        msg = conn.recv()
        if msg[0] == "stop":
            if slot is not None:
                slot.close()
            conn.close()
            return
        _, acts, info = msg
        clock["decisions"] = int(info["decisions"])
        want["feats"] = bool(info.get("feats"))
        if rust and want["feats"]:
            raise RuntimeError(
                "rust_env workers cannot make the run teacher's features (rsenv rows carry "
                "no run_obs): run with --rust-env false while the run teacher is on"
            )
        for s, a in zip(slots, acts, strict=True):
            d = s.d
            if d.bootstrap:
                s.d = None  # 该 segment 已在此行结束，其结束记录已随本轮发送
                continue
            try:
                s.d = s.env.step(int(a))
            except BaseException as ex:
                if not ends_segment(ex):
                    raise
                fail(s, s.t - 1)  # 结束记录将随下一轮一并发送
