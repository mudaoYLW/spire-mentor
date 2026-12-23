"""基于 student 自身对局的练习机制（practice，plan §3.3，WP2）。支持开关控制：
practice 在裁切顺序中排在最前，也可能在重启后才接入，因此当 worker 设置
`enabled=False` 时只玩完整对局（full runs），其余行为保持不变。

**捕获（Capture）。** 完整对局在每次 Move 进入精英房或 Boss 房之前，会向
`PracticeQueues.add` 递交一个 `env.Capture`：即 Move 之前拍下的 `rm.clone()`
加上该 Move 本身。共有 6 个 cell，命名同 `contracts.CELLS`：`ELITE_ACT1..3`、
`BOSS_ACT1`、`BOSS_ACT2` 以及 `BOSS_ACT3_DOUBLE`（在双 Boss 的第一个 Boss 前捕获；
第二个 Boss 不单设 cell，打赢第一个 Boss 的双 Boss 练习段会自然继续训练第二个 Boss）。
每个 worker 为每个 cell 维护一个长度为 32 的先进先出（FIFO）队列；每条记录在捕获后
经过 50M 次决策或被启动 4 次后过期。

**启动（Start）。** 执行 `clone`、`reseed_run(s)`（仅重置 run RNG，见
run_manager.rs:1955-1958），随后执行该 Move。`s` 通过每个 worker 独立的 PCG64 从
600,000,000-639,999,999 中抽取。遭遇的敌人组合不变（房间在前面已经生成），但抽牌
顺序、敌人 AI 和战利品奖励会重新随机。

**结束（End）。** 双 Boss 练习段会一直玩到对局真正结束。其他所有练习段都在其首个
OOC 决策处结束，并将该决策产出一次作为仅用于价值估计的 bootstrap 行
（`E2EDecision.bootstrap`）。

**调度（Schedule）**（从 T0 起在 0-2B 次决策上线性插值）：worker 中有 40% -> 25%
的 env slots 运行 practice；在 practice 启动中，40% -> 75% 为 Boss；Boss 内部分布
为 65% 双 Boss、20% Act 2、15% Act 1；精英按 Act 分布为 20/40/40。某 cell 在队列
条目数 >= 8 时视为激活（active）；未激活的 cell 会回退到同类型的低一阶 cell
（Act 3 -> Act 2 -> Act 1），若仍不可用则回退为完整对局。每次回退都会计数。

口径说明（已记录）：“40% of slots”指运行 practice 的 env slot 占比（对应
AlphaDefect 的“full runs 50% -> 75% of engines”），在某个 slot 挑选下一个 segment
时生效；“<= 4 reuses”指每条记录最多启动 4 次；从已激活 cell 中抽取记录采用均匀随机
（FIFO 仅用于限制队列容量上限，不决定抽取顺序）。

**标识（Ids）。** worker 第 n 次 practice 启动的 `run_uid`（行批次标识）为
`practice_uid(worker, seed, n)`：第 62 位置 1，因此绝不会与普通 run seed（< 2**31）
冲突，且按 worker 与启动序号唯一。队列之外创建的启动（调用 `start_env` 且未传 `uid`）
则在同一空间内分配 `start_uid(capture, reseed)`。

**按 slot 调度（Per slot）。** `SegmentSource.next(slot, t)` 为 slot 选择下一个
segment：当该 slot 属于当前调度比例下的 practice slot 且存在可用 cell 时运行
practice，否则运行完整对局并将其捕获送入队列。
"""

from __future__ import annotations

import collections
import dataclasses
import hashlib
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import contracts as C
from . import factory
from .env import Capture, E2EEnv, EnvConfig, Segment, new_env
from .forced import ForcedCfg, draw_forced
from .human import HumanCfg, draw_start
from .mix import MixCfg, draw_character

CELLS = C.CELLS  # ELITE_ACT1..3, BOSS_ACT1, BOSS_ACT2, BOSS_ACT3_DOUBLE
DOUBLE_BOSS = "BOSS_ACT3_DOUBLE"
BOSS_MIX = {"BOSS_ACT3_DOUBLE": 0.65, "BOSS_ACT2": 0.20, "BOSS_ACT1": 0.15}
ELITE_MIX = {"ELITE_ACT1": 0.20, "ELITE_ACT2": 0.40, "ELITE_ACT3": 0.40}
FALLBACK = {
    "BOSS_ACT3_DOUBLE": ("BOSS_ACT2", "BOSS_ACT1"),
    "BOSS_ACT2": ("BOSS_ACT1",),
    "BOSS_ACT1": (),
    "ELITE_ACT3": ("ELITE_ACT2", "ELITE_ACT1"),
    "ELITE_ACT2": ("ELITE_ACT1",),
    "ELITE_ACT1": (),
}
ROOM_OF = {c: ("boss" if c.startswith("BOSS") else "elite") for c in CELLS}

QUEUE_LEN = 32
MAX_AGE = 50_000_000
MAX_USES = 4
MIN_ACTIVE = 8

SPAN = 2_000_000_000
PRACTICE_SHARE = (0.40, 0.25)
BOSS_SHARE = (0.40, 0.75)

RESEED_LO = 600_000_000
RESEED_HI = 639_999_999


def practice_uid(worker: int, seed: int, n: int) -> int:
    """worker 第 n 次 practice 启动的 `run_uid`：低 62 位为哈希，第 62 位置 1。"""
    return _uid(f"{int(worker)}:{int(seed)}:{int(n)}")


def start_uid(cap: Capture, reseed: int) -> int:
    """队列外创建的 practice 启动（未传 `uid` 的 `start_env`）的 `run_uid`：按捕获与
    reseed 唯一，与 `practice_uid` 同空间，绝不与 run seed 冲突。"""
    return _uid(f"start:{int(cap.seed)}:{int(cap.steps)}:{int(reseed)}")


def _uid(key: str) -> int:
    h = hashlib.blake2b(key.encode(), digest_size=8)
    return (1 << 62) | (int.from_bytes(h.digest(), "little") & ((1 << 62) - 1))


def _lerp(ab: tuple[float, float], t: float) -> float:
    x = min(1.0, max(0.0, float(t) / SPAN))
    return ab[0] + (ab[1] - ab[0]) * x


def practice_share(t: float) -> float:
    """自 T0 起累计 `t` 次决策时，运行 practice 的 env slot 占比。"""
    return _lerp(PRACTICE_SHARE, t)


def boss_share(t: float) -> float:
    """自 T0 起累计 `t` 次决策时，practice 启动中 Boss 房的占比。"""
    return _lerp(BOSS_SHARE, t)


def cell_probs(
    t: float,
    boss: float | None = None,
    boss_mix: dict[str, float] | None = None,
    elite_mix: dict[str, float] | None = None,
) -> dict[str, float]:
    """在 `t` 时刻单次 practice 启动各 cell 的回退前概率 P(cell)（和为 1）。`boss`
    覆盖调度给定的 Boss 占比，`boss_mix` / `elite_mix`（已归一化，包含该类所有 cell）
    覆盖默认分配比例（对应 lane 的 `practice_mix`）。"""
    b = boss_share(t) if boss is None else float(boss)
    out = {c: b * p for c, p in (BOSS_MIX if boss_mix is None else boss_mix).items()}
    out.update(
        {c: (1.0 - b) * p for c, p in (ELITE_MIX if elite_mix is None else elite_mix).items()}
    )
    return out


def practice_slots(n_slots: int, t: float, share: float | None = None) -> int:
    """在 `t` 时刻，worker 的 `n_slots` 个 env slot 中有多少个用于运行 practice。`share`
    覆盖调度占比（对应 lane 的 `practice_mix`）。"""
    return round((practice_share(t) if share is None else float(share)) * n_slots)


def is_practice_slot(slot: int, n_slots: int, t: float, share: float | None = None) -> bool:
    """判断（从 0 开始编号的）env slot `slot` 下次启动 segment 时是否选择 practice。"""
    return int(slot) < practice_slots(n_slots, t, share)


PRACTICE_MIX_KEYS = (
    "share",
    "boss",
    "boss_mix",
    "elite_mix",
    "characters",
    "fail_weight",
    "hp_loss_weight",
    "hp_loss_frac",
    "priority_cap_frac",
)
DEFAULT_HP_LOSS_FRAC = 0.35
DEFAULT_PRIORITY_CAP_FRAC = 0.5


def _check_split(key: str, split: Any, cells: dict[str, float]) -> dict[str, float]:
    """校验并归一化 `boss_mix` / `elite_mix`：键为 `cells` 中的名称（未列出的 cell 权重
    为 0），每项 >= 0 且不全为 0，归一化为和为 1，按 `cells` 顺序返回。"""
    if not isinstance(split, dict):
        raise ValueError(f"{key} {split!r} is not an object of cell weights")
    bad = sorted(set(split) - set(cells))
    if bad:
        raise ValueError(f"{key}: unknown cells {bad} (known: {', '.join(cells)})")
    w = {c: float(split.get(c, 0.0)) for c in cells}
    if any(not math.isfinite(v) or v < 0.0 for v in w.values()):
        raise ValueError(f"{key} {split}: a weight is negative or not finite")
    tot = sum(w.values())
    if tot <= 0.0:
        raise ValueError(f"{key} {split}: the weights sum to 0")
    return {c: v / tot for c, v in w.items()}


def check_practice_mix(mix: dict[str, Any]) -> dict[str, Any]:
    """校验并归一化 lane 的 `practice_mix`；空字典 `{}` 表示保留默认调度。

    * "share"（env slot 占比）与 "boss"（practice 启动中 Boss 占比）：均在 [0, 1] 内，
      用于覆盖默认调度值。
    * "boss_mix" / "elite_mix"：针对 `BOSS_MIX` / `ELITE_MIX` 各 cell 的权重，用于替换
      默认拆分比例（会自动归一化；未列出的 cell 不会被直接抽中，但仍可作为回退目标）。
    * "characters"：`contracts.CHARACTERS` 的非空子集列表；队列只保留这些角色对局的
      捕获，因此 practice 也仅从这些角色启动。
    * "fail_weight" / "hp_loss_weight"（均 >= 1.0，默认 1.0）与 "hp_loss_frac"（(0, 1]，
      默认 0.35）：失败/重伤优先重打权重；任一权重 > 1.0 时，对应战斗失败或掉血比例达到
      `hp_loss_frac` 的战前快照会提高抽样权重并在队列满时优先保留，直至用满 `max_uses`
      次或过期。
    * "priority_cap_frac"（[0, 1]，默认 0.5）：队列满时最多保护的优先条目占比；设为 0.0
      表示严格 FIFO 淘汰、仅在 `take()` 中按权重抽样，避免低败率格出现数十倍陈旧败局过采样。
    """
    bad = sorted(set(mix) - set(PRACTICE_MIX_KEYS))
    if bad:
        raise ValueError(f"unknown keys {bad} (known: {', '.join(PRACTICE_MIX_KEYS)})")
    out: dict[str, Any] = {}
    for k in ("share", "boss"):
        if k in mix:
            v = float(mix[k])
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{k} {v} is not in [0, 1]")
            out[k] = v
    for k, cells in (("boss_mix", BOSS_MIX), ("elite_mix", ELITE_MIX)):
        if k in mix:
            out[k] = _check_split(k, mix[k], cells)
    if "characters" in mix:
        chars = mix["characters"]
        if isinstance(chars, str) or not isinstance(chars, (list, tuple)) or not chars:
            raise ValueError(f"characters {chars!r} is not a non-empty list")
        unknown = sorted({str(c) for c in chars} - set(C.CHARACTERS))
        if unknown:
            raise ValueError(f"characters: unknown {unknown} (known: {', '.join(C.CHARACTERS)})")
        out["characters"] = sorted({str(c) for c in chars}, key=C.CHARACTERS.index)
    for k in ("fail_weight", "hp_loss_weight"):
        if k in mix:
            v = float(mix[k])
            if not math.isfinite(v) or v < 1.0:
                raise ValueError(f"{k} {v} must be finite and >= 1.0")
            out[k] = v
    if "hp_loss_frac" in mix:
        v = float(mix["hp_loss_frac"])
        if not math.isfinite(v) or not (0.0 < v <= 1.0):
            raise ValueError(f"hp_loss_frac {v} must be in (0, 1]")
        out["hp_loss_frac"] = v
    if "priority_cap_frac" in mix:
        v = float(mix["priority_cap_frac"])
        if not math.isfinite(v) or not (0.0 <= v <= 1.0):
            raise ValueError(f"priority_cap_frac {v} must be in [0, 1]")
        out["priority_cap_frac"] = v
    return out


@dataclass
class Entry:
    cap: Capture
    born: int  # 捕获时的决策时钟
    uses: int = 0
    weight: float = 1.0
    pending: bool = False


@dataclass
class Start:
    """一次 practice 启动结果：待推进的 env，若所有 cell 均回退则为 None。"""

    env: E2EEnv | None
    wanted: str
    cell: str | None
    reseed: int | None


class PracticeQueues:
    """单个 worker 的六个 cell 队列。`now` 由调用方维护的决策时钟提供（自 T0 起的
    决策数，由 learner 广播）；条目过期与调度曲线均读取该时钟。"""

    def __init__(
        self,
        *,
        worker: int,
        seed: int = 0,
        enabled: bool = True,
        mix: dict[str, Any] | None = None,
        queue_len: int = QUEUE_LEN,
        max_age: int = MAX_AGE,
        max_uses: int = MAX_USES,
        min_active: int = MIN_ACTIVE,
    ) -> None:
        self.worker = int(worker)
        self.seed = int(seed)
        self.starts = 0  # 截至目前的 practice 启动次数（uid 计数器）
        self.enabled = bool(enabled)
        m = check_practice_mix(dict(mix or {}))
        self.share, self.boss = m.get("share"), m.get("boss")  # None：采用默认调度
        self.boss_mix, self.elite_mix = m.get("boss_mix"), m.get("elite_mix")  # None：采用默认拆分
        # 允许向队列输送捕获的角色集合；None 表示所有角色。
        self.characters: frozenset[str] | None = (
            frozenset(m["characters"]) if "characters" in m else None
        )
        self.fail_weight: float = float(m.get("fail_weight", 1.0))
        self.hp_loss_weight: float = float(m.get("hp_loss_weight", 1.0))
        self.hp_loss_frac: float = float(m.get("hp_loss_frac", DEFAULT_HP_LOSS_FRAC))
        self.priority_cap_frac: float = float(m.get("priority_cap_frac", DEFAULT_PRIORITY_CAP_FRAC))
        self.prioritized: bool = self.fail_weight > 1.0 or self.hp_loss_weight > 1.0
        direct: set[str] = set()
        if self.share is None or self.share > 0.0:
            if self.boss is None or self.boss > 0.0:
                bmap = BOSS_MIX if self.boss_mix is None else self.boss_mix
                direct.update(c for c, p in bmap.items() if p > 0.0)
            if self.boss is None or self.boss < 1.0:
                emap = ELITE_MIX if self.elite_mix is None else self.elite_mix
                direct.update(c for c, p in emap.items() if p > 0.0)
        reachable = set(direct)
        for c in direct:
            reachable.update(FALLBACK.get(c, ()))
        self.reachable_cells: frozenset[str] = frozenset(reachable)
        self.queue_len = int(queue_len)
        self.max_age = int(max_age)
        self.max_uses = int(max_uses)
        self.min_active = int(min_active)
        self.q: dict[str, list[Entry]] = {c: [] for c in CELLS}
        ss = np.random.SeedSequence([int(seed) & 0xFFFFFFFF, self.worker, 0x9AC7])
        self.rng = np.random.Generator(np.random.PCG64(ss))
        self.stats: collections.Counter = collections.Counter()

    # ── 捕获 ───────────────────────────────────────────────────────────────

    def add(self, cap: Capture, now: int) -> Entry | None:
        if not self.enabled:
            return None
        if cap.cell not in self.q:
            self.stats["capture/unknown_cell"] += 1
            return None
        if cap.cell not in self.reachable_cells:
            self.stats[f"capture/skipped_unreachable/{cap.cell}"] += 1
            return None
        q = self.q[cap.cell]
        if len(q) >= self.queue_len:
            self.stats[f"evict_full/{cap.cell}"] += 1
            # 绝不提前淘汰仍在战斗中的 pending 快照（否则赛后 mark_outcome 会修改已游离对象）。
            cands = [i for i, e in enumerate(q) if not e.pending] or list(range(len(q)))
            prio_cap = int(self.queue_len * self.priority_cap_frac)
            if self.prioritized and prio_cap > 0 and sum(1 for e in q if e.weight > 1.0) < prio_cap:
                # 失败/重伤快照稀少（< priority_cap_frac 队列）时保护优先条目不被简单胜局冲走；
                # 当 priority_cap_frac == 0 或高权条目达到上限时，切回 FIFO 淘汰，避免双重过采样。
                evict_idx = min(cands, key=lambda i: (q[i].weight, i))
            else:
                evict_idx = cands[0]
            del q[evict_idx]
        entry = Entry(cap=cap, born=int(now))
        q.append(entry)
        self.stats[f"captured/{cap.cell}"] += 1
        return entry

    def mark_outcome(self, entry: Entry | None, *, lost: bool, hp_loss_frac: float = 0.0) -> None:
        """在完整对局打完该精英/Boss 战后回标其战前快照权重（仅在开启优先重打时生效）。"""
        if entry is None:
            return
        entry.pending = False
        if not self.prioritized:
            return
        if lost and self.fail_weight > 1.0:
            entry.weight = max(entry.weight, self.fail_weight)
            self.stats[f"priority/fail/{entry.cap.cell}"] += 1
        elif self.hp_loss_weight > 1.0 and hp_loss_frac >= self.hp_loss_frac:
            entry.weight = max(entry.weight, self.hp_loss_weight)
            self.stats[f"priority/hp_loss/{entry.cap.cell}"] += 1

    def sink(
        self,
        clock: Callable[[], int],
        character: str | None = None,
        on_entry: Callable[[Entry], None] | None = None,
    ) -> Callable[[Capture], None] | None:
        """返回一个 `EnvConfig.on_capture` 回调，在 `clock()` 时刻归档捕获；当 practice
        关闭，或该局 `character` 不在 lane 的 `practice_mix` "characters" 集合中时，返回
        None（不捕获也不 clone）。"""
        if not self.enabled:
            return None
        if self.characters is not None and character not in self.characters:
            self.stats[f"capture/skipped_character/{character}"] += 1
            return None

        def _capture(cap: Capture) -> None:
            entry = self.add(cap, clock())
            if entry is not None and on_entry is not None:
                on_entry(entry)

        return _capture

    def wants_practice(self, slot: int, n_slots: int, t: float) -> bool:
        """判断 env slot `slot` 下次是否启动 practice segment（关闭时恒为 False）。"""
        return self.enabled and is_practice_slot(slot, n_slots, t, self.share)

    def expire(self, now: int) -> None:
        for cell, q in self.q.items():
            while q and int(now) - q[0].born > self.max_age:
                del q[0]
                self.stats[f"expired/{cell}"] += 1

    def size(self, cell: str) -> int:
        return len(self.q[cell])

    def active(self, cell: str) -> bool:
        return len(self.q[cell]) >= self.min_active

    # ── 启动 ───────────────────────────────────────────────────────────────

    def draw_cell(self, t: float) -> str:
        probs = cell_probs(t, self.boss, self.boss_mix, self.elite_mix)
        cells = list(probs)
        p = np.asarray([probs[c] for c in cells], dtype=float)
        return cells[int(self.rng.choice(len(cells), p=p / p.sum()))]

    def reseed(self) -> int:
        return int(self.rng.integers(RESEED_LO, RESEED_HI + 1))

    def take(self, cell: str) -> Entry:
        q = self.q[cell]
        if self.prioritized:
            w = np.asarray([e.weight for e in q], dtype=float)
            k = int(self.rng.choice(len(q), p=w / w.sum()))
        else:
            k = int(self.rng.integers(len(q)))
        e = q[k]
        if e.weight > 1.0:
            self.stats[f"taken_priority/{cell}"] += 1
        e.uses += 1
        if e.uses >= self.max_uses:
            del q[k]
            self.stats[f"used_up/{cell}"] += 1
        return e

    def start(self, now: int, t: float, cfg: EnvConfig | None = None) -> Start:
        """为一次 practice 启动抽取 cell（含回退逻辑）并构建其 env。

        `now` 用于驱动队列过期；`t`（自 T0 起的决策数）决定调度比例。当目标 cell 及其
        所有回退 cell 均未激活时返回 `Start(env=None, ...)`：此时该 slot 改为运行完整对局。
        """
        if not self.enabled:
            self.stats["disabled"] += 1
            return Start(env=None, wanted="", cell=None, reseed=None)
        self.expire(now)
        wanted = self.draw_cell(t)
        self.stats[f"wanted/{wanted}"] += 1
        for cell in (wanted, *FALLBACK[wanted]):
            if not self.active(cell):
                continue
            if cell != wanted:
                self.stats[f"fallback/{wanted}->{cell}"] += 1
            for _ in range(4):
                if not self.active(cell):
                    break
                e = self.take(cell)
                s = self.reseed()
                uid = practice_uid(self.worker, self.seed, self.starts)
                self.starts += 1
                env = start_env(e.cap, s, cfg=cfg, uid=uid)
                if env is not None:
                    self.stats[f"started/{cell}"] += 1
                    return Start(env=env, wanted=wanted, cell=cell, reseed=s)
                self.stats[f"bad_start/{cell}"] += 1
        self.stats[f"fallback/{wanted}->run"] += 1
        return Start(env=None, wanted=wanted, cell=None, reseed=None)

    def fallback_rates(self) -> dict[str, float]:
        """按目标 cell 统计其抽取后发生回退（回退到其他 cell 或完整对局）的比例。"""
        out = {}
        for c in CELLS:
            n = self.stats[f"wanted/{c}"]
            fb = sum(v for k, v in self.stats.items() if k.startswith(f"fallback/{c}->"))
            out[c] = fb / n if n else 0.0
        return out


class SegmentSource:
    """为 worker 的每个 env slot 提供下一个 segment：在调度占比对应的 slot 上（且有
    激活 cell 时）运行 practice，否则运行完整对局并将其捕获送入队列::

        src = SegmentSource(queues, seeds=iter(run_seeds), n_slots=64, cfg=EnvConfig())
        env = src.next(slot, t)  # t：自 T0 起的决策数，即 learner 的时钟

    若传入了 `clock()`（actor 的实时决策时钟），捕获将按 `clock()` 打时间戳（对应评审
    发现 ENVR-7：slot 自身的 `t` 是本局开局时刻，到捕获时已经滞后了所有 slot 一整局的
    决策数）；否则使用本 source 最近收到的 `t`。

    配置 `mix`（`ppo.e2e.mix.MixCfg`，全角色 lane）时，每局完整对局使用
    `draw_character(seed, t, mix)` 抽取角色，且每个 env 的对局校验（包括 practice 启动：
    捕获保留原对局的角色）都会接受 `mix` 中的角色集合。未配置时，所有对局照旧使用进程
    默认角色。

    配置 `forced`（`ppo.e2e.forced.ForcedCfg`，GH #1541）时，若某局完整对局的 seed 抽中
    了强制牌（`draw_forced`），则开局自带该牌且不做捕获：因为 practice 启动依赖 seed 和
    动作日志重放，其中不包含额外塞入的牌。

    配置 `human`（`ppo.e2e.human.HumanCfg`）时，若某局完整对局的 seed 抽中了真人中途开局
    （`draw_start`），则改为从该局状态开始（此时不再叠加强制牌）且同样不做捕获，原因相同。
    """

    def __init__(
        self,
        queues: PracticeQueues,
        seeds: Iterator[int],
        n_slots: int,
        cfg: EnvConfig | None = None,
        clock: Callable[[], int] | None = None,
        mix: MixCfg | None = None,
        forced: ForcedCfg | None = None,
        human: HumanCfg | None = None,
        on_entry: Callable[[Entry], None] | None = None,
        fallback_seeds: Iterator[int] | None = None,
    ) -> None:
        self.queues = queues
        self.seeds = seeds
        self.fallback_seeds = fallback_seeds
        self.n_slots = int(n_slots)
        self.mix = mix
        self.forced = forced
        self.human = human
        self.on_entry = on_entry
        self.cfg = cfg or EnvConfig()
        if mix is not None:
            self.cfg = dataclasses.replace(self.cfg, characters=tuple(mix.characters))
        self.t = 0
        self.clock = clock or (lambda: self.t)
        self.stats: collections.Counter = collections.Counter()
        self.last_fallback = False

    def next(self, slot: int, t: int) -> E2EEnv:
        self.t = int(t)
        is_fallback = False
        if self.queues.wants_practice(slot, self.n_slots, t):
            st = self.queues.start(now=self.t, t=self.t, cfg=self.cfg)
            if st.env is not None:
                self.last_fallback = False
                self.stats[f"practice/{st.cell}"] += 1
                return st.env
            self.stats["practice/run_fallback"] += 1
            is_fallback = True
        self.last_fallback = is_fallback
        cfg = self.cfg
        self.stats["run"] += 1
        src_seeds = (
            self.fallback_seeds if (is_fallback and self.fallback_seeds is not None) else self.seeds
        )
        seed = int(next(src_seeds))
        char = cfg.character or factory.CHARACTER
        if self.mix is not None:
            char = draw_character(seed, self.t, self.mix)
            cfg = dataclasses.replace(cfg, character=char)
            self.stats[f"run/{char}"] += 1
        cfg = dataclasses.replace(
            cfg, on_capture=self.queues.sink(self.clock, char, on_entry=self.on_entry)
        )
        start = draw_start(seed, char, self.human)
        if start is not None:
            cfg = dataclasses.replace(cfg, human_start=start, on_capture=None)
            self.stats["run/human"] += 1
            return new_env(seed, cfg=cfg)
        card = draw_forced(seed, char, self.forced)
        if card is not None:
            cfg = dataclasses.replace(cfg, forced_card=card, on_capture=None)
            self.stats["run/forced"] += 1
        return new_env(seed, cfg=cfg)


def segment_for(cap: Capture, reseed: int, uid: int | None = None) -> Segment:
    return Segment(
        kind="practice",
        cell=cap.cell,
        end="terminal" if cap.cell == DOUBLE_BOSS else "first_ooc",
        parent_seed=int(cap.seed),
        parent_idx=tuple(int(i) for i in cap.idx),
        capture_steps=int(cap.steps),
        move=tuple(sorted(cap.move.items())),
        reseed=int(reseed),
        uid=start_uid(cap, reseed) if uid is None else int(uid),
    )


def start_env(
    cap: Capture, reseed: int, *, cfg: EnvConfig | None = None, uid: int | None = None
) -> E2EEnv | None:
    """在 `reseed` 下为 `cap` 构建 practice env；若执行 Move 后未进入该 cell 对应的
    房间类型则返回 None（防御性检查；捕获时已校验过 Move 后的房间，正常不会触发）。"""
    from .actionlog import start_from_capture

    rm = start_from_capture(cap, reseed)
    room = (rm.current_room() or {}).get("room_type")
    if room != ROOM_OF[cap.cell]:
        return None
    # 继承其余所有配置（caps、F9、tokenizer），但关闭捕获：practice segment 不向队列回写。
    pcfg = dataclasses.replace(cfg or EnvConfig(), on_capture=None)
    return new_env(cap.seed, rm=rm, cfg=pcfg, segment=segment_for(cap, reseed, uid))


def opening_key(env: E2EEnv) -> tuple[Any, ...]:
    """practice 启动的起手牌键（T13）：按手牌顺序记录每张牌的实例标识。

    按实例而非内容：包含五张 Strike 和四张 Defend 的牌组里，不同的 5 张牌面组合数量
    很少，即便每次洗牌发牌都不同，仅按牌面内容也会偶发碰撞。
    """
    import sts2_rs

    cs = env.rm.combat_state()
    hand = sts2_rs.state_to_dict(cs)["deck"].get("hand", [])
    return tuple((c["id"], bool(c.get("upgraded")), int(c.get("stable_idx", -1))) for c in hand)
