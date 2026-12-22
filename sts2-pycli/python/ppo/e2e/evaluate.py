"""按运行器布局在 e2e 评估面板上执行策略：`ppo.e2e.evaluate`。

    PYTHONPATH=python <W2 python> -m ppo.e2e.evaluate run ARM PANEL N SEED_START \\
        --policy MODULE:FUNC --ckpt CKPT --procs 16 --pin "$E2E_PIN" [--sealed]
    PYTHONPATH=python <python> -m ppo.e2e.evaluate report ARM PANEL

``run`` 是 Final arm 的运行器（PREREG-0 P4：“TEST 只能通过 ``scripts/e2e_arm.sh`` 或
``ppo.e2e.evaluate --sealed`` 运行”）。其落盘格式与 ``e2e_arm.sh`` 完全一致，因此
``ppo.e2e.score_test`` 可以以相同方式读取两者::

    <evals>/<PANEL>/<ARM>/shards/s<lo>_<hi>.jsonl   每 250 个 seed 一个分片，按 seed 顺序排列
    <evals>/<PANEL>/<ARM>/retry/s<seed>.jsonl       出错 seed 的单次重跑记录
    <evals>/<PANEL>/<ARM>/meta/config.txt           产出这些数据行的配置（防篡改拒绝键）
    <evals>/<PANEL>/<ARM>/meta/wheel_guard.txt, calls.log, logs/, work/
    <evals>/<PANEL>/<ARM>.sha256                    所有分片与重跑文件的 sha256sum 清单

与 ``e2e_arm.sh`` 一致的核心保证（plan section 2, P2, P4）：

- 在干净环境中重新执行自身：仅保留 HOME、PATH、LANG、Worker 线程上限
  （``ops_contract.WORKER_THREAD_ENV``：``OMP_NUM_THREADS``、``OPENBLAS_NUM_THREADS``
  与 ``MKL_NUM_THREADS`` 均设为 1）、``PYTHONPATH=<pin>:<当前检出目录的 python/>``、
  ``STS2_WHEEL_PIN``、``STS2_GAME_VERSION``（lane 构建版本）以及该 arm 自身的 ``--set-env``
  键值对，确保不会泄漏任何 ``STS2_RUNAI_/ROLLOUT_/MCTS_`` 调节旋钮。无论谁启动进程池，
  其 Worker 都会在这些线程上限下启动，并将 torch 设为单线程。
- 拒绝并非从 pin 目录导入的 ``sts2_rs``、未通过 ``ppo.wheel_guard`` 的 wheel、存在未提交
  修改的脏工作区，以及 ``meta/config.txt`` 与本次调用不一致的 arm 目录。``--allow-*`` 豁免
  开关仅限 DEV 与 SMOKE 使用。
- 数据行可复现：行内不含挂钟时间（wall clock），分片待全部完成后按 seed 顺序原子写入
  （``work/`` 存放运行中的中间行），因此使用同一二进制文件重复运行会得到字节完全一致的分片
  与校验清单。
- 每一行（包括错误行）都携带写入进程的戳记（``stamps.STAMP_KEYS``：游戏版本、Python 与
  客户端源码摘要、wheel、词表与 Schema 的 sha256；plan section 3.1, F8），由
  :func:`eval_stamps` 生成。TEST 读取的另一类学生评估行 ``ppo.e2e.devboss`` 配对行同样如此。
- 出错的 seed 会重跑一次（P2）。挂起超过 ``--hang-timeout`` 的对局会被终止并记为错误，
  从而同样获得一次重跑机会。但若策略加载失败则会立即中止整个调用：损坏的 checkpoint 绝不应
  被记作一堆“缺失数据”行。
- ``--sealed``（在 TEST 和 SMOKE_SEALED 上必选，其他面板禁用）仅输出行数、错误数和清单的
  sha256，将 Worker 的 stdout 重定向到 /dev/null，并将面板目录权限保持为 700。

两个插件扩展点（参见 PREREG.md 旁的 EVAL.md）：

- ``--policy MODULE:FUNC``：``FUNC(ckpt, device=...)`` 返回一个 :class:`StudentPolicy`，
  其 ``act_decisions(decisions)`` 为每个决策返回一个合并类索引（origin/wp/4b-net 上的
  ``ppo.e2e.net.StudentPolicy`` 即符合该接口）。内置选项：``first`` 和 ``random``，
  仅作测试替身（STAND-IN）。
- ``--env MODULE:FUNC``：``FUNC(seed)`` 返回一个带有 ``reset()``、``step(class_index)``
  和 ``rm`` 的环境，持续产出决策对象（含 ``members`` 属性）直至终局对象（含 ``outcome``
  和 ``won`` 属性）。默认为 WP2 的 ``ppo.e2e.env:E2EEnv``；``raw`` 为 :class:`RawEnv`，
  不做任何动作合并的测试替身（STAND-IN）。
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import functools
import hashlib
import importlib
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
import traceback
from collections import Counter, deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from multiprocessing.connection import wait as conn_wait
from pathlib import Path
from typing import Any, ClassVar, Protocol

from ppo.e2e import build as _build
from ppo.e2e import ops_contract as OC
from ppo.e2e import panels as P

GAME_VERSION = _build.GAME_VERSION  # lane 构建版本（GH #1535）
# 当前进程的战役角色（`ppo.e2e.factory.CHARACTER_ENV`；未设置时默认为 Ironclad）。
# `factory` 读取同一环境变量并校验其拼写。
CHARACTER = os.environ.get("STS2_E2E_CHARACTER", "").strip().capitalize() or "Ironclad"
ASCENSION = int(os.environ.get("STS2_E2E_ASCENSION", "10"))
# 上限配置（plan section 3.2，PREREG-0 "Reward"）：触及上限的对局按失败计。
MAX_FIGHT_TURNS = 100
MAX_FIGHT_DECISIONS = 1000
MAX_RUN_DECISIONS = 6000
# 所有步骤（含强制步骤）上限：用于防止强制步骤死循环的兜底保护。
MAX_RUN_STEPS = 200_000

DEFAULT_ENV = "ppo.e2e.env:E2EEnv"
DEFAULT_HANG_TIMEOUT_S = 1800.0
CLEAN_MARKER = "E2E_EVAL_CLEAN"
#: 引擎的行为调节旋钮前缀（sts2-rs 中共 47 + 4 + 1 个）；干净环境会将其全部清除。
KNOB_PREFIXES = ("STS2_RUNAI_", "STS2_ROLLOUT_", "STS2_MCTS_")
_PY_DIR = Path(__file__).resolve().parents[2]  # sts2-pycli/python
_REPO = Path(__file__).resolve().parents[4]  # monorepo 检出根目录


class EvalError(RuntimeError):
    """拒绝执行错误：在写入数据行之前（或代替写入）中止本次调用。"""


# ── 插件契约 ──────────────────────────────────────────────────────────────


class StudentPolicy(Protocol):
    """``--policy`` 的返回对象契约。``meta``（可选）用于写入 config.txt 的溯源信息。

    ``act_decisions`` 接收环境的决策列表，为每个决策返回一个位于
    ``range(len(decision.members))`` 内的合并类索引。若定义了可选方法 ``begin_run(seed)``，
    会在每局开始前调用。
    """

    def act_decisions(self, decisions: Sequence[Any]) -> list[int]: ...


class FirstOption:
    """替身策略（STAND-IN）：始终选择类 0。"""

    meta: ClassVar[dict[str, str]] = {"policy": "first"}

    def act_decisions(self, decisions: Sequence[Any]) -> list[int]:
        return [0 for _ in decisions]


class RandomOption:
    """替身策略（STAND-IN）：按对局 seed 初始化的随机流均匀随机选择合并类。"""

    meta: ClassVar[dict[str, str]] = {"policy": "random"}

    def __init__(self) -> None:
        self._rng = random.Random(0)

    def begin_run(self, seed: int) -> None:
        self._rng = random.Random(f"ppo.e2e.evaluate:{seed}")

    def act_decisions(self, decisions: Sequence[Any]) -> list[int]:
        return [self._rng.randrange(len(d.members)) for d in decisions]


def load_spec(spec: str) -> Any:
    """将 ``module:attr[.attr]`` 解析为对应对象。"""
    mod, sep, attr = spec.partition(":")
    if not (mod and sep and attr):
        raise EvalError(f"{spec!r} is not MODULE:ATTR")
    obj: Any = importlib.import_module(mod)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def make_policy(spec: str, ckpt: str | None, device: str) -> Any:
    if spec == "first":
        return FirstOption()
    if spec == "random":
        return RandomOption()
    return load_spec(spec)(ckpt, device=device)


def make_env_factory(spec: str) -> Callable[[int], Any]:
    if spec == "raw":
        return RawEnv
    return load_spec(spec)


# ── 战役对局构建（plan section 3.1） ──────────────────────────────────────


def require_campaign_build() -> None:
    """除非当前进程选择了 lane 构建版本（``sts2_client.GAME_VERSION``），否则拒绝继续。

    Rust 端会忽略该选择，但 Python 端会读取它（WP1 按版本索引的战斗上下文查找表、
    ``PpoRunEnv`` 的默认构建版本），因此若进程选了其他版本，就会用错误的表编码 lane 对局。
    WP1 的 factory 采用同样方式拒绝（``factory.require_selection``）。
    """
    import sts2_client

    if sts2_client.GAME_VERSION != GAME_VERSION:
        raise EvalError(
            f"this process selects {sts2_client.GAME_VERSION}, the campaign needs {GAME_VERSION}:"
            f" set {sts2_client.GAME_VERSION_ENV}={GAME_VERSION} before it starts"
        )


def select_campaign_build() -> None:
    """在当前进程及此后派生的所有 Worker 中选择 lane 构建版本；若已显式指定其他版本则拒绝。"""
    import sts2_client

    raw = os.environ.get(sts2_client.GAME_VERSION_ENV, "").strip()
    if raw and sts2_client.normalize_game_version(raw) != GAME_VERSION:
        raise EvalError(f"{sts2_client.GAME_VERSION_ENV}={raw}: the campaign runs {GAME_VERSION}")
    sts2_client.set_game_version(GAME_VERSION)


def construct_run(seed: int) -> Any:
    """为 `seed` 构建战役对局：`CHARACTER` A10、lane 构建版本、agent 模式、Neow 开局、
    随机抽取 Act 1、开启交互式药水替换（学生设置，D4）。

    当 WP1 的 ``ppo.e2e.factory.new_run`` 可用时（合并后的战役分支）直接调用它；否则在此执行
    相同构造与回读校验。
    """
    try:
        from ppo.e2e import factory  # type: ignore[attr-defined]
    except ImportError:
        factory = None
    if factory is not None:
        return factory.new_run(seed)
    import sts2_rs

    require_campaign_build()
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < P.SEED_LIMIT:
        raise AssertionError(f"seed {seed!r} outside [0, 2**31)")
    rm = sts2_rs.RunManager(
        seed,
        character=CHARACTER,
        ascension_level=ASCENSION,
        neow_start=True,
        act1="roll",
        game_version=GAME_VERSION,
        mode="agent",
        interactive_potion_swap=True,
    )
    check_campaign_run(rm)
    return rm


def check_campaign_run(rm: Any) -> None:
    got = (rm.game_version, rm.mode, rm.interactive_potion_swap, rm.character)
    want = (GAME_VERSION, "agent", True, CHARACTER)
    if got != want or int(rm.ascension_level) != ASCENSION:
        raise AssertionError(
            f"not a campaign run: (game_version, mode, interactive_potion_swap, character, "
            f"ascension) = {(*got, rm.ascension_level)}, expected {(*want, ASCENSION)}"
        )


# ── 替身环境（STAND-IN） ──────────────────────────────────────────────────

# 战斗动作的 run 级表现形式（战斗中 `RunManager.available_actions()` 返回的动作名）。
COMBAT_RUN_KINDS = frozenset(
    {"play_card", "end_turn", "drink_potion", "combat_resolve_choice"}
    | {"combat_resolve_choice_take_first", "combat_resolve_choice_selection"}
)


def is_combat(actions: Sequence[dict[str, Any]]) -> bool:
    return bool(actions) and all(a.get("action") in COMBAT_RUN_KINDS for a in actions)


@dataclass(eq=False)
class RawDecision:
    """用于 :class:`RawEnv` 的决策对象：每个合法动作单独构成一个类。"""

    kind: str  # "combat" | "ooc"
    phase: str
    actions: list[dict[str, Any]]
    members: list[list[int]]
    rm: Any
    seed: int
    row: int
    bootstrap: bool = False

    @property
    def n_classes(self) -> int:
        return len(self.members)


@dataclass(eq=False)
class RawTerminal:
    outcome: str  # won | lost | capped | no_actions | error
    won: bool
    cap: str | None
    steps: int
    rows: int
    error: str | None = None


class RawEnv:
    """WP2 ``E2EEnv`` 的替身（STAND-IN）：单局战役，每个多选项步骤均作为一个决策。

    不做动作合并（每个 run 动作各自为一类），也不生成 Token：足以测试运行器并运行替身策略。
    它会在读取事件选项前绑定事件（#302）、屏蔽满药水栏时的买药动作（``ppo.env.mask_rejectable``）、
    自动执行单选项步骤，并在触及计划上限时结束对局。
    """

    def __init__(self, seed: int, *, rm: Any = None) -> None:
        self.seed = int(seed)
        self.rm = construct_run(self.seed) if rm is None else rm
        self.steps = 0
        self.rows = 0
        self._fight: tuple[Any, ...] | None = None
        self._fight_rows = 0
        self._round = 0
        self._pending: RawDecision | None = None

    def reset(self) -> RawDecision | RawTerminal:
        return self._drive()

    def step(self, choice: int) -> RawDecision | RawTerminal:
        d = self._pending
        if d is None:
            raise RuntimeError("step() without a pending decision")
        self._pending = None
        self._take(d.actions[d.members[int(choice)][0]])
        return self._drive()

    def _take(self, action: dict[str, Any]) -> None:
        self.rm.take_action(action)
        self.steps += 1

    def _end(self, outcome: str, *, cap: str | None = None) -> RawTerminal:
        won = outcome == "won"
        return RawTerminal(outcome=outcome, won=won, cap=cap, steps=self.steps, rows=self.rows)

    def _drive(self) -> RawDecision | RawTerminal:
        from ppo.env import mask_rejectable

        rm = self.rm
        while True:
            if rm.is_over():
                return self._end("won" if rm.player_won else "lost")
            if self.steps >= MAX_RUN_STEPS:
                return self._end("capped", cap="steps")
            phase = rm.phase()
            if phase == "event":
                rm.materialize_event()
                phase = rm.phase()  # Fake Merchant 事件会作为商店打开（GH #1607）
            actions = rm.available_actions()
            if not actions:
                return self._end("no_actions")
            actions = mask_rejectable(rm, phase, actions)
            combat = is_combat(actions)
            if combat:
                where = (int(rm.act_index), tuple(rm.map_coord() or ()))
                if where != self._fight:
                    self._fight, self._fight_rows, self._round = where, 0, 0
            if len(actions) == 1:
                self._take(actions[0])
                continue
            if combat:
                rnd = int(rm.combat_state().get_state().get("round") or 0)
                if rnd < self._round:  # 同一房间内的新战斗
                    self._fight_rows = 0
                self._round = rnd
                if rnd > MAX_FIGHT_TURNS:
                    return self._end("capped", cap="turns")
                if self._fight_rows >= MAX_FIGHT_DECISIONS:
                    return self._end("capped", cap="fight_decisions")
                self._fight_rows += 1
            if self.rows >= MAX_RUN_DECISIONS:
                return self._end("capped", cap="run_decisions")
            self._pending = RawDecision(
                kind="combat" if combat else "ooc",
                phase=phase,
                actions=actions,
                members=[[i] for i in range(len(actions))],
                rm=rm,
                seed=self.seed,
                row=self.rows,
            )
            self.rows += 1
            return self._pending


# ── 单局对局 -> 单条数据行 ─────────────────────────────────────────────────


def is_decision(out: Any) -> bool:
    return hasattr(out, "n_classes") or hasattr(out, "members")


def boss_slot(rm: Any, coord: Sequence[int]) -> tuple[str | None, str | None]:
    """若 `coord` 是 Boss 节点，则返回其 ("boss" | "second_boss", encounter id)。"""
    m = rm.full_map() or {}
    for slot in ("boss", "second_boss"):
        b = m.get(slot)
        if b and (b.get("col"), b.get("row")) == tuple(coord):
            return slot, b.get("id")
    return None, None


class BossTracker:
    """根据已存储决策追踪遇到的 Boss 战：入场 HP、药水数以及是否获胜。

    在 Boss 房间内处于战斗中的第一个决策视为进入该 Boss 战；当对局抵达其他房间（或在仍处于该房间时
    赢得整局对局）时记为获胜。
    """

    def __init__(self) -> None:
        self.bosses: list[dict[str, Any]] = []
        self._at: tuple[Any, ...] | None = None

    def observe(self, rm: Any) -> None:
        if rm.is_over():
            return
        room = rm.current_room() or {}
        coord = tuple(room.get("map_coord") or ())
        where = (int(rm.act_index), coord)
        if self._at is not None and where != self._at:
            self.bosses[-1]["won"] = True
            self._at = None
        if room.get("room_type") == "boss" and rm.phase() == "combat":
            if self.bosses and self.bosses[-1]["_where"] == where:
                return
            slot, boss = boss_slot(rm, coord)
            self.bosses.append(
                {
                    "act": int(rm.act_index),
                    "slot": slot,
                    "boss": boss,
                    "entry_hp": int(rm.current_hp),
                    "entry_max_hp": int(rm.max_hp),
                    "entry_potions": sum(1 for p in rm.potions() if p),
                    "won": None,
                    "_where": where,
                }
            )
            self._at = where

    def finish(self, won: bool, rm: Any = None) -> list[dict[str, Any]]:
        if rm is not None:
            room = rm.current_room() or {}
            coord = tuple(room.get("map_coord") or ())
            where = (int(rm.act_index), coord)
            if self._at is not None and where != self._at:
                self.bosses[-1]["won"] = True
                self._at = None
            if room.get("room_type") == "boss" and (
                not self.bosses or self.bosses[-1]["_where"] != where
            ):
                slot, boss = boss_slot(rm, coord)
                self.bosses.append(
                    {
                        "act": int(rm.act_index),
                        "slot": slot,
                        "boss": boss,
                        "entry_hp": int(rm.current_hp),
                        "entry_max_hp": int(rm.max_hp),
                        "entry_potions": sum(1 for p in rm.potions() if p),
                        "won": bool(won),
                        "_where": where,
                    }
                )
                self._at = None
        if self._at is not None:
            self.bosses[-1]["won"] = bool(won)
            self._at = None
        return [{k: v for k, v in b.items() if k != "_where"} for b in self.bosses]


def _tail(text: str, n: int = 4000) -> str:
    return text if len(text) <= n else "..." + text[-n:]


@functools.cache
def _process_stamps() -> dict[str, Any]:
    from ppo.e2e import contracts as C
    from ppo.e2e import stamps as ST
    from ppo.e2e import vocab as V

    return ST.stamps(vocab_sha256=V.load().sha256, schema_sha256=C.schema_sha256())


def eval_stamps() -> dict[str, Any]:
    """返回当前进程为其写入的数据行生成的戳记：包含预检比对所需的词表与 Schema sha256
    （``vocab.load().sha256``、``contracts.schema_sha256()``）的 ``stamps.stamps``。
    每个进程仅计算一次（摘要需对文件做哈希）；每次调用返回一个全新的深拷贝。

    Raises:
        sts2_client.GameVersionMismatch: 当前进程选择的游戏构建版本与 lane 构建版本不一致。
    """
    return copy.deepcopy(_process_stamps())


def error_row(seed: int, policy: str, error: str) -> dict[str, Any]:
    """构造与 ``ppo.workers.play_batch`` 一致的失败对局错误行，附加记录进程的戳记
    （:func:`eval_stamps`）以及 ``character``（GH #1197：全角色 lane 在各自进程中分别评估
    每个角色）。"""
    return {
        "seed": seed,
        "policy": policy,
        "character": CHARACTER,
        "outcome": "error",
        "won": False,
        "error": error,
        **eval_stamps(),
    }


@dataclass
class _Game:
    """`Player` 中正在进行的单局对局。"""

    seed: int
    env: Any
    tracker: Any
    out: Any
    decisions: int = 0
    is_rust: bool = False
    last_unit: tuple[str, int] | None = None

    def live(self) -> bool:
        return is_decision(self.out) and not getattr(self.out, "bootstrap", False)


class Player:
    """使用单个环境工厂和单个策略执行多个 seed（每个 Worker 进程一个实例）。

    指定 `log_dir` 时，每局对局的动作日志（plan §3.2）会写入
    `<log_dir>/actions-<pid>.e2el`（`actionlog.LogSink`，评估对局始终保留）。
    不含日志的终局（如 `RawEnv` 替身）会被跳过。"""

    def __init__(
        self,
        env_spec: str,
        policy_spec: str,
        ckpt: str | None,
        device: str,
        log_dir: str | None = None,
    ) -> None:
        require_campaign_build()  # 在 Worker 启动时校验：不通过则直接中止整个调用
        eval_stamps()  # 在此处计算一次：本 Worker 产出的每条数据行都会携带它们
        self.env_spec = env_spec
        self.policy_spec = policy_spec
        self.make_env = make_env_factory(env_spec)
        self.policy = make_policy(policy_spec, ckpt, device)
        self._games: list[_Game] = []  # 批处理接口下正在进行的对局列表
        self._done: list[tuple[int, dict[str, Any]]] = []
        self.sink = None
        if log_dir:
            from .actionlog import LogSink

            self.sink = LogSink(log_dir, worker=os.getpid(), seed=0)

    def _log_run(self, out: Any) -> None:
        """将已结束的对局提交给动作日志；日志写入失败时仅输出到 stderr，绝不记为该局错误。"""
        if self.sink is None or not hasattr(out, "log_idx"):
            return
        try:
            self.sink.offer(out, eval_run=True, extra={"policy": self.policy_spec})
        except BaseException as e:  # Rust panic 属于 BaseException
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            print(f"evaluate: action log: {_tail(traceback.format_exc())}", file=sys.stderr)

    def play(self, seed: int) -> dict[str, Any]:
        try:
            return self._play(seed)
        except BaseException as e:  # Rust panic 属于 BaseException
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            return error_row(seed, self.policy_spec, _tail(traceback.format_exc()))

    def _play(self, seed: int) -> dict[str, Any]:
        g = self._open(seed)
        while g.live():
            self._observe(g)
            (choice,) = self.policy.act_decisions([g.out])
            self._step(g, choice)
        return self._finish(g)

    @staticmethod
    def _observe(g: _Game) -> None:
        if g.is_rust:
            d = g.out
            unit = getattr(d, "unit", None)
            is_combat = bool(getattr(d, "is_combat", True))
            if (unit != g.last_unit and is_combat) or (g.tracker._at is not None and not is_combat):
                g.tracker.observe(g.env.rm)
            g.last_unit = unit
            return
        g.tracker.observe(g.env.rm)

    def _open(self, seed: int) -> _Game:
        begin = getattr(self.policy, "begin_run", None)
        end = getattr(self.policy, "end_run", None)
        # 若策略支持按局驱逐（end_run），多局并发时仅在空池首局调用 begin_run，
        # 避免全局清缓存误伤同 worker 中其他正在进行的对局（_STATIC/_MEMO）。
        if begin is not None and (end is None or not self._games):
            begin(seed)
        env = self.make_env(seed)
        return _Game(
            seed,
            env,
            BossTracker(),
            env.reset(),
            is_rust=bool(getattr(env, "rust", False)),
        )

    def _evict(self, g: _Game) -> None:
        if g.is_rust:
            return
        end = getattr(self.policy, "end_run", None)
        if end is None:
            return
        rm = getattr(g.env, "rm", None)
        if rm is not None:
            end(id(rm))

    @staticmethod
    def _step(g: _Game, choice: Any) -> None:
        n = int(g.out.n_classes) if hasattr(g.out, "n_classes") else len(g.out.members)
        if isinstance(choice, bool) or not 0 <= int(choice) < n:
            raise ValueError(f"policy chose class {choice!r} of {n}")
        g.out = g.env.step(int(choice))
        g.decisions += 1

    # 批处理接口（`--games` 大于 1）：每个 Worker 同时保持多局对局打开，
    # 并在一次调用中向策略请求所有对局的下一步决策。

    def start(self, seed: int) -> None:
        """启动 `seed` 对应的对局；若启动失败，则将其记为错误行。"""
        try:
            self._games.append(self._open(seed))
        except BaseException as e:  # Rust panic 属于 BaseException
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            self._done.append((seed, self._error(seed)))

    def advance(self) -> list[tuple[int, dict[str, Any]]]:
        """通过单次 `act_decisions` 调用推进所有活跃对局一步，并返回已结束对局的 (seed, row)
        列表。单局抛出异常时会将其记为错误；若批量策略调用抛出异常，则会逐局单独重试，
        仅将自身调用仍抛异常的对局记为错误（GH #1854）。"""
        done, self._done = self._done, []
        live: list[_Game] = []
        for g in self._games:
            if g.live():
                try:
                    self._observe(g)
                    live.append(g)
                    continue
                except BaseException as e:
                    if isinstance(e, (KeyboardInterrupt, SystemExit)):
                        raise
                    self._evict(g)
                    done.append((g.seed, self._error(g.seed)))
                    continue
            try:
                done.append((g.seed, self._finish(g)))
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                self._evict(g)
                done.append((g.seed, self._error(g.seed)))
        self._games = []
        if not live:
            return done
        try:
            choices = self.policy.act_decisions([g.out for g in live])
            if len(choices) != len(live):
                raise ValueError(f"policy answered {len(choices)} of {len(live)} decisions")
        except BaseException as e:
            if isinstance(e, (KeyboardInterrupt, SystemExit)):
                raise
            # GH #1854：单个异常决策不应连累整个批次。逐局单独询问策略，
            # 仅将自身调用仍抛出异常的对局记为错误。
            choices = []
            ok: list[_Game] = []
            for g in live:
                try:
                    (c,) = self.policy.act_decisions([g.out])
                except BaseException as e1:
                    if isinstance(e1, (KeyboardInterrupt, SystemExit)):
                        raise
                    self._evict(g)
                    done.append((g.seed, self._error(g.seed)))
                    continue
                ok.append(g)
                choices.append(c)
            live = ok
        for g, choice in zip(live, choices, strict=True):
            try:
                self._step(g, choice)
                self._games.append(g)
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                self._evict(g)
                done.append((g.seed, self._error(g.seed)))
        return done

    def _error(self, seed: int) -> dict[str, Any]:
        """为当前正在处理的异常构造错误行。"""
        return error_row(seed, self.policy_spec, _tail(traceback.format_exc()))

    def _finish(self, g: _Game) -> dict[str, Any]:
        from ppo.env import metrics_snapshot
        from ppo.workers import _reached_second_boss

        try:
            seed, env, tracker, out, decisions = g.seed, g.env, g.tracker, g.out, g.decisions
            if is_decision(out):
                raise RuntimeError("the env ended a full run on a bootstrap row")
            self._log_run(out)
            if out.outcome == "error":
                return error_row(seed, self.policy_spec, _tail(str(getattr(out, "error", ""))))
            rm = env.rm
            won = bool(out.won)
            room = rm.current_room() or {}
            return {
                "seed": seed,
                "policy": self.policy_spec,
                "ascension": int(rm.ascension_level),
                "character": str(rm.character),
                "act1": str(rm.act1),
                "outcome": "won" if won else str(out.outcome),
                "won": won,
                "cap": getattr(out, "cap", None),
                "steps": int(getattr(out, "steps", 0)),
                "n_decisions": decisions,
                "final": metrics_snapshot(rm),
                "reached_second_boss": _reached_second_boss(rm),
                "bosses": tracker.finish(won, rm=rm),
                "end": {
                    "act": int(rm.act_index),
                    "floor": int(rm.total_floor()),
                    "room": room.get("room_type"),
                },
                **eval_stamps(),  # 包含 wheel 与 py_src 等戳记
            }
        finally:
            self._evict(g)


# ── Worker 进程池 ─────────────────────────────────────────────────────────


def _worker_main(task_conn: Any, result_conn: Any, cfg: dict[str, Any]) -> None:
    """spawn 模式的 Worker 入口：仅构造一次处理器，随后按消息逐个响应任务。

    ``cfg["handler"]`` 指定一个类（``module:Class``），以 ``cfg["handler_args"]`` 实例化；
    其 ``play(task)`` 必须返回可 pickle 的结果且不应抛出异常（抛出异常会终止 Worker，
    进程池随后将其记为错误）。若构造处理器时加载了 torch，则按 ``torch_threads``（默认 1）设线程数（B3）。
    """
    if cfg.get("quiet_stdout"):
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, 1)
    if cfg.get("stderr_log"):
        fd = os.open(cfg["stderr_log"], os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.dup2(fd, 2)
    try:
        handler = load_spec(cfg["handler"])(**cfg["handler_args"])
    except BaseException:
        result_conn.send(("fatal", _tail(traceback.format_exc())))
        return
    torch = sys.modules.get("torch")  # 运行神经网络的处理器会加载 torch
    if torch is not None:
        torch.set_num_threads(max(1, int(cfg.get("torch_threads") or 1)))
    result_conn.send(("ready", None))
    games = int(cfg.get("games") or 1)
    if games > 1 and hasattr(handler, "advance"):
        _serve_batched(task_conn, result_conn, handler, games)
        return
    while True:
        try:
            task = task_conn.recv()
        except EOFError:
            return
        if task is None:
            return
        result_conn.send(("row", (task, handler.play(task))))


def _serve_batched(task_conn: Any, result_conn: Any, handler: Any, games: int) -> None:
    """同时保持最多 `games` 个任务打开的 Worker 循环：接收待处理任务（仅在无活跃任务时阻塞），
    调用一次 `handler.advance()`，并将已结束任务的结果行回传。"""
    n_open, closed = 0, False
    while True:
        while not closed and n_open < games and (n_open == 0 or task_conn.poll(0)):
            try:
                task = task_conn.recv()
            except EOFError:
                return
            if task is None:
                closed = True
                break
            handler.start(task)
            n_open += 1
        if n_open == 0:
            if closed:
                return
            continue
        for task, row in handler.advance():
            result_conn.send(("row", (task, row)))
            n_open -= 1


@dataclass
class _Worker:
    proc: Any
    tasks: Any
    results: Any
    ready: bool = False
    open: list[tuple[Any, float]] = field(default_factory=list)  # (task, 启动时间戳)


@dataclass
class Pool:
    """管理 ``procs`` 个 spawn Worker，每个 Worker 同时分配最多 ``games`` 个任务（默认 1 个）；
    自动替换挂起或崩溃的 Worker。

    每个已完成的任务都会触发 `on_row(task, result)`。若某 Worker 执行单个任务超过
    `hang_timeout_s` 或意外退出，则对其所有未完成任务调用 ``make_error(task, why)`` 记为错误。
    任务值不能为 None。
    """

    cfg: dict[str, Any]
    procs: int
    hang_timeout_s: float
    on_row: Callable[[Any, Any], None]
    make_error: Callable[[Any, str], Any]
    workers: list[_Worker] = field(default_factory=list)
    max_startup_failures: int = 3
    _startup_failures: int = 0
    games: int = 1

    def _spawn(self) -> _Worker:
        ctx = mp.get_context("spawn")
        task_r, task_w = ctx.Pipe(duplex=False)
        res_r, res_w = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_worker_main, args=(task_r, res_w, self.cfg), daemon=True)
        threads = max(1, int(self.cfg.get("torch_threads") or 1))
        if threads == 1:
            with OC.worker_thread_env():  # 从 exec 起生效于 Worker 环境中
                proc.start()
        else:
            t_str = str(threads)
            old = {k: os.environ.get(k) for k in OC.WORKER_THREAD_ENV}
            os.environ.update({k: t_str for k in OC.WORKER_THREAD_ENV})
            try:
                proc.start()
            finally:
                for k, v in old.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v
        task_r.close()
        res_w.close()
        return _Worker(proc=proc, tasks=task_w, results=res_r)

    def _kill(self, w: _Worker) -> None:
        with contextlib.suppress(Exception):
            w.proc.kill()
        w.proc.join(5)
        for c in (w.tasks, w.results):
            with contextlib.suppress(Exception):
                c.close()

    def _replace(self, w: _Worker, why: str) -> None:
        tasks = [t for t, _ in w.open]
        if not w.ready:
            self._startup_failures += 1
            if self._startup_failures >= self.max_startup_failures:
                self._kill(w)
                raise EvalError(f"workers keep dying before they are ready ({why})")
        self._kill(w)
        self.workers[self.workers.index(w)] = self._spawn()
        for task in tasks:
            self.on_row(task, self.make_error(task, why))

    def run(self, tasks: Iterable[Any]) -> None:
        todo = deque(tasks)
        if not todo:
            return
        self.workers = [self._spawn() for _ in range(min(self.procs, len(todo)))]
        try:
            while todo or any(w.open for w in self.workers):
                fed = True
                while fed and todo:  # 每轮向每个 Worker 分发一个任务，保持负载均衡
                    fed = False
                    for w in list(self.workers):
                        if w.ready and len(w.open) < self.games and todo:
                            task = todo.popleft()
                            w.open.append((task, time.monotonic()))
                            fed = True
                            try:
                                w.tasks.send(task)
                            except OSError:
                                self._replace(w, "worker died before taking its task")
                by_conn = {id(w.results): w for w in self.workers}
                for conn in conn_wait([w.results for w in self.workers], timeout=1.0):
                    w = by_conn[id(conn)]
                    try:
                        kind, payload = conn.recv()
                    except (EOFError, OSError):
                        self._replace(w, f"worker died (exit code {w.proc.exitcode})")
                        continue
                    if kind == "fatal":
                        raise EvalError(f"a worker could not build its policy/env:\n{payload}")
                    if kind == "ready":
                        w.ready = True
                    elif kind == "row":
                        task, row = payload
                        at = next(i for i, (t, _) in enumerate(w.open) if t == task)
                        del w.open[at]
                        self.on_row(task, row)
                now = time.monotonic()
                for w in list(self.workers):
                    if w.open and now - min(t0 for _, t0 in w.open) > self.hang_timeout_s:
                        self._replace(w, f"killed: no result after {self.hang_timeout_s:.0f} s")
                    elif not w.proc.is_alive():
                        self._replace(w, f"worker died (exit code {w.proc.exitcode})")
        finally:
            for w in self.workers:
                with contextlib.suppress(Exception):
                    w.tasks.send(None)
            for w in self.workers:
                w.proc.join(10)
                if w.proc.is_alive():
                    self._kill(w)


# ── 文件操作 ──────────────────────────────────────────────────────────────


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def shard_ranges(start: int, n: int) -> list[tuple[int, int]]:
    end = start + n
    return [(lo, min(lo + P.SHARD_SIZE, end)) for lo in range(start, end, P.SHARD_SIZE)]


def shard_complete(path: Path, lo: int, hi: int) -> bool:
    """对应 e2e_arm.sh 的 `shard_status`：恰好包含 lo..hi-1 每个 seed 各一次。仅读取 `seed` 字段。"""
    try:
        with open(path, encoding="utf-8") as f:
            seeds = [json.loads(line)["seed"] for line in f if line.strip()]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return sorted(seeds) == list(range(lo, hi))


def _dump(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True) + "\n"


def write_atomic(path: Path, text: str, tmp_dir: Path | None = None) -> None:
    """先写入 `tmp_dir`（默认与 `path` 同目录）中的临时文件，再原子重命名替换。

    分片与重跑文件均传入 arm 的 ``work/`` 目录，从而崩溃时绝不会在 ``shards/`` 或 ``retry/``
    中残留杂散文件（评分器遇到杂散文件会直接停止）。
    """
    tmp = (tmp_dir or path.parent) / (path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    tmp.replace(path)


def write_manifest(arm_dir: Path, out: Path) -> str:
    """等价于 ``(cd ARM; find shards ... | sort | xargs sha256sum; find retry ...) > out``。"""
    lines = [
        f"{sha256_file(p)}  {sub}/{p.name}\n"
        for sub in ("shards", "retry")
        for p in sorted((arm_dir / sub).glob("*.jsonl"))
    ]
    write_atomic(out, "".join(lines))
    return sha256_file(out)


def so_digest(so_path: str) -> str:
    """对应 e2e_arm.sh 的 so_sha256：对 pin 目录下所有 ``*.so`` 的 sha256 排序后再取 sha256。"""
    hashes = sorted(sha256_file(p) for p in Path(so_path).parent.glob("*.so"))
    return hashlib.sha256("".join(h + "\n" for h in hashes).encode()).hexdigest()


def git_head(repo: Path = _REPO) -> tuple[str, bool]:
    """返回检出仓库的 (HEAD sha, dirty)；与 e2e_arm.sh 一致，dirty 仅检查已追踪文件。"""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        ).stdout

    try:
        sha = git("rev-parse", "HEAD").strip()
        dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, dirty


# ── run 子命令 ────────────────────────────────────────────────────────────


def _clean_env(pin: Path | None, set_env: Sequence[str]) -> dict[str, str]:
    env = {
        "HOME": str(Path.home()),
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        **OC.WORKER_THREAD_ENV,
        "PYTHONPATH": os.pathsep.join([*([str(pin)] if pin else []), str(_PY_DIR)]),
        "STS2_GAME_VERSION": GAME_VERSION,
        _build.BUILD_ENV: GAME_VERSION,
        CLEAN_MARKER: "1",
    }
    if pin is not None:
        env["STS2_WHEEL_PIN"] = str(pin)
    for kv in set_env:
        k, _, v = kv.partition("=")
        env[k] = v
    return env


def reexec_clean(
    module: str, argv: Sequence[str], pin: Path | None, set_env: Sequence[str]
) -> None:
    """在干净环境中以 ``python -m <module> <argv>`` 替换当前进程。

    仅适用于通过 ``python -m <module>`` 启动的进程：其他调用方式（如测试在进程内直接调用
    ``main``）会被替换成错误的程序。
    """
    orig = list(getattr(sys, "orig_argv", []))
    if not any(a == "-m" and b == module for a, b in itertools.pairwise(orig)):
        raise EvalError(f"run this as `python -m {module}` (it re-executes itself in a clean env)")
    env = _clean_env(pin, set_env)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execve(sys.executable, [sys.executable, "-m", module, *argv], env)


def _config_text(args: argparse.Namespace, ident: dict[str, str]) -> str:
    lines = [
        f"arm={args.arm}",
        f"panel={args.panel}",
        f"n={args.n}",
        f"seed_start={args.seed_start}",
        f"sha={ident['sha']}",
        f"pin={ident['pin']}",
        f"so_sha256={ident['so_sha256']}",
        f"python={sys.executable}",
        "runner=ppo.e2e.evaluate",
        f"env_factory={args.env}",
        f"policy={args.policy}",
        f"ckpt={ident['ckpt']}",
        f"ckpt_sha256={ident['ckpt_sha256']}",
        f"device={args.device}",
        f"dirty={ident['dirty']}",
        *(f"env={kv}" for kv in args.set_env),
    ]
    return "\n".join(lines) + "\n"


def _log(arm_dir: Path, msg: str) -> None:
    stamp = dt.datetime.now().astimezone().strftime("%FT%T%z")
    with open(arm_dir / "logs" / "evaluate.log", "a", encoding="utf-8") as f:
        f.write(f"{stamp} {msg}\n")


def _summary(rows: Iterable[dict[str, Any]]) -> str:
    """非密封面板的单行速览摘要（与 e2e_arm.sh 一致），排除重跑后仍出错的对局。"""
    scored = [r for r in rows if r.get("outcome") != "error"]
    n, w = len(scored), sum(1 for r in scored if r.get("won"))
    z = 1.959964
    p = w / n if n else 0.0
    lo = hi = 0.0
    if n:
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        lo, hi = c - h, c + h
    caps = Counter(str(r.get("cap")) for r in scored if r.get("cap"))
    dec = [r["n_decisions"] for r in scored if "n_decisions" in r]
    return (
        f"WR {w}/{n} = {p:.4f} (Wilson 95% {lo:.4f}-{hi:.4f}); caps {dict(caps)};"
        f" decisions/run {sum(dec) / max(1, len(dec)):.1f}"
    )


def _parse_shards(spec: str | None, total: int) -> list[int] | None:
    """解析逗号分隔的 0-based 分片索引（如 `'0'` 或 `'0,1'`），校验合法范围 `[0, total)`。"""
    if spec is None:
        return None
    out: list[int] = []
    seen: set[int] = set()
    for part in spec.split(","):
        s = part.strip()
        if not s:
            continue
        try:
            idx = int(s)
        except ValueError:
            raise EvalError(f"--shards expects comma-separated integers, got {spec!r}") from None
        if not 0 <= idx < total:
            raise EvalError(f"--shards index {idx} out of range 0..{total - 1}")
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    if not out:
        raise EvalError(f"--shards cannot be empty, got {spec!r}")
    return out


def run_cmd(args: argparse.Namespace, argv: Sequence[str]) -> int:
    panel = P.runner_panel(args.panel)
    P.check_slice(panel, args.seed_start, args.n)
    if panel.sealed and not args.sealed:
        raise EvalError(f"{panel.name} is sealed: pass --sealed (P4)")
    if args.sealed and not panel.sealed:
        raise EvalError("--sealed is for the sealed panels TEST and SMOKE_SEALED")
    loose = [f for f in ("allow_unpinned", "allow_dirty", "allow_plain_wheel") if getattr(args, f)]
    if panel.sealed and loose:
        raise EvalError(f"{panel.name} takes no --{loose[0].replace('_', '-')}")
    if panel.sealed and args.shards:
        raise EvalError(f"{panel.name} takes no --shards")
    if args.procs < 1:
        raise EvalError("--procs must be positive")
    if args.games < 1:
        raise EvalError("--games must be positive")
    if args.torch_threads < 1:
        raise EvalError("--torch-threads must be positive")
    ranges = shard_ranges(args.seed_start, args.n)
    shard_indices = _parse_shards(args.shards, len(ranges))
    for kv in args.set_env:
        if "=" not in kv or not kv.split("=", 1)[0]:
            raise EvalError(f"--set-env needs K=V, got {kv!r}")
    pin = Path(args.pin).expanduser().resolve() if args.pin else None
    if pin is None and not args.allow_unpinned:
        raise EvalError("pass --pin <pinned wheel dir> (or E2E_PIN); --allow-unpinned off TEST")
    if pin is not None and not pin.is_dir():
        raise EvalError(f"--pin {pin}: not a directory")

    evals = Path(args.evals).expanduser().resolve()
    if os.environ.get(CLEAN_MARKER) != "1":
        # 干净环境会移除 E2E_PIN / E2E_EVALS：将它们已解析的路径显式传入参数。
        full = [*argv, "--evals", str(evals)]
        if pin is not None:
            full += ["--pin", str(pin)]
        reexec_clean("ppo.e2e.evaluate", full, pin, args.set_env)

    # 此处开始已处于干净环境中。
    from ppo import wheel_guard

    info = wheel_guard.wheel_build_info()
    so_path = os.path.realpath(str(info.get("so_path") or ""))
    if pin is not None and not so_path.startswith(str(pin) + os.sep):
        raise EvalError(f"sts2_rs imported from {so_path}, not from the pin {pin}")
    try:
        guard = wheel_guard.check_training_wheel(allow_plain=args.allow_plain_wheel, warn=False)
    except SystemExit as e:
        raise EvalError(f"wheel_guard refused the wheel:\n{e}") from None
    import sts2_client

    try:
        eval_stamps()  # 进程池在此记账的错误行（挂起或崩溃的 Worker）也会携带这些戳记
    except sts2_client.GameVersionMismatch as e:
        raise EvalError(str(e)) from None
    sha, dirty = git_head()
    if dirty and not args.allow_dirty:
        raise EvalError(f"worktree {_REPO} has uncommitted changes; evaluate from a clean commit")
    ckpt = str(Path(args.ckpt).resolve()) if args.ckpt else "-"
    if args.ckpt and not Path(ckpt).is_file():
        raise EvalError(f"--ckpt {ckpt}: no such file")
    ident = {
        "sha": sha,
        "pin": str(pin) if pin else "-",
        "so_sha256": so_digest(so_path) if so_path else "-",
        "ckpt": ckpt,
        "ckpt_sha256": sha256_file(Path(ckpt)) if args.ckpt else "-",
        "dirty": "1" if dirty else "0",
    }

    panel_dir = evals / panel.name
    arm_dir = panel_dir / args.arm
    panel_dir.mkdir(parents=True, exist_ok=True)
    if panel.sealed:
        panel_dir.chmod(0o700)
    for sub in ("meta", "shards", "logs", "retry", "work"):
        (arm_dir / sub).mkdir(parents=True, exist_ok=True)
    lock = open(arm_dir / ".lock", "w", encoding="utf-8")  # 持有文件锁直至进程退出
    if os.name != "nt":
        import fcntl

        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise EvalError(f"another evaluate holds {arm_dir / '.lock'}") from None

    config = _config_text(args, ident)
    cfg_path = arm_dir / "meta" / "config.txt"
    if cfg_path.is_file():
        old = cfg_path.read_text(encoding="utf-8")
        if old != config:
            diff = [ln for ln in config.splitlines() if ln not in old.splitlines()]
            raise EvalError(
                f"{arm_dir} was produced by a different config ({diff[:3]}...); use a new ARM name"
            )
    else:
        write_atomic(cfg_path, config)
    write_atomic(
        arm_dir / "meta" / "wheel_guard.txt",
        wheel_guard.wheel_banner(guard) + "\n" + json.dumps(guard, indent=2, sort_keys=True) + "\n",
    )
    with open(arm_dir / "meta" / "calls.log", "a", encoding="utf-8") as f:
        stamp = dt.datetime.now().astimezone().strftime("%FT%T%z")
        f.write(f"{stamp} {' '.join(argv)}\n")

    # 分片执行：仅运行选定且尚未完成的分片，待该分片所有 seed 收齐后再原子落盘。
    selected = ranges if shard_indices is None else [ranges[i] for i in shard_indices]
    todo = [
        (lo, hi)
        for lo, hi in selected
        if not shard_complete(arm_dir / "shards" / f"s{lo}_{hi}.jsonl", lo, hi)
    ]
    worker_cfg = {
        "handler": "ppo.e2e.evaluate:Player",
        "handler_args": {
            "env_spec": args.env,
            "policy_spec": args.policy,
            "ckpt": None if ckpt == "-" else ckpt,
            "device": args.device,
            "log_dir": str(arm_dir / "actions"),
        },
        "quiet_stdout": bool(args.sealed),
        "stderr_log": str(arm_dir / "logs" / "workers.log") if args.sealed else None,
        "games": args.games,
        "torch_threads": args.torch_threads,
    }
    print(
        f"evaluate: {args.arm} {panel.name} seeds {args.seed_start}..{args.seed_start + args.n - 1}"
        f" at {sha[:12]}; {len(todo)} of {len(ranges)} shard(s) to run, {args.procs} procs"
        + (f" x {args.games} games" if args.games > 1 else "")
        + (f" x {args.torch_threads}t" if args.torch_threads > 1 else "")
        + (f" (shards {args.shards})" if shard_indices is not None else ""),
        flush=True,
    )
    pending: dict[tuple[int, int], dict[int, dict[str, Any]]] = {r: {} for r in todo}
    part_files = {
        r: open(arm_dir / "work" / f"s{r[0]}_{r[1]}.jsonl.part", "w", encoding="utf-8")
        for r in todo
    }
    errors_in_shards = 0

    def make_error(seed: int, why: str) -> dict[str, Any]:
        return error_row(seed, args.policy, why)

    def on_row(seed: int, row: dict[str, Any]) -> None:
        nonlocal errors_in_shards
        r = next(x for x in todo if x[0] <= seed < x[1])
        pending[r][seed] = row
        errors_in_shards += row.get("outcome") == "error"
        part_files[r].write(_dump(row))
        part_files[r].flush()
        if len(pending[r]) == r[1] - r[0]:
            body = "".join(_dump(pending[r][s]) for s in range(r[0], r[1]))
            write_atomic(arm_dir / "shards" / f"s{r[0]}_{r[1]}.jsonl", body, arm_dir / "work")
            part_files[r].close()
            (arm_dir / "work" / f"s{r[0]}_{r[1]}.jsonl.part").unlink()
            done = sum(1 for x in todo if len(pending[x]) == x[1] - x[0])
            _log(
                arm_dir,
                f"shard s{r[0]}_{r[1]} done ({done}/{len(todo)}); errors so far {errors_in_shards}",
            )

    try:
        pool = Pool(worker_cfg, args.procs, args.hang_timeout, on_row, make_error, games=args.games)
        pool.run(s for lo, hi in todo for s in range(lo, hi))
    finally:
        for f in part_files.values():
            f.close()

    # 出错的 seed 使用同一二进制文件重跑一次（P2）。
    retried = {int(p.name[1:-6]) for p in (arm_dir / "retry").glob("s*.jsonl")}
    errored = []
    for lo, hi in selected:
        with open(arm_dir / "shards" / f"s{lo}_{hi}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("outcome") == "error" and r["seed"] not in retried:
                    errored.append(r["seed"])
    if errored:
        print(f"evaluate: re-running {len(errored)} errored seed(s) once", flush=True)

        def on_retry(seed: int, row: dict[str, Any]) -> None:
            write_atomic(arm_dir / "retry" / f"s{seed}.jsonl", _dump(row), arm_dir / "work")

        Pool(worker_cfg, args.procs, args.hang_timeout, on_retry, make_error, games=args.games).run(
            errored
        )

    all_complete = all(
        shard_complete(arm_dir / "shards" / f"s{lo}_{hi}.jsonl", lo, hi) for lo, hi in ranges
    )
    rows, retry_rows = [], {}
    for p in (arm_dir / "retry").glob("s*.jsonl"):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                retry_rows[r["seed"]] = r
    read_ranges = ranges if all_complete else selected
    n_rows = errs = 0
    for lo, hi in read_ranges:
        with open(arm_dir / "shards" / f"s{lo}_{hi}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                n_rows += 1
                if r.get("outcome") == "error" and r["seed"] in retry_rows:
                    r = retry_rows[r["seed"]]
                errs += r.get("outcome") == "error"
                if not args.sealed:
                    rows.append(r)
    if all_complete:
        digest = write_manifest(arm_dir, panel_dir / f"{args.arm}.sha256")
        print(f"evaluate: {args.arm} {panel.name} done: rows={n_rows} errors_after_retry={errs}")
        print(f"evaluate: manifest {panel_dir / (args.arm + '.sha256')} ({digest})")
        _log(arm_dir, f"done rows={n_rows} errors_after_retry={errs} manifest {digest}")
    else:
        n_done = sum(
            1
            for lo, hi in ranges
            if shard_complete(arm_dir / "shards" / f"s{lo}_{hi}.jsonl", lo, hi)
        )
        print(
            f"evaluate: {args.arm} {panel.name} partial ({n_done}/{len(ranges)} shards):"
            f" rows={n_rows} errors_after_retry={errs}"
        )
        _log(arm_dir, f"partial ({n_done}/{len(ranges)} shards) rows={n_rows} errs={errs}")
    if not args.sealed:
        print(f"evaluate: {_summary(rows)}")
    return 0


# ── report 子命令（仅限非密封面板） ───────────────────────────────────────


def report(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """生成 plan section 11 定义的 DEV 报告：胜率（WR）、A9-est、死亡分布、各 Boss 胜率、入场 HP 与上限统计。"""
    from ppo.e2e import stats as S

    scored = [r for r in rows if r.get("outcome") not in ("error", "timeout")]
    n = len(scored)
    wins = sum(1 for r in scored if r.get("won"))
    a9 = sum(1 for r in scored if r.get("won") or r.get("reached_second_boss") is True)

    def death_act(r: dict[str, Any]) -> int:
        end = r.get("end") or {}
        return int(end["act"] if "act" in end else (r.get("final") or {}).get("act_index", 0))

    deaths_act = Counter(death_act(r) for r in scored if not r.get("won"))
    deaths_boss: Counter[str] = Counter()
    boss: dict[str, dict[str, float]] = {}
    for r in scored:
        for b in r.get("bosses") or []:
            key = f"a{b['act']} {b.get('slot')} {b.get('boss')}"
            s = boss.setdefault(key, {"entered": 0, "won": 0, "hp_frac": 0.0, "potions": 0.0})
            s["entered"] += 1
            s["won"] += bool(b.get("won"))
            s["hp_frac"] += b["entry_hp"] / max(1, b["entry_max_hp"])
            s["potions"] += b.get("entry_potions", 0)
            if b.get("won") is False:
                deaths_boss[key] += 1
    per_boss = {
        k: {
            "entered": int(v["entered"]),
            "won": int(v["won"]),
            "conversion": v["won"] / v["entered"],
            "entry_hp_frac": v["hp_frac"] / v["entered"],
            "entry_potions": v["potions"] / v["entered"],
        }
        for k, v in sorted(boss.items())
    }
    dec = [r["n_decisions"] for r in scored if isinstance(r.get("n_decisions"), int)]
    return {
        "rows": len(rows),
        "scored": n,
        "missing": len(rows) - n,
        "wins": wins,
        "wr": wins / n if n else None,
        "wilson95": S.wilson(wins, n) if n else None,
        "a9est": a9 / n if n else None,
        "outcomes": dict(Counter(str(r.get("outcome")) for r in rows)),
        "caps": dict(Counter(str(r.get("cap")) for r in scored if r.get("cap"))),
        "deaths_by_act": dict(sorted(deaths_act.items())),
        "deaths_at_boss": dict(deaths_boss.most_common()),
        "per_boss": per_boss,
        "decisions_per_run": sum(dec) / len(dec) if dec else None,
    }


def report_cmd(args: argparse.Namespace) -> int:
    from ppo.e2e import score_test

    panel = P.runner_panel(args.panel)
    if panel.sealed:
        raise EvalError(f"report never reads a sealed panel; {panel.name} is read by score_test")
    evals = Path(args.evals).expanduser()
    try:
        arm = score_test.load_arm(evals, panel, args.arm, sealed_rules=False)
    except score_test.ReadStopped as e:
        raise EvalError(f"integrity: {e}") from None
    out = report([arm.rows[s] for s in sorted(arm.rows)])
    if args.json:
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    lo, hi = out["wilson95"] or (math.nan, math.nan)
    print(
        f"{args.arm} {panel.name}: WR {out['wins']}/{out['scored']} = {100 * (out['wr'] or 0):.2f}%"
        f" (Wilson {100 * lo:.2f}-{100 * hi:.2f}%), A9-est {100 * (out['a9est'] or 0):.2f}%,"
        f" missing {out['missing']}, decisions/run {out['decisions_per_run'] or 0:.1f}"
    )
    print(f"outcomes {out['outcomes']}  caps {out['caps']}")
    print(f"deaths by act {out['deaths_by_act']}")
    for k, v in out["per_boss"].items():
        print(
            f"  {k:<36} entered {v['entered']:>4}  won {v['won']:>4}  conv {100 * v['conversion']:5.1f}%"
            f"  entry HP {100 * v['entry_hp_frac']:5.1f}%  potions {v['entry_potions']:.2f}"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(prog="ppo.e2e.evaluate", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="play a policy on a panel slice")
    run.add_argument("arm")
    run.add_argument("panel", choices=sorted(P.RUNNER_PANELS))
    run.add_argument("n", type=int)
    run.add_argument("seed_start", type=int)
    run.add_argument("--policy", required=True, help="first | random | MODULE:FUNC")
    run.add_argument("--ckpt", default=None)
    run.add_argument(
        "--env", default=DEFAULT_ENV, help=f"raw | MODULE:FUNC (default {DEFAULT_ENV})"
    )
    run.add_argument("--device", default="cpu")
    run.add_argument("--procs", type=int, required=True)
    run.add_argument(
        "--games",
        type=int,
        default=1,
        help="runs each worker keeps open, their decisions batched into one policy call "
        "(with --device cuda:N: one forward for all of them)",
    )
    run.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="PyTorch/BLAS threads per worker process (default 1)",
    )
    run.add_argument(
        "--shards",
        default=None,
        help="comma-separated 0-based shard indices to run (unsealed panels only; e.g. 0 or 0,1)",
    )
    run.add_argument("--hang-timeout", type=float, default=DEFAULT_HANG_TIMEOUT_S)
    run.add_argument("--sealed", action="store_true")
    run.add_argument("--pin", default=os.environ.get("E2E_PIN") or None)
    run.add_argument(
        "--evals",
        default=os.environ.get("E2E_EVALS") or str(Path.home() / "runs" / "e2e" / "evals"),
    )
    run.add_argument("--set-env", action="append", default=[], metavar="K=V")
    run.add_argument("--allow-unpinned", action="store_true")
    run.add_argument("--allow-dirty", action="store_true")
    run.add_argument("--allow-plain-wheel", action="store_true")
    rep = sub.add_parser("report", help="the DEV report of an unsealed arm")
    rep.add_argument("arm")
    rep.add_argument("panel", choices=sorted(P.RUNNER_PANELS))
    rep.add_argument(
        "--evals",
        default=os.environ.get("E2E_EVALS") or str(Path.home() / "runs" / "e2e" / "evals"),
    )
    rep.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "run":
            return run_cmd(args, argv)
        return report_cmd(args)
    except (EvalError, P.PanelError) as e:
        print(f"evaluate: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
