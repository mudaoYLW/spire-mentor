"""版本工厂（version factory）：e2e campaign runs 的唯一构造入口。

对应 plan §3.1（WP1，GH #1097）。端到端 lane 的每一局 run 都在此构造，运行在
lane build 上（`ppo.e2e.build`：默认 v0.111.0，除非 `STS2_E2E_GAME_VERSION` 指定了
其他版本，GH #1535），处于 agent 模式，且所在进程在启动时通过 `STS2_GAME_VERSION`
选中了相同的 build：

    rm = new_run(seed)                     # 全新 run，已校验
    check_run(rm)                          # 任何非 env 直接构造的 run（如 clone）
    cs = check_fight(rm.combat_state())    # 每次战斗开始时校验
    cs = scenario_state(seed, ...)         # lane build 上的 scenario 战斗

Rust 从不读取 `STS2_GAME_VERSION`，因此调用 `RunManager(...)` 或
`build_scenario_state(...)` 时若未显式传入 `game_version=`，就会静默按 v0.107.1
进行模拟。每个辅助函数都会显式指定 build，再从引擎对象中读回核验。Python 侧确实会
读取该选择（combat context 的静态表、`PpoRunEnv` 的默认 build 以及 fight builders），
因此每个辅助函数还要求当前进程也选中了 lane build（`require_selection`）。版本不匹配
会抛出 `sts2_client.GameVersionMismatch`，其他不变量被破坏则抛出 `AssertionError`。
刻意不使用 `ValueError`：fight builders 会把 `ValueError` 视为“该行无法构建”并跳过
该行。所有检查均采用显式 `raise` 而非 `assert` 语句，以免 `python -O` 将其移除。

`tests/e2e/test_version_guard.py` 会在本包、`ppo/combat_ppo/`、`ppo/rollout_starts.py`
以及 `ppo/combat_bench/` 中任何未传 `game_version=` 的引擎调用处报错。
"""

from __future__ import annotations

import os
from collections.abc import Collection
from typing import Any

import sts2_client

from . import build as _build
from . import contracts as C

GAME_VERSION = _build.GAME_VERSION
# campaign 使用的角色。单个进程默认只玩一个角色：进程启动前由 `STS2_E2E_CHARACTER`
# 指定（spawn 出来的 worker 会像 game version 一样继承它）；未设置时默认为 Ironclad。
# 其他角色的样本行携带 "chars" fill event（GH #1373，SCHEMA.md section 13），因此其
# learner 需同时声明带 "chars" 的 `--filled` 和 `--character`。全角色 lane（`--mix`，
# `ppo.e2e.mix`，GH #1197）则改为向 `new_run` 传入每局 run 的角色，并向 `check_run`
# 传入该 lane 的角色集合。
CHARACTER_ENV = "STS2_E2E_CHARACTER"
# lane build 的可用角色列表（`build.characters`）：从 v0.113.0 起包含 The Fool。
CHARACTERS = _build.CHARACTERS


def _character() -> str:
    raw = os.environ.get(CHARACTER_ENV, "").strip()
    if not raw:
        return CHARACTERS[0]
    by_lower = {c.lower(): c for c in CHARACTERS}
    if raw.lower() not in by_lower:
        raise ValueError(f"{CHARACTER_ENV}={raw!r}: not one of {CHARACTERS}")
    return by_lower[raw.lower()]


CHARACTER = _character()

# 本进程的 Ironclad 样本行是否携带 "chars" fill event（即 Ironclad 对局中的充能球与
# Doom 字段）。其他角色的样本行始终携带该事件。learner 在 spawn workers 之前根据
# `--filled` 进行设置；未设置时，Ironclad 样本行遵循冻结 schema。
CHARS_ENV = "STS2_E2E_CHARS"


def fill_chars() -> bool:
    """本进程 `CHARACTER` 的样本行是否携带 "chars" 事件。"""
    return CHARACTERS[0] != CHARACTER or os.environ.get(CHARS_ENV, "") == "1"


def set_fill_chars(on: bool) -> None:
    """为本进程及其子进程声明（或取消）"chars" 事件。"""
    if on:
        os.environ[CHARS_ENV] = "1"
    else:
        os.environ.pop(CHARS_ENV, None)


# 本进程的样本行是否携带 "run-history" fill event：本幕已遇怪/精英、本局已遇事件及
# 问号房动态概率（严格诚实，不读取未来队列）。
RUN_HISTORY_ENV = "STS2_E2E_RUN_HISTORY"


def fill_run_history() -> bool:
    """本进程的样本行是否携带 "run-history" 事件。"""
    return os.environ.get(RUN_HISTORY_ENV, "") == "1"


def set_fill_run_history(on: bool) -> None:
    """为本进程及其子进程声明（或取消）"run-history" 事件。"""
    if on:
        os.environ[RUN_HISTORY_ENV] = "1"
    else:
        os.environ.pop(RUN_HISTORY_ENV, None)


# 本进程的样本行是否携带 "route-relic" fill event：全界面前方路线摘要（ROUTE_CTX /
# ROUTE_NEXT）与局外遗物 4 维计数器（R_CTR/R_HAS/R_WAX/R_MELT）。
ROUTE_RELIC_ENV = "STS2_E2E_ROUTE_RELIC"


def fill_route_relic() -> bool:
    """本进程的样本行是否携带 "route-relic" 事件。"""
    return os.environ.get(ROUTE_RELIC_ENV, "") == "1"


def set_fill_route_relic(on: bool) -> None:
    """为本进程及其子进程声明（或取消）"route-relic" 事件。"""
    if on:
        os.environ[ROUTE_RELIC_ENV] = "1"
    else:
        os.environ.pop(ROUTE_RELIC_ENV, None)


# 本进程的 run 是否提供药水弹窗（"ooc-potion" fill event，GH #1606，SCHEMA.md
# section 14）：在战斗外饮用或丢弃药水。learner 在 spawn workers 之前根据 `--filled`
# 进行设置；未设置时，run 既不提供也不触发这两种动作，样本行遵循冻结 schema。
OOC_POTION_ENV = "STS2_E2E_OOC_POTION"


def fill_ooc_potion() -> bool:
    """本进程的 run 是否携带 "ooc-potion" 事件。"""
    return os.environ.get(OOC_POTION_ENV, "") == "1"


def set_fill_ooc_potion(on: bool) -> None:
    """为本进程及其子进程声明（或取消）"ooc-potion" 事件。"""
    if on:
        os.environ[OOC_POTION_ENV] = "1"
    else:
        os.environ.pop(OOC_POTION_ENV, None)


# 本进程的 run 是否提供游戏原生的奖励界面（"#1069" fill event，GH #1620，SCHEMA.md
# section 17）：战斗胜利后按任意顺序领取或跳过各项奖励，以及跳过宝箱遗物。learner 在
# spawn workers 之前根据 `--filled` 进行设置；未设置时，run 会自动领取所有奖励，样本行
# 遵循冻结 schema。
REWARD_SCREEN_ENV = C.REWARD_SCREEN_ENV


def fill_reward_screen() -> bool:
    """本进程的 run 是否携带 "#1069"（reward screen）事件。"""
    return C.reward_screen_declared()


def set_fill_reward_screen(on: bool) -> None:
    """为本进程及其子进程声明（或取消）reward screen 事件。"""
    if on:
        os.environ[REWARD_SCREEN_ENV] = "1"
    else:
        os.environ.pop(REWARD_SCREEN_ENV, None)


# 本进程的 run 是否使用游戏原生的选牌界面（"deck-select" fill event，GH #1790，
# SCHEMA.md section 16）：多选 N 张牌的选牌界面在选完最后一张时统一生效，且选取期间
# 牌组保持原状。learner 在 spawn workers 之前根据 `--filled` 进行设置；未设置时，
# 每次选取立即生效，样本行遵循冻结 schema。
DECK_SELECT_ENV = C.DECK_SELECT_ENV


def fill_deck_select() -> bool:
    """本进程的 run 是否携带 "deck-select" 事件。"""
    return C.deck_select_declared()


def set_fill_deck_select(on: bool) -> None:
    """为本进程及其子进程声明（或取消）deck select 事件。"""
    if on:
        os.environ[DECK_SELECT_ENV] = "1"
    else:
        os.environ.pop(DECK_SELECT_ENV, None)


ASCENSION_ENV = "STS2_E2E_ASCENSION"
ASCENSION = int(os.environ.get(ASCENSION_ENV, "10"))
MODE = "agent"
ACT1 = "roll"
# `RunManager` 接收 i32 类型的 seed；campaign 的 seed 均为非负整数。
SEED_LIMIT = 2**31


def require_selection() -> None:
    """除非本进程已选中 lane build（`GAME_VERSION`），否则抛出异常。

    Rust 会忽略该选择，但 Python 侧会读取它：包括 combat context 的静态表
    （`static_tables.card_types()`）、`PpoRunEnv` 的默认 build，以及
    `rollout_starts` 和 `combat_bench` 的战斗。若进程选中了其他版本，就会在此构建
    lane build 的对局，却用另一版本的静态表对其进行编码。

    Raises:
        sts2_client.GameVersionMismatch: 当前进程选中了其他 build。
    """
    if sts2_client.GAME_VERSION != GAME_VERSION:
        raise sts2_client.GameVersionMismatch(
            f"this process selects {sts2_client.GAME_VERSION}, the campaign needs "
            f"{GAME_VERSION}: set {sts2_client.GAME_VERSION_ENV}={GAME_VERSION} before "
            "the process starts (spawned workers inherit it) or call "
            "sts2_client.set_game_version"
        )


def new_run(
    seed: int, *, character: str | None = None, interactive_potion_swap: bool = True
) -> Any:
    """构造一局全新的 campaign run：角色为 `character`（None 表示本进程的 `CHARACTER`，
    除非 `STS2_E2E_CHARACTER` 指定了其他角色，否则默认为 Ironclad），难度 A10，运行在
    lane build 的 agent 模式下，从 Neow 起步，Act 1 由 seed 随机掷出。

    Args:
        seed: 对局种子，取值范围为 [0, 2**31)。
        character: 本局角色，须属于 `CHARACTERS`（mix lane 按局抽取，`ppo.e2e.mix`）；
            None 表示使用本进程默认角色。
        interactive_potion_swap: 药水栏已满时获得药水奖励是否弹出 `potion_swap` 决策。
            student 训练时开启（D4）；R1 风格对照组传入 False。

    Raises:
        sts2_client.GameVersionMismatch: 当前进程选中了其他 build
            （`require_selection`），或引擎实际构建了其他 build。
        AssertionError: seed 越界、引擎构建的对局属性不符（`check_run`），或
            `character` 不在 `CHARACTERS` 中。
    """
    import sts2_rs

    require_selection()
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < SEED_LIMIT:
        raise AssertionError(f"seed {seed!r} outside [0, 2**31)")
    char = CHARACTER if character is None else str(character)
    if char not in CHARACTERS:
        raise AssertionError(f"character {char!r} not one of {CHARACTERS}")
    rm = sts2_rs.RunManager(
        seed,
        character=char,
        ascension_level=ASCENSION,
        neow_start=True,
        act1=ACT1,
        game_version=GAME_VERSION,
        mode=MODE,
        interactive_potion_swap=interactive_potion_swap,
        ooc_potion_actions=fill_ooc_potion(),
        reward_screen=fill_reward_screen(),
        deck_select_screens=fill_deck_select(),
    )
    return check_run(rm, characters=(char,), interactive_potion_swap=interactive_potion_swap)


def check_run(
    rm: Any, *, characters: Collection[str] | None = None, interactive_potion_swap: bool = True
) -> Any:
    """核验 `rm` 确实为合法的 campaign run 后将其返回。

    依次校验 build（`GAME_VERSION`）、模式（agent）、potion-swap 标志、角色、
    Ascension 等级、药水弹窗（"ooc-potion"）、奖励界面（"#1069"）以及选牌界面
    （"deck-select"）。对 env 持有的每一个并非刚由 `new_run` 构造的 run（如 clone、
    practice 快照或其他模块构造的 run）都应调用本函数。`characters` 为该 lane 允许的
    角色集合（mix lane 的角色集，`ppo.e2e.mix`）；None 表示仅允许本进程的 `CHARACTER`。

    Raises:
        sts2_client.GameVersionMismatch: `rm` 模拟了其他 build，或当前进程选中了其他
            build（`require_selection`）。
        AssertionError: `rm` 的模式、标志位、角色或 Ascension 不匹配。
    """
    require_selection()
    sts2_client.check_game_version(rm, GAME_VERSION, what="RunManager")
    lane = (CHARACTER,) if characters is None else tuple(characters)
    got = (rm.mode, rm.interactive_potion_swap, rm.character, rm.ascension_level)
    if got[:2] != (MODE, interactive_potion_swap) or got[3] != ASCENSION or got[2] not in lane:
        want = (MODE, interactive_potion_swap, lane[0] if len(lane) == 1 else lane, ASCENSION)
        raise AssertionError(
            "RunManager is not a campaign run: (mode, interactive_potion_swap, "
            f"character, ascension_level) = {got}, expected {want}"
        )
    if bool(rm.ooc_potion_actions) != fill_ooc_potion():
        raise AssertionError(
            f"RunManager ooc_potion_actions={rm.ooc_potion_actions}, the process "
            f'{"declares" if fill_ooc_potion() else "does not declare"} the "ooc-potion" '
            "fill event (factory.fill_ooc_potion)"
        )
    if bool(getattr(rm, "reward_screen", False)) != fill_reward_screen():
        raise AssertionError(
            f"RunManager reward_screen={getattr(rm, 'reward_screen', False)}, the process "
            f'{"declares" if fill_reward_screen() else "does not declare"} the "#1069" '
            "(reward screen) fill event (factory.fill_reward_screen)"
        )
    if bool(getattr(rm, "deck_select_screens", False)) != fill_deck_select():
        raise AssertionError(
            f"RunManager deck_select_screens={getattr(rm, 'deck_select_screens', False)}, "
            f"the process {'declares' if fill_deck_select() else 'does not declare'} the "
            '"deck-select" fill event (factory.fill_deck_select)'
        )
    return rm


def check_fight(cs: Any, *, what: str = "combat state") -> Any:
    """核验 `cs` 确实在模拟 lane build 后返回：即每次战斗开始时的版本检查。

    读取 `CombatState.game_version` 属性，从而让未指定版本的 `build_scenario_state`
    或来自其他 build 对局的状态在这里立刻失败，避免静默使用旧版本的卡牌与怪物数值。

    Raises:
        sts2_client.GameVersionMismatch: `cs` 模拟了其他 build（或根本不是 combat
            state，例如战斗外的 None），或当前进程选中了其他 build（`require_selection`）。
    """
    require_selection()
    return sts2_client.check_game_version(cs, GAME_VERSION, what=what)


def scenario_state(*args: Any, game_version: str = GAME_VERSION, **kwargs: Any) -> Any:
    """在 lane build 上调用 `sts2_rs.build_scenario_state(*args, **kwargs)` 并校验。

    接收 `build_scenario_state` 原有参数：seed、character、deck、hp、max_hp、relics、
    encounter 以及其余关键字参数。

    Raises:
        sts2_client.GameVersionMismatch: `game_version` 指定了其他 build（本辅助函数仅
            构造 lane build）、引擎构建了其他 build，或当前进程选中了其他 build
            （`require_selection`）。
    """
    import sts2_rs

    require_selection()
    # 不使用 `normalize_game_version`：它在遇到未知 build 时抛出的 ValueError 会被
    # fight builders 误判为可跳过的异常。
    if str(game_version).removeprefix("v") != GAME_VERSION.removeprefix("v"):
        raise sts2_client.GameVersionMismatch(
            f"scenario_state builds {GAME_VERSION} only, not {game_version!r}"
        )
    cs = sts2_rs.build_scenario_state(*args, game_version=GAME_VERSION, **kwargs)
    return check_fight(cs, what="scenario state")
