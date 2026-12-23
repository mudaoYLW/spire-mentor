"""战役环境（WP2）：单局 Ironclad A10 v0.111.0 对局，按顺序产出每个已存储决策。

参见计划文档 `docs/plans/2026-11-02-ironclad-e2e-ppo-v0111.md`：§3.2（决策）、§3.3（练习片段，
见 `practice.py`）、§6（奖励，以及单条存储行的含义）、§7（Teacher-acting 单元）。
PREREG-0（`docs/experiments/2026-11-03-ironclad-e2e-v111/PREREG.md`）固定了奖励与上限配置。

`E2EEnv` 遍历单个片段（segment）：既可以是自 Neow 开始的完整对局，也可以是从某个已捕获地图决策
开始的练习片段。它会按顺序产出每个 *已存储* 决策（包括战斗内和战斗外 OOC），并在结束时返回
一个 `E2ETerminal`::

    env = E2EEnv(seed)
    d = env.reset()
    while isinstance(d, E2EDecision):
        d = env.step(actor.choose(d))  # 合并类索引，见 `E2EDecision.members`

**已存储决策（Stored decisions）。** 当且仅当某一步具有至少两个合并类时才会被存储（计划文档
Appendix A）。仅有一个合法动作或一个合并类的步骤会在此直接执行，不经过前向传播也不产生数据行
（自动推进 auto-advance），但战斗的 `IntentLog` 仍会观察每一个可能改变它的步骤
（encode.py:59-66）：该日志仅在每回合第一步记录，因此同一回合后续的强制步骤会跳过无人读取的
快照生成（`FAST_PATHS`）。

**分类与去重遵循 Schema 规范**（`ppo.e2e.contracts`，SCHEMA.md §5-§6）：
`classify_combat` / `classify_ooc` 根据动作集合（而非 `phase()`，因为待处理的牌组操作和药水
替换会抢占阶段）给出决策类型（`E2EDecision.dtype`，即 `contracts.DT` id）以及每个成员的动作
种类。若动作种类超出所属决策类型范围，会抛出 `contracts.SchemaError`，以错误终止当前片段并
计入 `unknown`。在读取事件选项之前会先绑定事件（`materialize_event`，#300/#302）。成员按
`contracts.combat_class_keys`（基于 belief view）和 `contracts.ooc_class_keys` 合并；每个类
的代表为其第一个成员。绝不使用 `play_edge_key`（snapshot.py:487-503）。

已记录的偏差：SCHEMA.md §5 规则 T6 规定已打出过的 Rampage 与全新副本保持分离，因为前者具有
更高的 `base_damage`。但在 W1 上两者的 `base_damage` 均读作 10；已打出副本的 +5 仅存于
`combat_vars.rampage_damage`（`_card()` 会丢弃它），且 `card_damage_preview()` 对两者均显
示 10（已打出副本实际造成 15 点伤害）。因此 `contracts.card_key` 会将两者合并。环境通过
`FACE_VARS` 中的单卡牌面变量细化每个出牌键，从而维持 T6。该细化只会拆分合并类，因此关于成员的
所有 Schema 不变量（字节完全相同的 Token）依然成立。

**数据行与奖励**（plan §6，PREREG-0）：胜利 +1.0；每击败一个 Boss +0.05（Act 1、Act 2、
Act 3 第一个 Boss；击败后直接结束整局的最终 Boss 仅获得胜利奖励）；每到达新楼层 +0.002；
死亡或触及上限为 0；无 HP shaping。`rewards[t]` 表示从第 t 条存储行到下一条存储行（或终局）
之间转移过程累积的全部奖励（包含自动推进步骤），即 `review/scripts/gae_two_chain.py` 中的
`rew[t]`。每个决策还携带 `reward`（刚分配给上一条行的奖励值），供流式消费者使用。在片段第一条
存储行之前累积的奖励（如练习片段的入口楼层）不属于任何行，计入 `unassigned_reward`。由此满足
`sum(rewards) == total_reward`（T4）。

在 v0.111.0 中，Act 3 的两个 Boss 并非在同一战斗阶段背靠背连续进行：Boss 1（第 45 层）会先
回到含单个强制 Move 的 `MapChoice`，再进入 Boss 2（第 46 层）。因此当阶段离开 combat 时战斗
即结束；仍保留 runslot.py 的回合重置检查（:287-292）作为兜底，并计入 `counts["round_reset"]`
（预期为 0）。

**上限（Caps）**（plan §3.2）：单场战斗最多 100 回合或 1,000 个已存储决策，单局最多 6,000 个
已存储决策；触及上限的片段按失败结束（`E2ETerminal.cap`），计入 >0.1% 告警统计。另设覆盖所有
步骤（含强制步骤）的总步数安全上限作为兜底。单决策上限（255 个成员、64 个合并类）在 SCHEMA.md
§7 中属于断言约束，违背时以错误终止片段并计入 `assert/members` 或 `assert/classes`
（`check_caps`）。

**Teacher-acting 单元**（plan §7，U0）：每个决策标注其所属 `unit`——战斗行为 `("fight", k)`，
OOC 行为 `("act", a)`——并用 `unit_start` 标记该单元的第一条存储行，以便 Actor 对每场战斗和
每一幕各采样一次 beta_act。

**Schema 环境决策对象**（SCHEMA.md §8.1）：`E2EDecision.decision` 是与该存储决策对应的
`contracts.EnvDecision`，可被 `contracts.validate_decision` 校验并交由 Tokenizer 编码。
`E2EDecision` 自身在战斗中保留 `actions` 为实时 `cs.legal_actions()`，供各 Teacher 读取
（wp/4b-net）；而 `EnvDecision` 中的 `actions` 是 belief view 索引空间中的成员。无论哪种方式，
Actor 均通过 `E2EEnv.step(c)` 执行动作，环境会应用类 `c` 的实时代表动作。通过 `EnvConfig` 传入
的 `contracts.Tokenizer` 按 §8.2 驱动：每场战斗开始时调用 `reset_fight()`，每个战斗步骤（含
强制步骤）在执行动作前调用 `observe(policy)`；由 Actor 调用 `encode`。

**F9 不变量检查**（plan §3.5）：每一步（含强制步骤）都会经过 `InvariantChecker.maybe_check`
（`ppo.e2e.invariants`），由其独立 RNG 按 1% 概率抽检。违规项会计入计数（`f9/violations`、
`f9/<code>`），且前若干条会保存在 `E2EEnv.f9_violations` 中随片段结束记录一并由 Actor 上报；
只要片段不是在步数上限处终止（挂死情形：PREREG Amendment 9，`learner._f9_hung`），任意一条
违规都会触发 lane stop（plan §8），因此调用方需读取这些计数。
"""

from __future__ import annotations

import collections
import functools
import hashlib
import itertools
import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import sts2_client

from ppo.e2e import contracts as C
from ppo.e2e import factory
from ppo.e2e.invariants import SAMPLE_RATE, InvariantChecker
from ppo.env import (
    CombatTurn,
    PpoRunEnv,
    Terminal,
    assert_encodable,
    classify_surface,
)
from ppo.env import Decision as RunDecision

# ── 战役对局配置（plan §3.1） ────────────────────────────────────────────────

GAME_VERSION = factory.GAME_VERSION
CHARACTER = factory.CHARACTER
ASCENSION = factory.ASCENSION

# ── 奖励配置（PREREG-0 "Reward"） ────────────────────────────────────────────

R_WIN = 1.0
R_BOSS = 0.05
R_FLOOR = 0.002

# ── 上限配置（plan §3.2） ────────────────────────────────────────────────────

MAX_FIGHT_TURNS = C.MAX_FIGHT_TURNS  # 100
MAX_FIGHT_DECISIONS = C.MAX_FIGHT_DECISIONS  # 1,000
MAX_RUN_DECISIONS = C.MAX_RUN_DECISIONS  # 6,000
# 覆盖所有步骤（含强制步骤）。不属于计划上限，仅用于防止已存储决策上限无法察觉的
# 强制步骤死循环。无敌随机策略每局约需 8,000 步。
MAX_RUN_STEPS = 200_000

F9_P = SAMPLE_RATE

# ── 决策类型与动作种类（contracts.py §6, §8） ────────────────────────────────

COMBAT = "combat"  # 战斗数据行的 E2EDecision.kind
OOC = "ooc"

# 战斗动作的 run 级表现形式（战斗中 `RunManager.available_actions()` 返回的动作名）。
COMBAT_RUN_KINDS = frozenset(
    {
        "play_card",
        "end_turn",
        "drink_potion",
        "combat_resolve_choice",
        "combat_resolve_choice_take_first",
        # 启用药水弹窗（"ooc-potion"，GH #1606）的对局中战斗内的弃置药水动作。
        # 环境在战斗中从 `cs.legal_actions()` 决策，其中不包含该动作。
        "discard_potion",
    }
)
# 药水弹窗对应的 run 动作（"ooc-potion" fill event，GH #1606）。在声明启用该特性的对局中，
# 它们会附加在每个战斗外界面的固有动作之后。
OOC_POTION_ACTIONS = frozenset({"use_potion_ooc", "discard_potion"})
# 奖励界面的 run 动作（"#1069" fill event，GH #1620）：run 编码器对其无对应 surface，
# e2e Token 会直接携带每个动作指定的奖励信息。
REWARD_SCREEN_ACTIONS = frozenset({"take_reward", "skip_reward", "proceed_rewards"})
# run 编码器无需编码的 run 动作（fill event 专属动作）。
FILL_RUN_ACTIONS = OOC_POTION_ACTIONS | REWARD_SCREEN_ACTIONS

# 用于 F9 楼层水位线的片段唯一键（进程内唯一）。
_SEGMENT_SERIAL = itertools.count()


def dtype_name(dtype: int) -> str:
    """返回 `contracts.DECISION_TYPES[dtype].name`，例如 `COMBAT_TURN`、`NEOW`。"""
    return C.DECISION_TYPES[int(dtype)].name


def decision_type(actions: list[dict[str, Any]], rm: Any, obs: dict[str, Any] | None = None) -> int:
    """返回 run 级候选动作列表的 `contracts.DT` id：战斗 run 级动作返回 `COMBAT_TURN`，
    否则调用 `classify_ooc`（非法时抛出 `contracts.SchemaError`）。为兼容早期字符串形式
    调用方保留；`E2EDecision.dtype` 使用同一 id。"""
    if is_combat(actions):
        return C.DT["COMBAT_TURN"]
    return classify_ooc(actions, rm, obs or {})[0]


def is_combat(actions: list[dict[str, Any]]) -> bool:
    """判断 run 级候选动作列表是否属于战斗（仅依据动作种类，绝不依赖 phase）。"""
    return bool(actions) and all(a.get("action") in COMBAT_RUN_KINDS for a in actions)


def classify_ooc(
    actions: list[dict[str, Any]], rm: Any, obs: dict[str, Any]
) -> tuple[int, list[int]]:
    """结合对局上下文调用 `contracts.classify_ooc`，调用方式与 Schema 实测遍历一致
    （tests/e2e/test_contracts.py `_walk`）。异常时抛出 `contracts.SchemaError`。"""
    names = {a.get("action") for a in actions}
    event = rm.current_event_name() if "event_choice" in names else None
    grant_n = len(rm.card_grant_options()) if "grant_deck_card" in names else None
    bundles = bool(obs.get("card_reward_bundles")) and "pick_card_reward" in names
    return C.classify_ooc(actions, event_name=event, bundles=bundles, grant_n_options=grant_n)


def ooc_keys(actions: list[dict[str, Any]], kinds: list[int], obs: dict[str, Any]) -> list[str]:
    """在 `contracts.ooc_payloads` 上调用 `contracts.ooc_class_keys`（其中 `obs` 为该决策的
    `PpoRunEnv.observe()` 输出）。"""
    return C.ooc_class_keys(kinds, C.ooc_payloads(obs, actions, kinds))


# ── 对局构建（plan §3.1：`ppo.e2e.factory` 是唯一构建入口） ──────────────────


def make_run_manager(
    seed: int, *, character: str | None = None, forced_card: str | None = None
) -> Any:
    """为 `seed` 构建战役 `RunManager`：调用 `factory.new_run` 构建并回读校验 `character`
    （None 表示进程默认角色）在 v0.111.0、agent 模式且启用交互式药水替换下的 A10 对局；
    若指定 `forced_card`（GH #1541，`ppo.e2e.forced`），则将该卡牌加入初始牌组。"""
    rm = factory.new_run(int(seed), character=character)
    if forced_card is not None:
        rm.force_add_card(str(forced_card))
    return rm


def _build_run(seed: int, rm: Any, cfg: EnvConfig) -> tuple[Any, str | None]:
    """获取环境的对局实例及其强制卡牌：直接使用传入的 `rm`，或按 `seed` 新建对局（附带
    `cfg.forced_card`，或转换为 `cfg.human_start`）。强制卡牌与人类开局均要求由环境自行构建对局。"""
    if rm is not None:
        if cfg.forced_card is not None or cfg.human_start is not None:
            raise ValueError(
                "EnvConfig.forced_card / human_start need a run the env builds (rm=None)"
            )
        return rm, None
    if cfg.human_start is not None:
        from .human import apply_start

        if cfg.forced_card is not None:
            raise ValueError("EnvConfig: a run has a forced card or a human start, not both")
        start = cfg.human_start
        if cfg.character is not None and cfg.character != start["character"]:
            raise ValueError(f"human start of {start['character']} for a {cfg.character} run")
        rm = make_run_manager(seed, character=start["character"])
        apply_start(rm, start, seed)
        return rm, None
    card = cfg.forced_card
    return make_run_manager(seed, character=cfg.character, forced_card=card), card


def check_campaign_run(rm: Any, *, characters: Collection[str] | None = None) -> Any:
    """调用 `factory.check_run`：除非 `rm` 回读满足战役对局要求（构建版本、模式、药水替换开关、
    属于 `characters`（None 表示进程默认角色）且匹配 Ascension 等级），否则抛出异常。对每个非本环境
    自行构建的对局均会调用。"""
    return factory.check_run(rm, characters=characters)


def run_characters(cfg: EnvConfig) -> tuple[str, ...] | None:
    """返回采用 `cfg` 的环境所接受的角色集合：优先取 lane 的 `cfg.characters`，否则取其自行构建的
    `cfg.character`，再否则为 None（进程默认角色）。"""
    if cfg.characters is not None:
        return tuple(cfg.characters)
    return None if cfg.character is None else (str(cfg.character),)


# ── 片段终止与进程终止边界 ───────────────────────────────────────────────────


class NoActions(RuntimeError):
    """引擎在未结束的对局中未提供任何合法动作（`E2EEnv._stall`）。"""


def is_rust_panic(ex: BaseException) -> bool:
    """判断 `ex` 是否为 PyO3 引擎内部的 panic：`pyo3_runtime.PanicException` 是一个未被任何
    可导入模块导出的 `BaseException`，因此按名称匹配（GH #335）。"""
    return any(
        c.__module__ == "pyo3_runtime" and c.__name__ == "PanicException" for c in type(ex).__mro__
    )


def ends_segment(ex: BaseException) -> bool:
    """判断环境驱动片段期间抛出的 `ex` 是应作为错误终局结束当前片段（`E2EEnv._error`，计入
    `error/<type>`），还是继续向外传播。

    G-schema 约定：引擎错误或断言失败（包括 Tokenizer 与 Schema 的断言）均视为单局错误而非
    Worker 崩溃；Rust panic 虽属 `BaseException`，同理处理。构建版本不匹配除外：来自 factory
    的战斗开始检查或对局检查的 `sts2_client.GameVersionMismatch`（一种 `AssertionError`）说明
    当前进程或引擎处于错误构建版本，后续所有片段都会以相同方式失败，因此必须向外传播。其余
    `BaseException`（`KeyboardInterrupt`、`SystemExit`、`GeneratorExit`）同样传播。Learner
    的 `GuardStop` 与 `NanStop` 仅在 Learner 进程中抛出，该进程不运行环境。
    """
    if isinstance(ex, sts2_client.GameVersionMismatch):
        return False
    return isinstance(ex, Exception) or is_rust_panic(ex)


# ── 去重（plan §3.2） ────────────────────────────────────────────────────────

# 会改变卡牌牌面的单卡副本变量：已打出副本累积的伤害或格挡（Rampage 每次打出 +5、Claw、
# Genetic Algorithm、Ritual Dagger、momentum）、本场战斗持续的 Ethereal，以及已消耗的一次性附魔
# （`enchantment_used`：Vigorous 会在卡牌首次打出前附加其数值，见 C# `Vigorous.AfterCardPlayed`；
# 在此之前于 `OnPlay` 生成的 Anger 复制体会保留该状态，导致手牌中可能同时存在已消耗与未消耗副本
# 并预览出不同伤害，#1097）。费用类变量已体现在有效 `cost` 中。
FACE_VARS = (
    "rampage_damage",
    "claw_buff",
    "genetic_algorithm_block",
    "ritual_dagger_damage",
    "momentum_damage",
    "ethereal_this_combat",
    "enchantment_used",
)

# `generic` 战斗变量属于其牌面一部分的卡牌（GH #1854）。Mad Science 将其 TinkerTime 模式
# （Attack / Skill / Power）及附加效果存于此变量中且跨战斗持久保存（`mad_science.rs`）；对其他
# 所有卡牌而言 `generic` 仅作临时计数器，因此仅对这些卡牌做细化。两种不同模式的 Mad Science 属于
# 不同卡牌：RL2 动作特征会读取该副本的卡牌类型，将它们合并会破坏 `check_members_identical`。
GENERIC_FACE_CARDS = frozenset({"MAD_SCIENCE"})


# 两项不改变任何存储行、合并类或轨迹的加速捷径（tests/e2e/test_env.py 会用两种路径完整回放对比）：
# 1）若战斗 `IntentLog` 已记录当前回合，则回合内的强制战斗步骤跳过诚实快照生成；
# 2）若某个 choose 动作所选内容未与其他任何 choose 动作重复，则跳过其结果快照计算。
# 在锁定 HP 的随机对局中，两者合计将每条存储行的环境耗时降低了 27%（从 450 us 降至 329 us）。
# 设为 False 可恢复普通路径。
FAST_PATHS = True


# 首发角色在传输层（`state_to_dict`）中的 `player.class` 值。其数据行保持冻结 Schema 的出牌分类；
# 其他角色的出牌键还会按星级费用（star cost）进一步拆分（GH #1407）。
_BASE_CLASS = "ironclad"


def _face_vars(raw_card: dict[str, Any], *, stars: bool = False) -> dict[str, Any]:
    """返回用于细化出牌键的变量：卡牌的 `FACE_VARS`（以及属于 `GENERIC_FACE_CARDS` 的卡牌的
    `generic`）；若启用 `stars`，还会包含与牌面印刷值不同的当前星级费用（`star_cost_live`，
    如本回合或本场战斗免费、Void Form、Brilliant Scarf）。仍处于印刷费用的副本不附加任何项，
    因此其键保持 Schema 原始形式。"""
    cv = raw_card.get("combat_vars") or {}
    fv = {k: cv[k] for k in FACE_VARS if cv.get(k)}
    if cv.get("generic") and raw_card.get("id") in GENERIC_FACE_CARDS:
        fv["generic"] = cv["generic"]
    if stars:
        live = raw_card.get("star_cost_live")
        if live is not None and live != raw_card.get("base_star_cost"):
            fv["star_cost_live"] = live
    return fv


def _shared_selections(choice: Any, acts: Any, piles: dict[str, Any]) -> set[int]:
    """返回其所选内容（按 `contracts.combat_class_keys` 的方式构造键）与至少另一个 choose 动作
    相同的 choose 动作下标集合。只有这些动作才可能合并，因此只有它们的结果快照有意义。"""
    sel = {
        i: tuple(
            sorted(C.choice_option_key(choice, int(x), piles) for x in a.get("selection") or [])
        )
        for i, a in enumerate(acts)
        if a.get("action") == "choose"
    }
    n = collections.Counter(sel.values())
    return {i for i, k in sel.items() if n[k] > 1}


def combat_keys(
    bv: Any, d_bv: dict[str, Any], acts: Any, legacy_acts: list[dict[str, Any]] | None = None
) -> list[str]:
    """为每个动作生成一个合并键：基于 `contracts.combat_class_keys`，并用卡牌的单副本牌面变量
    （`FACE_VARS`；参见模块文档中的 T6 偏差说明）细化每个出牌键。`acts` 必须位于 `bv` 的
    索引空间内（`snapshot.obs_actions`）。

    在其他角色的战斗中（`d_bv` 的 `player.class` 不是 Ironclad），出牌键还会按与牌面印刷值
    不同的星级费用进行细化，以便将本回合免费副本与付费副本拆分为两个类（GH #1407）。无论是否
    启用 "chars" 事件，Ironclad 的战斗始终保持 Schema 原始分类。

    choose 动作同时以结果和所选内容作为键，因此其结果仅在存在另一个 choose 选择相同内容时才
    影响分类。启用 `FAST_PATHS` 时，环境仅在该情形下计算结果：最终合并类与 Schema 完全一致，
    而独立成类的 choose 动作其键中的结果部分为空字符串。

    旧签名 `combat_keys(bv, d_bv, snap, acts)` 仍受兼容（忽略快照参数：Schema 键直接读取
    belief view 的原始手牌）。
    """
    from ppo.combat_ctx.snapshot import choose_outcome_key

    if legacy_acts is not None:
        acts = legacy_acts

    deck = d_bv["deck"]
    hand = deck.get("hand", [])
    pots = d_bv["player"].get("potions", [])
    choice = bv.pending_choice()
    shared = _shared_selections(choice, acts, deck) if FAST_PATHS and choice else None

    def outcome(i: int) -> str:
        if shared is not None and i not in shared:
            return ""  # 无其他 choose 选择相同内容：必然独立成类
        c = bv.clone()
        c.apply(acts[i])
        return choose_outcome_key(c)

    keys = C.combat_class_keys(acts, hand, pots, choice=choice, outcome=outcome, piles=deck)
    stars = d_bv["player"].get("class", _BASE_CLASS) != _BASE_CLASS
    out = []
    for k, a in zip(keys, acts, strict=True):
        if a.get("action") == "play":
            i = int(a["card_index"])
            fv = _face_vars(hand[i], stars=stars) if i < len(hand) else {}
            if fv:
                k = json.dumps([k, fv], sort_keys=True, default=str)
        out.append(k)
    return out


def classes_from_keys(keys: list[Any]) -> tuple[list[int], list[list[int]]]:
    """按首次出现顺序分配紧凑类 id，并按动作顺序收集每个类的成员下标列表。"""
    ids: dict[Any, int] = {}
    cls = [ids.setdefault(k, len(ids)) for k in keys]
    members: list[list[int]] = [[] for _ in ids]
    for i, c in enumerate(cls):
        members[c].append(i)
    return cls, members


def combat_view(cs: Any, room: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """构建单条战斗行所需的视图三元组：`(bv, sts2_rs.state_to_dict(bv), snapshot)`。

    其中 `bv` 为 `cs.belief_view(0)`，快照是在其上调用 `snapshot_from_parts` 得到的诚实快照
    （含手牌伤害与格挡预览及待处理选择），尚未由战斗 `IntentLog` 写入 `ehist`。
    """
    bv, d_bv = _belief(cs)
    return bv, d_bv, _snapshot(bv, d_bv, room)


def _belief(cs: Any) -> tuple[Any, dict[str, Any]]:
    """返回 `(cs.belief_view(0), state_to_dict(bv))`。构造视图不会修改 `cs`。"""
    import sts2_rs

    bv = cs.belief_view(0)
    return bv, sts2_rs.state_to_dict(bv)


def _snapshot(bv: Any, d_bv: dict[str, Any], room: str) -> dict[str, Any]:
    """生成诚实快照。"chars" 数据行的实时键由 Tokenizer 负责填充（`tactical.live_snapshot`，
    GH #1197）：未启用该事件的行无需为此付出开销。"""
    from ppo.combat_ctx.snapshot import snapshot_from_parts

    # 去除 C# 在敌人死亡时会清除的 Buff 后的尸体意图预报（GH #1835）。
    d_bv = bv.corpse_intents(d_bv) or d_bv
    return snapshot_from_parts(
        d_bv, bv.card_damage_preview(), bv.card_block_preview(), bv.pending_choice(), room
    )


@dataclass(frozen=True)
class CombatClasses:
    """与环境一致地完成分类与去重后的单步战斗状态（由 `merged_classes` 返回）。"""

    dtype: int  # contracts.DT：COMBAT_TURN 或 COMBAT_CHOICE
    kinds: list[int]  # 每个成员对应的 contracts 动作种类
    obs_actions: list[dict[str, Any]]  # 位于 belief view 索引空间中的成员动作
    classes: list[int]  # 每个成员对应的合并类 id
    members: list[list[int]]  # 按顺序排列的各合并类成员下标列表
    keys: list[str] = field(default_factory=list)  # 每个成员的去重键（`combat_keys`）


def merged_classes(
    cs: Any,
    legal: list[dict[str, Any]] | None = None,
    *,
    room: str = "monster",
    view: tuple[Any, dict[str, Any], dict[str, Any]] | None = None,
) -> CombatClasses:
    """完全按环境逻辑对单个战斗状态进行分类与去重。

    `legal` 默认为 `cs.legal_actions()`；`obs_actions[i]` 是 `legal[i]` 在 belief view 索引
    空间中的对应项。传入 `view` 可复用已有的 `combat_view(cs, room)`。若遇到 Schema 未知的
    动作种类，则抛出 `contracts.SchemaError`。
    """
    from ppo.combat_ctx.snapshot import obs_actions

    legal = cs.legal_actions() if legal is None else legal
    bv, d_bv, _snap = view if view is not None else combat_view(cs, room)
    dtype, kinds = C.classify_combat(legal, cs.pending_choice())
    acts = obs_actions(legal, cs.pending_choice(), bv.pending_choice())
    keys = combat_keys(bv, d_bv, acts)
    cls, members = classes_from_keys(keys)
    return CombatClasses(dtype, kinds, acts, cls, members, keys)


def combat_selection(choice: dict[str, Any] | None, kinds: list[int]) -> C.Selection:
    """根据 `bv.pending_choice()` 与各成员动作种类构造战斗选择中的未完成选择状态
    （SCHEMA.md §2.4）：引擎为每个尚未选中的选项提供一个 CHOOSE，因此缺少 CHOOSE 的选项数即
    已选数量。"""
    if choice is None:
        return C.NO_SELECTION
    opts = choice.get("cards") or choice.get("options") or []
    return C.Selection(
        min=int(choice.get("min_select") or 0),
        max=int(choice.get("max_select") or 0),
        picked=len(opts) - kinds.count(C.AK["CHOOSE"]),
        can_skip=C.AK["CHOOSE_DONE"] in kinds,
    )


def check_caps(
    n_members: int, n_classes: int, what: str, counts: collections.Counter | None = None
) -> None:
    """校验 Schema 规定的单决策上限（SCHEMA.md §7）：最多 255 个成员、64 个合并选项。

    SCHEMA.md 对越界采取断言语义，因此超限时片段会以错误终止。此处会先在 `counts` 中递增
    `assert/members` 或 `assert/classes`，便于预检报告指明原因。成员数上限在实践中可达：
    一次锁定 HP 的随机对局（seed 1300100278）在战斗第 88 回合于弃牌堆积累了 256 张 Anger，
    随后一次放回牌堆选择提供了 266 张牌共 12 个合并类。
    """
    over = [
        name
        for name, n, cap in (
            ("members", n_members, C.MAX_MEMBERS),
            ("classes", n_classes, C.MAX_OPTIONS),
        )
        if n > cap
    ]
    if over:
        if counts is not None:
            for name in over:
                counts[f"assert/{name}"] += 1
        raise C.SchemaError(
            f"{what}: {n_members} members / {n_classes} classes exceed "
            f"{C.MAX_MEMBERS} / {C.MAX_OPTIONS}"
        )


# ── 对局步进器 ───────────────────────────────────────────────────────────────


class _RunEnv(PpoRunEnv):
    """封装 factory 构建对局的 `PpoRunEnv(combat="yield")`，并在若干行为上做出调整。

    `_advance` 沿用父类逻辑（ppo/env.py:568-690），但有以下差异：

    * 通过动作种类（`is_combat`）而非 `phase()` 识别战斗，从而使抢占战斗的牌组操作或药水替换
      被视为 OOC 决策；
    * 满药水栏时的药水替换始终作为决策交由学生模型处理（D4），因此在构造时拒绝启用规则侧分支
      （#479，env.py:220-232）；
    * 每一次 Move（含强制移动）都会经过 `_take`，将移动前克隆的状态传给 `move_hook`（练习
      快照捕获，plan §3.3），随后每个动作执行后都会调用 `step_hook`（F9）；
    * 不记录逐步结算日志（单局约有 10^4 步）。
    """

    move_hook: Callable[[Any, dict[str, Any]], None] | None
    step_hook: Callable[[], None] | None
    grant_picked: int  # 自当前卡牌授予（grant）打开以来已执行的选取次数

    @classmethod
    def wrap(cls, rm: Any, seed: int, *, max_steps: int) -> _RunEnv:
        import sts2_rs

        if sts2_rs.potion_swap_is_rule_side():
            raise RuntimeError(
                "STS2_RUNAI_POTION_OC is set, so PpoRunEnv would resolve full-belt potion "
                "swaps rule-side; the campaign student decides them (plan D4). Unset it."
            )
        env = object.__new__(cls)
        env.seed = int(seed)
        env.ascension = int(rm.ascension_level)
        env.character = str(rm.character)  # 取对局自身角色（混训 lane 各局角色不同）
        env.sims = 0
        env.boss_sims = 0
        env.max_steps = int(max_steps)
        env.expert = False
        env.combat = "yield"
        env.surrogate_path = None
        env.combat_ckpt = None
        env.act1 = str(rm.act1)
        env.game_version = str(rm.game_version)
        env.curse_inject_p = 0.0
        env.injected_curse = None
        env.resolution_log = []
        env.rm = rm
        env.agent = None
        env._surrogate = None
        env.steps = 0
        env.decisions = 0
        env._pending_actions = None
        env.move_hook = None
        env.step_hook = None
        env.forced = collections.Counter()
        env.grant_picked = 0
        return env

    def _take(self, action: dict[str, Any]) -> Any:
        if action.get("action") == "grant_deck_card":
            # 属于选取动作而非 Sea Glass 的确认动作（`idx == len(options)`）：计入 `Selection.picked`。
            if int(action.get("idx") or 0) < len(self.rm.card_grant_options()):
                self.grant_picked += 1
        else:
            self.grant_picked = 0  # 任何其他动作都会结束当前卡牌授予流程
        hook = self.move_hook
        if hook is not None and action.get("action") == "move":
            before = self.rm.clone()
            res = self.rm.take_action(action)
            hook(before, action)
        else:
            res = self.rm.take_action(action)
        if self.step_hook is not None:
            self.step_hook()
        return res

    def combat_step(self) -> None:
        """为调用方已执行的单个战斗动作计数（与父类相同，但不写日志）。"""
        self.steps += 1

    def _advance(self, mode: str) -> RunDecision | CombatTurn | Terminal:
        rm = self.rm
        while True:
            if rm.is_over():
                return self._terminal("lost")
            if self.steps >= self.max_steps:
                return self._terminal("max_steps")
            phase = rm.phase()
            if phase == "event":
                rm.materialize_event()  # #302：在统计选项前先绑定事件
                phase = rm.phase()  # Fake Merchant 事件会作为商店打开（GH #1607）
            actions = rm.available_actions()
            if not actions:
                return self._terminal("no_actions")
            actions = self._mask_rejectable(phase, actions)
            if is_combat(actions):
                return CombatTurn(step_index=self.steps)
            if rm.pending_claws_select:
                self.forced["CARD_TRANSFORM"] += 1
                self._take(_claws_auto_pick(actions))
                self.steps += 1
                continue
            # run 编码器对药水弹窗和奖励界面无对应 surface；其余界面的固有动作仍须可编码。
            assert_encodable(
                [a for a in actions if a.get("action") not in FILL_RUN_ACTIONS], phase=phase
            )
            surface = classify_surface(phase, actions)
            if len(actions) == 1:
                self.forced[_forced_name(actions, rm)] += 1
                self._take(actions[0])
                self.steps += 1
                continue
            obs = self.observe(phase, surface)
            metrics = self.metrics_snapshot()
            self.decisions += 1
            self._pending_actions = actions
            return RunDecision(
                surface=surface or "unknown",
                phase=phase,
                actions=actions,
                obs=obs,
                metrics=metrics,
                step_index=self.steps,
            )

    def step(self, idx: int) -> RunDecision | CombatTurn | Terminal:
        if self._pending_actions is None:
            raise RuntimeError("step() without a pending decision")
        actions = self._pending_actions
        if not 0 <= idx < len(actions):
            raise IndexError(f"candidate idx {idx} out of range 0..{len(actions) - 1}")
        self._pending_actions = None
        result = self._take(actions[idx])
        if result in ("shop_purchase_failed", "shop_remove_card_failed", "invalid_for_phase"):
            raise RuntimeError(f"engine rejected action {actions[idx]!r}: {result}")
        self.steps += 1
        return self._advance("net")


def _claws_auto_pick(actions: list[dict[str, Any]]) -> dict[str, Any]:
    """用于结算 Claws 可选“最多选 6 张变为 Maul”选择的强制步骤。

    GH #1353：在达到上限前依次选取第一张候选牌，随后选择始终位于末尾的确认动作。
    这等价于按牌组顺序选取前 6 张候选牌，与该选择暴露之前引擎的内置行为一致。
    当前 Schema 中没有对应确认动作的种类，因此在 Schema 修订新增前该选择不交由策略决策。
    与 `sts2-e2e/src/env.rs` 中的 `claws_auto_pick` 保持镜像一致。
    """
    return actions[0]


def _forced_name(actions: list[dict[str, Any]], rm: Any) -> str:
    """获取单选项步骤对应的决策类型名，用于 `forced/<type>` 计数器。"""
    try:
        return dtype_name(classify_ooc(actions, rm, {})[0])
    except C.SchemaError:
        return f"unknown_kind:{actions[0].get('action')}"


# ── 产出对象 ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Segment:
    """`E2EEnv` 所遍历的片段：完整对局或练习片段（plan §3.3）。

    `end` 为 `terminal`（执行至对局终局：完整对局及双 Boss 片段）或 `first_ooc`（在首个 OOC
    决策处停止，生成仅用于价值估计的 bootstrap 行）。
    """

    kind: str = "run"
    cell: str | None = None  # 练习片段对应的 `contracts.CELLS` 名称
    end: str = "terminal"
    parent_seed: int | None = None
    parent_idx: tuple[int, ...] = ()
    capture_steps: int | None = None
    move: tuple[tuple[str, Any], ...] | None = None
    reseed: int | None = None
    uid: int | None = None  # 行批次中的 `run_uid`；None 表示使用对局 seed

    @property
    def cell_id(self) -> int:
        """行批次中的 `cell`：在 `contracts.CELLS` 中的索引，非练习片段为 255。"""
        return C.CELLS.index(self.cell) if self.cell is not None else C.CELL_NONE

    def header(self) -> dict[str, Any]:
        h: dict[str, Any] = {"kind": self.kind, "cell": self.cell, "end": self.end}
        if self.kind != "run":
            h.update(
                parent_seed=self.parent_seed,
                parent_idx=list(self.parent_idx),
                capture_steps=self.capture_steps,
                move=dict(self.move or ()),
                reseed=self.reseed,
                uid=self.uid,
            )
        return h


RUN = Segment()


@dataclass(eq=False)
class E2EDecision:
    """单条已存储决策：SCHEMA.md §1“每个决策占一行”。

    Actor 返回指向 `members` 的合并类索引（行批次中的 `action`）；环境会执行该类的代表动作，
    即其第一个成员。同一类中的成员经 Tokenizer 编码后逐字节完全相同（Tokenizer 会对此断言）。
    `classes` 对应行批次中的 `mem_class`，`cls_kind` 对应 `cls_kind`。

    `decision` 是与本决策对应的 Schema 对象 `contracts.EnvDecision`（SCHEMA.md §8.1），
    作为 Tokenizer 的输入。Tokenizer 读取 `policy()`（`contracts.PolicySource`），价值通路
    额外读取 `priv()`（`contracts.PrivSource`）。实时引用（`rm`、`cs`、`bv`）仅在下一次
    `step` 之前有效；调用方只能读取，不得修改。
    """

    row: int  # 当前存储行在片段中的下标：行批次中的 `t`
    kind: str  # COMBAT | OOC
    dtype: int  # contracts.DT id
    kinds: list[int]  # 每个成员对应的 contracts 动作种类
    actions: list[dict[str, Any]]  # 战斗中为 cs.legal_actions()（真实状态）；OOC 为 run 动作
    obs_actions: list[dict[str, Any]]  # 战斗中位于 bv 选项顺序空间（obs_actions）；OOC 同 actions
    classes: list[int]  # 每个成员所属的合并类 id
    members: list[list[int]]  # 按成员顺序排列的各合并类成员下标列表
    keys: list[str]  # 每个成员的去重键（`combat_keys`、`ooc_keys`）
    reward: float  # 刚刚分配给上一条存储行的奖励
    unit: tuple[str, int]  # ("fight", k) 或 ("act", a)：Teacher-acting 单元
    unit_start: bool  # 是否为 `unit` 的第一条存储行
    act: int
    floor: int
    rm: Any
    seed: int
    segment: Segment
    bootstrap: bool = False  # 仅用于价值估计的行：不执行动作，片段到此结束
    sel: C.Selection = C.NO_SELECTION  # 未完成的选择状态（COMBAT_CHOICE、CARD_GRANT）
    event_name: str | None = None  # EVENT 与 NEOW 下的 rm.current_event_name()
    # 仅战斗有效
    cs: Any = None
    bv: Any = None
    d_bv: dict[str, Any] | None = None  # sts2_rs.state_to_dict(bv)
    snap: dict[str, Any] | None = None  # 附加本场战斗 `ehist` 的诚实快照
    room: str | None = None  # monster / elite / boss
    fight: int | None = None  # 片段内的战斗序号
    turn: int | None = None  # 战斗的回合计数器
    fight_row: int | None = None  # 本场战斗中在此之前已存储的行数
    # 仅 OOC 有效
    run_obs: dict[str, Any] | None = None  # ppo.env.observe(...)：run Teacher 的输入
    metrics: dict[str, Any] | None = None
    surface: str | None = None  # ppo.env.classify_surface（粗粒度）
    fine_surface: str | None = None  # ppo.encoder.fine_surface

    @property
    def n_classes(self) -> int:
        return len(self.members)

    @property
    def is_combat(self) -> bool:
        return self.kind == COMBAT

    @property
    def dtype_name(self) -> str:
        return dtype_name(self.dtype)

    @property
    def cls_kind(self) -> list[int]:
        """每个合并类的动作种类（取其代表成员的动作种类）。"""
        return [self.kinds[m[0]] for m in self.members]

    @property
    def run_uid(self) -> int:
        return self.segment.uid if self.segment.uid is not None else self.seed

    @property
    def cell(self) -> int:
        return self.segment.cell_id

    def policy(self) -> PolicySource:
        """策略 Tokenizer 允许读取的视图（SCHEMA.md §8）。"""
        return PolicySource(self.bv, self.obs_actions, self.rm)

    def priv(self) -> PrivSource:
        """仅价值通路允许读取的特权视图（SCHEMA.md §8）。"""
        return PrivSource(self.cs, self.rm)

    def meta(self) -> RowMeta:
        """提取 `segment_rows` 所需字段，不含实时对象引用。"""
        return RowMeta(
            run_uid=self.run_uid,
            t=self.row,
            is_combat=self.is_combat,
            dtype=self.dtype,
            bootstrap=self.bootstrap,
            n_classes=self.n_classes,
            n_mem=len(self.actions),
            cell=self.cell,
            classes=tuple(self.classes),
            cls_kind=tuple(self.cls_kind),
        )

    @functools.cached_property
    def decision(self) -> C.EnvDecision:
        """将该决策转换为 Schema 的 `contracts.EnvDecision`（SCHEMA.md §8.1）。

        其中的 `actions` 是策略视角下的成员：战斗中位于 belief view 索引空间（`obs_actions`），
        战斗外为 run 动作。因此战斗中 `member_action(c)` 并非实时动作，执行动作须调用
        `E2EEnv.step(c)`。首次访问时惰性构造；与实时引用一样，仅在下一次 `step` 前有效。
        """
        cls, rep = C.merge_classes(self.keys)
        combat = self.is_combat
        return C.EnvDecision(
            run_uid=self.run_uid,
            t=self.row,
            dtype=self.dtype,
            actions=self.obs_actions,
            kinds=np.asarray(self.kinds, np.uint8),
            keys=list(self.keys),
            member_class=cls,
            rep=rep,
            policy=self.policy(),
            priv=self.priv(),
            sel=self.sel,
            event_name=self.event_name,
            obs=None if combat else self.run_obs,
            metrics=None if combat else self.metrics,
            cell=self.cell,
            fight_turn=int(self.turn or 0) if combat else 0,
            fight_decision=int(self.fight_row or 0) if combat else 0,
        )


@dataclass(frozen=True)
class RowMeta:
    """`segment_rows` 从单条已存储决策中读取的元数据。环境为每行保留一份（`E2EEnv.row_meta`），
    以便 Actor 在完成 Tokenize 后即可释放决策对象：保留一条 `E2EDecision` 约占用 75 KB Python
    对象及两个战斗状态（在一次锁定 HP 的随机对局中，保留 854 个决策占用了 62 MB 堆内存和
    177 MB RSS）。"""

    run_uid: int
    t: int
    is_combat: bool
    dtype: int
    bootstrap: bool
    n_classes: int
    n_mem: int
    cell: int
    classes: tuple[int, ...]
    cls_kind: tuple[int, ...]


# 策略允许执行的 run 级读取：`contracts.POLICY_CALLS` 中的 `rm.*` 名称，以及原始值含隐藏信息的
# 读取过滤器（`contracts.POLICY_FILTERS`）。fill event 会追加自身项（`contracts.FILL_POLICY_CALLS`：
# 例如 "chars" 会读取 `rm.character`）。
_POLICY_RM = frozenset(
    c.split(".", 1)[1]
    for c in (*C.POLICY_CALLS, *(c for cs in C.FILL_POLICY_CALLS.values() for c in cs))
    if c.startswith("rm.")
)
_POLICY_RM_FILTERS = {
    c.split(".", 1)[1]: f for c, f in C.POLICY_FILTERS.items() if c.startswith("rm.")
}


class RunFacade:
    """对局的只读外观（Facade）：仅暴露 `contracts.POLICY_CALLS` 中的 `rm.*` 读取接口
    （包含 `materialize_event`：它只会绑定已绑定的事件）。列入 `contracts.POLICY_FILTERS` 的
    读取会返回过滤器处理后的结果，绝不返回原始值：如 `event_option_infos()` 返回
    `honest_event_options(...)`（SCHEMA.md §8）。若底层 wheel 缺少某属性则抛出 `AttributeError`，
    因此调用方可使用 `hasattr` 检测。"""

    __slots__ = ("_rm",)

    def __init__(self, rm: Any) -> None:
        object.__setattr__(self, "_rm", rm)

    def __getattr__(self, name: str) -> Any:
        if name not in _POLICY_RM:
            raise AttributeError(f"{name!r} is not a policy read (contracts.POLICY_CALLS)")
        raw = getattr(object.__getattribute__(self, "_rm"), name)
        flt = _POLICY_RM_FILTERS.get(name)
        if flt is None:
            return raw
        if callable(raw):
            return lambda *args, **kwargs: flt(raw(*args, **kwargs))
        return flt(raw)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("the run facade is read-only")


class PolicySource:
    """单个决策或战斗步骤的 `contracts.PolicySource`。

    标准签名 `PolicySource(bv, legal, rm)`。早期单参数形式 `PolicySource(d)` 仍受兼容，
    适用于任何具有 `bv`、`obs_actions` 和 `rm` 属性的对象（如 `E2EDecision` 或 Tokenizer 的
    `RecordedDecision`）。"""

    __slots__ = ("_bv", "_legal", "_rm")

    def __init__(self, bv: Any, legal: list[dict[str, Any]] | None = None, rm: Any = None) -> None:
        if legal is None and rm is None:  # 兼容早期单参数形式：传入单个决策对象
            bv, legal, rm = bv.bv, bv.obs_actions, bv.rm
        self._bv = bv
        self._legal = legal
        self._rm = rm

    def belief(self) -> Any:
        """战斗中返回 `cs.belief_view(0)`，战斗外返回 None。"""
        return self._bv

    def legal(self) -> list[dict[str, Any]]:
        """返回成员动作列表（战斗中位于 belief view 的索引空间）。"""
        return self._legal

    def run(self) -> RunFacade:
        return RunFacade(self._rm)


class PrivSource:
    """单个决策的 `contracts.PrivSource`：仅供价值通路使用的特权读取接口。

    标准签名 `PrivSource(cs, rm)`。早期单参数形式 `PrivSource(d)` 仍受兼容，适用于任何具有
    `cs` 和 `rm` 属性的对象。"""

    __slots__ = ("_cs", "_rm")

    def __init__(self, cs: Any, rm: Any = None) -> None:
        if rm is None:  # 兼容早期单参数形式：传入单个决策对象
            cs, rm = cs.cs, cs.rm
        self._cs = cs
        self._rm = rm

    def true_state(self) -> Any:
        """返回真实战斗状态（`cs`），战斗外返回 None。"""
        return self._cs

    def act_rooms(self) -> Mapping[str, Any]:
        """返回当前幕的 `generated_rooms()` 记录（`generated_rooms()[act_index - 1]`，包含键
        `normal`、`elite`、`events_shuffled`、`boss`、`second_boss`）；若超过最后一幕则返回
        `{}`。直接返回原始记录（与 `tokens.RunPriv` 一致）：PRIV_RUN 会统计其队列并池化遭遇战。"""
        rooms = self._rm.generated_rooms()
        a = int(self._rm.act_index) - 1
        return rooms[a] if 0 <= a < len(rooms) else {}

    def future(self) -> list[Mapping[str, Any]]:
        """返回后续各幕的 `generated_rooms()` 记录（`generated_rooms()[act_index:]`），
        供 PRIV_RUN 读取后续 Boss 信息。

        不含未来地图：Schema 第 2 版虽将 `rm.act_map_for` 列为 PRIV 调用，但首发版本没有任何
        PRIV Token 读取它（SCHEMA.md §2.10，open question 17）。"""
        rm = self._rm
        return list(rm.generated_rooms()[int(rm.act_index) :])


@dataclass(eq=False)
class E2ETerminal:
    """片段终局记录。`reward` 为最后一条存储行的最终奖励增量。"""

    outcome: str  # won | lost | capped | bootstrap | error
    won: bool
    cap: str | None
    reward: float
    total_reward: float
    rewards: list[float]
    unassigned_reward: float
    rows: int
    steps: int
    floor: int
    act: int
    seed: int
    segment: Segment
    bosses: int
    reached_boss2: bool
    fingerprint: str
    log_idx: list[int]
    counts: collections.Counter
    error: str | None = None


# ── 战斗辅助 ─────────────────────────────────────────────────────────────────

ROOMS = ("monster", "elite", "boss")


def fight_room(rm: Any) -> str:
    room = (rm.current_room() or {}).get("room_type")
    return room if room in ROOMS else "monster"


@dataclass
class _Fight:
    seq: int
    room: str
    where: tuple[Any, ...]
    act: int
    floor: int
    ilog: Any
    round: int = 0
    rows: int = 0
    steps: int = 0


def run_fingerprint(rm: Any) -> str:
    """计算对局可观测状态与 RNG 状态的摘要指纹（用于回放校验、DEVBOSS 存储）。"""
    d: dict[str, Any] = {
        "phase": rm.phase(),
        "over": bool(rm.is_over()),
        "won": bool(rm.player_won),
        "act": int(rm.act_index),
        "floor": int(rm.total_floor()),
        "hp": int(rm.current_hp),
        "max_hp": int(rm.max_hp),
        "gold": int(rm.gold),
        "deck": [list(x) for x in rm.master_deck_detailed()],
        "ench": [list(x) if x else None for x in rm.master_deck_enchantments()],
        "relics": [str(x) for x in rm.relics()],
        "potions": [str(x) for x in rm.potions()],
        "rng": rm.rng_counters(),
        "coord": rm.map_coord(),
    }
    cs = rm.combat_state() if not rm.is_over() else None
    if cs is not None:
        # 完整的有序战斗状态（保留各牌堆顺序）。不使用 `rng_fingerprint`，因为它在原始状态下
        # 抽牌堆有 2 张及以上隐藏牌时会抛出异常。
        d["combat"] = int(cs.ordered_hash())
    blob = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


# ── 环境主体 ─────────────────────────────────────────────────────────────────


@dataclass
class EnvConfig:
    max_fight_turns: int = MAX_FIGHT_TURNS
    max_fight_decisions: int = MAX_FIGHT_DECISIONS
    max_run_decisions: int = MAX_RUN_DECISIONS
    max_run_steps: int = MAX_RUN_STEPS
    f9_p: float = F9_P
    # 每个 Worker 共享一个检查器实例，使其计数覆盖整个 Worker（`InvariantChecker.stats()`）。
    # 为 None 时，每个环境实例以 `f9_p` 创建各自的检查器。
    f9: InvariantChecker | None = None
    # 环境自身检查器将此处列出的 `invariants.KNOWN_ISSUES` 键记为容忍项而非违规项
    # （`f9/tolerated/known_<key>`）。默认为空元组，表示严格模式。
    f9_tolerate: tuple[str, ...] = ()
    # 练习快照采集回调：完整对局中每次 Move 进入精英或 Boss 节点前以 `Capture` 调用（plan §3.3）。
    # None 表示关闭采集（评估对局、练习片段）。
    on_capture: Callable[[Capture], None] | None = None
    # 由环境驱动的 `contracts.Tokenizer`（WP3b）：每场战斗开始时调用 `reset_fight()`，
    # 每个战斗步骤在执行动作前调用 `observe(policy)`（SCHEMA.md §8.2）。
    tokenizer: Any = None
    # 仅供测试暴露：跳过 factory 的版本守卫检查。
    allow_any_run: bool = False
    # 设为 True 时 `new_env` 构建 `rsenv.RsE2EEnv`（Rust 训练环境）而非 `E2EEnv`，
    # 并使用此 `sts2_rs.E2eRareMap` 对数据行做 Tokenize（None 表示不使用 RareMap）。
    rust: bool = False
    rust_rare: Any = None
    # 新建对局（`rm=None`）时使用的角色；None 表示进程默认角色（`factory.CHARACTER`）。
    # 混训 lane 的 Worker 会按局设置该字段（`ppo.e2e.mix`）。
    character: str | None = None
    # 对局校验所接受的角色集合（混训 lane 的角色集合：其练习起点可来自任一角色的对局）；
    # None 表示沿用 `character` 或进程默认角色。
    characters: tuple[str, ...] | None = None
    # GH #1197 蒸馏（`ScheduleCfg.distill_source` 为 "acting"）：当片段属于这些角色之一时，
    # 在其旁同步运行一个关闭 chars 的影子环境（`rsenv.RsE2EEnv`），由 Learner 的 Teacher 对其
    # 数据行打分。仅支持 Rust 环境。
    distill_shadow: tuple[str, ...] = ()
    # 影子环境的战斗数据行应用于其 S_ctx 内容槽位的 `sts2_rs.E2eRareMap`：与蒸馏 Teacher 自身
    # 训练数据行所携带的 RareMap 一致（`ScheduleCfg.distill_rare`）；None 表示保持 universe 行。
    distill_rare: Any = None
    # GH #1541：新建对局（`rm=None`）时强制加入初始牌组的卡牌 id（`ppo.e2e.forced`）；
    # None 表示普通对局。由 Worker 按局设置。
    forced_card: str | None = None
    # 人类开局快照（`ppo.e2e.human`，来自样本库记录）：新建对局（`rm=None`）在首个决策前会转换为
    # 该状态；None 表示普通对局。由 Worker 按局设置。
    human_start: dict[str, Any] | None = None


@dataclass
class Capture:
    """练习快照：Move 进入精英或 Boss 房间前一刻的对局状态。"""

    cell: str  # `contracts.CELLS` 中的名称
    snap: Any  # 执行 Move 前的 rm.clone()
    move: dict[str, Any]
    seed: int
    steps: int  # 执行 Move 时 run 环境的步数（回放键）
    rows: int  # 执行 Move 前已存储的行数
    idx: tuple[int, ...]  # 截至目前的动作日志（回放前缀）


class E2EEnv:
    """将单个片段（完整对局或练习片段）封装为已存储决策流。"""

    def __init__(
        self,
        seed: int,
        *,
        rm: Any = None,
        cfg: EnvConfig | None = None,
        segment: Segment = RUN,
    ) -> None:
        self.cfg = cfg or EnvConfig()
        self.seed = int(seed)
        self.segment = segment
        rm, self.forced_card = _build_run(self.seed, rm, self.cfg)
        self.human_start = self.cfg.human_start if segment.kind == "run" else None
        if not self.cfg.allow_any_run:
            check_campaign_run(rm, characters=run_characters(self.cfg))
        self.run = _RunEnv.wrap(rm, self.seed, max_steps=self.cfg.max_run_steps)
        self.rm = rm
        self.character = str(rm.character)
        if self.cfg.on_capture is not None and segment.kind == "run":
            self.run.move_hook = self._on_move
        # 数据行与奖励
        self.rows = 0
        self.rewards: list[float] = []
        self.total_reward = 0.0
        self.unassigned_reward = 0.0
        self._pending_r = 0.0
        self.max_floor = int(rm.total_floor())
        self.bosses = 0
        self.reached_boss2 = False
        # 战斗与单元
        self.fight: _Fight | None = None
        self.fights = 0
        self._units: set[tuple[str, int]] = set()
        # 账簿与统计
        self.row_meta: list[RowMeta] = []  # 每条存储行对应一项：`segment_rows` 的输入
        self.log_idx: list[int] = []
        self.counts: collections.Counter = collections.Counter()
        self._pending: E2EDecision | None = None
        self._done = False
        self._act3_bosses = 0
        self.f9 = self.cfg.f9
        if self.f9 is None:
            self.f9 = InvariantChecker(
                sample_rate=self.cfg.f9_p,
                seed=(self.seed << 32) ^ (int(segment.reseed or 0) & 0xFFFFFFFF),
                tolerate_known=self.cfg.f9_tolerate,
            )
        self._f9_key = ("e2e", next(_SEGMENT_SERIAL))  # 楼层水位线键：每个片段唯一
        self.f9_violations: list[str] = []
        self.run.step_hook = self._f9_step

    # ── 公开接口 ────────────────────────────────────────────────────────────

    def reset(self) -> E2EDecision | E2ETerminal:
        return self._drive(self.run.reset())

    def step(self, choice: int) -> E2EDecision | E2ETerminal:
        """执行当前待处理决策中合并类 `choice` 的动作（取其第一个成员）。"""
        d = self._pending
        if d is None:
            raise RuntimeError("step() without a pending decision")
        return self.step_action(d.members[int(choice)][0])

    def step_action(self, ai: int) -> E2EDecision | E2ETerminal:
        """执行动作 `ai`（当前待处理决策的 `actions` 下标）。"""
        from ppo.combat_bench.oracle import combat_to_rm

        d = self._pending
        if d is None:
            raise RuntimeError("step_action() without a pending decision")
        if d.bootstrap:
            raise RuntimeError("a bootstrap row takes no action: the segment has ended")
        ai = int(ai)
        if not 0 <= ai < len(d.actions):
            raise IndexError(f"action {ai} out of range 0..{len(d.actions) - 1}")
        self._pending = None
        self.log_idx.append(ai)
        try:
            if d.kind == COMBAT:
                self._combat_apply(combat_to_rm(d.actions[ai]))
                out: Any = CombatTurn(step_index=self.run.steps)
            else:
                out = self.run.step(ai)
        except BaseException as ex:  # Rust panic 属于 BaseException：交由 `ends_segment` 判定
            if not ends_segment(ex):
                raise
            return self._error(ex)
        return self._drive(out)

    @property
    def done(self) -> bool:
        return self._done

    def segment_rows(self) -> dict[str, np.ndarray]:
        """根据 `row_meta` 生成已完成片段中属于环境侧的行批次字段（`segment_rows`）：
        Actor 无需长期保留决策对象。"""
        if not self._done:
            raise RuntimeError("segment_rows() before the segment ended")
        return segment_rows(self.row_meta, self.terminal)

    # ── 主驱动循环 ──────────────────────────────────────────────────────────

    def _drive(self, out: Any) -> E2EDecision | E2ETerminal:
        try:
            while True:
                if isinstance(out, Terminal):
                    return self._terminal(out.outcome, won=bool(out.won))
                if isinstance(out, RunDecision):
                    res = self._ooc(out)
                    if isinstance(res, (E2EDecision, E2ETerminal)):
                        return res
                    out = res  # 仅有单个合并类：继续处理 run 步进器的下一输出
                    continue
                res = self._combat()
                if res is not None:
                    return res
                out = self.run.resume()
        except BaseException as ex:  # Rust panic 属于 BaseException：交由 `ends_segment` 判定
            if not ends_segment(ex):
                raise
            return self._error(ex)

    def _error(self, ex: BaseException) -> E2ETerminal:
        """以错误终局结束当前片段并记录原因计数（G-schema：包括 Tokenizer 在内的断言失败均按单局
        错误处理，而非令 Worker 崩溃）：计数键为 `error/<type>`，例如 `error/SchemaError` 或
        `error/PanicException`。"""
        import traceback

        self.counts["error"] += 1
        self.counts[f"error/{type(ex).__name__}"] += 1
        self.fight = None
        return self._terminal("error", won=False, error=traceback.format_exc(limit=6))

    def _combat(self) -> E2EDecision | E2ETerminal | None:
        """自动推进强制战斗步骤，直至产出下一个已存储决策（返回之），或直到对局离开战斗
        （返回 None 以恢复 run 步进器）。"""
        rm = self.rm
        cfg = self.cfg
        while True:
            if rm.is_over():
                if self.fight is not None:
                    self._end_fight(bool(rm.player_won))
                return None
            run_acts = rm.available_actions()
            if not is_combat(run_acts):
                if self.fight is not None and rm.phase() != "combat":
                    self._end_fight(True)
                return None  # 被 OOC 决策抢占，或战斗已结束
            if self.run.steps >= cfg.max_run_steps:
                return self._cap("steps")
            cs = rm.combat_state()
            legal = cs.legal_actions()
            if not legal:
                raise RuntimeError("the run offers combat actions but the fight has none")
            if self.fight is None:
                self._start_fight(cs)
            f = self.fight
            assert f is not None
            where = (int(rm.act_index), rm.map_coord())
            if where != f.where:
                self._end_fight(True)
                self._start_fight(cs)
                f = self.fight
                assert f is not None
            bv, d_bv = _belief(cs)
            rnd = int(d_bv.get("round") or 0)  # 快照中的 `round`
            if rnd < f.round:
                # 同一 combat 阶段内的新战斗（runslot.py:287-292）。
                self.counts["round_reset"] += 1
                self._end_fight(True)
                self._start_fight(cs)
                f = self.fight
                assert f is not None
            f.round = rnd
            if rnd > cfg.max_fight_turns:
                return self._cap("turns")
            if cfg.tokenizer is not None:
                from ppo.combat_ctx.snapshot import obs_actions

                acts = obs_actions(legal, cs.pending_choice(), bv.pending_choice())
                cfg.tokenizer.observe(PolicySource(bv, acts, rm))
            if len(legal) == 1 and FAST_PATHS and f.ilog.last_round == rnd:
                # 强制步骤且日志已记录本回合：`observe` 只会给不会被任何行保留的快照附加 `ehist`。
                self.counts["forced/combat"] += 1
                self._combat_apply(_combat_to_rm(legal[0]))
                continue
            snap = f.ilog.observe(_snapshot(bv, d_bv, f.room))
            if len(legal) == 1:
                self.counts["forced/combat"] += 1
                self._combat_apply(_combat_to_rm(legal[0]))
                continue
            try:
                cc = merged_classes(cs, legal, view=(bv, d_bv, snap))
            except C.SchemaError:
                self.counts["unknown"] += 1
                raise
            members = cc.members
            if len(members) == 1:
                self.counts["forced/combat_merged"] += 1
                self._combat_apply(_combat_to_rm(legal[members[0][0]]))
                continue
            check_caps(len(legal), len(members), dtype_name(cc.dtype), self.counts)
            if f.rows >= cfg.max_fight_decisions:
                return self._cap("fight_decisions")
            if self.rows >= cfg.max_run_decisions:
                return self._cap("run_decisions")
            if len(legal) > len(members):
                self.counts["merged_rows"] += 1
                self.counts["merged_actions"] += len(legal) - len(members)
            sel = C.NO_SELECTION
            if cc.dtype in C.SELECTION_DTYPES:
                sel = combat_selection(bv.pending_choice(), cc.kinds)
            d = self._emit(
                kind=COMBAT,
                dtype=cc.dtype,
                kinds=cc.kinds,
                actions=legal,
                obs_actions=cc.obs_actions,
                classes=cc.classes,
                members=members,
                keys=cc.keys,
                sel=sel,
                unit=("fight", f.seq),
                cs=cs,
                bv=bv,
                d_bv=d_bv,
                snap=snap,
                room=f.room,
                fight=f.seq,
                turn=rnd,
                fight_row=f.rows,
            )
            f.rows += 1
            return d

    def _combat_apply(self, run_action: dict[str, Any]) -> None:
        rm = self.rm
        rm.take_action(run_action)
        self.run.combat_step()
        if self.fight is not None:
            self.fight.steps += 1
        self._f9_step()
        if rm.is_over():
            if self.fight is not None:
                self._end_fight(bool(rm.player_won))
        elif rm.phase() != "combat" and self.fight is not None:
            self._end_fight(True)

    def _ooc(self, out: RunDecision) -> E2EDecision | E2ETerminal | Any:
        """产出一条已存储的 OOC 行，或（当仅有单个合并类时）执行该类后返回 run 步进器的下一输出。"""
        from ppo.encoder import fine_surface

        rm = self.rm
        try:
            dtype, kinds = classify_ooc(out.actions, rm, out.obs)
            keys = ooc_keys(out.actions, kinds, out.obs)
            cls, members = classes_from_keys(keys)
        except C.SchemaError:
            self.counts["unknown"] += 1
            raise
        name = dtype_name(dtype)
        if len(members) == 1:
            self.counts[f"forced/{name}_merged"] += 1
            return self.run.step(members[0][0])
        check_caps(len(out.actions), len(members), name, self.counts)
        fine = fine_surface(out.actions)
        if fine == "unknown":
            self.counts["fine_unknown"] += 1
        sel = C.NO_SELECTION
        if dtype == C.DT["CARD_GRANT"]:
            sel = C.Selection(
                min=int(rm.pending_card_grant_min),
                max=len(rm.card_grant_options()),
                picked=int(self.run.grant_picked),
                can_skip=C.AK["GRANT_CONFIRM"] in kinds,
            )
        event = rm.current_event_name() if dtype in (C.DT["EVENT"], C.DT["NEOW"]) else None
        kw: dict[str, Any] = dict(
            kind=OOC,
            dtype=dtype,
            kinds=kinds,
            actions=out.actions,
            obs_actions=out.actions,
            classes=cls,
            members=members,
            keys=keys,
            sel=sel,
            event_name=event,
            unit=("act", int(rm.act_index)),
            run_obs=out.obs,
            metrics=out.metrics,
            surface=out.surface,
            fine_surface=fine,
        )
        if self.segment.end == "first_ooc":
            self.counts["rows/bootstrap"] += 1
            return self._emit_bootstrap(kw)
        if self.rows >= self.cfg.max_run_decisions:
            return self._cap("run_decisions")
        self.counts[f"fine/{fine}"] += 1
        if len(out.actions) > len(members):
            self.counts["merged_rows"] += 1
            self.counts["merged_actions"] += len(out.actions) - len(members)
        return self._emit(**kw)

    # ── 数据行与奖励 ────────────────────────────────────────────────────────

    def _accrue_floors(self) -> None:
        f = int(self.rm.total_floor())
        if f > self.max_floor:
            self._pending_r += R_FLOOR * (f - self.max_floor)
            self.max_floor = f

    def _assign_pending(self) -> float:
        self._accrue_floors()
        r = self._pending_r
        self._pending_r = 0.0
        if self.rows > 0:
            self.rewards[-1] += r
            self.total_reward += r
        else:
            self.unassigned_reward += r
        return r

    def _emit(
        self, *, kind: str, dtype: int, unit: tuple[str, int], count: bool = True, **kw: Any
    ) -> E2EDecision:
        r = self._assign_pending()
        start = unit not in self._units
        if start:
            self._units.add(unit)
        d = E2EDecision(
            row=self.rows,
            kind=kind,
            dtype=dtype,
            reward=r,
            unit=unit,
            unit_start=start,
            act=int(self.rm.act_index),
            floor=int(self.rm.total_floor()),
            rm=self.rm,
            seed=self.seed,
            segment=self.segment,
            **kw,
        )
        self.rewards.append(0.0)
        self.rows += 1
        if count:
            self.counts[f"rows/{dtype_name(dtype)}"] += 1
        self._pending = d
        self.row_meta.append(d.meta())
        return d

    def _emit_bootstrap(self, kw: dict[str, Any]) -> E2EDecision:
        """片段的最后一行：仅用于价值估计，不执行动作，计入 `rows/bootstrap`。"""
        d = self._emit(bootstrap=True, count=False, **kw)
        self._done = True
        self.terminal = self._make_terminal("bootstrap", won=False, cap=None, reward=0.0)
        return d

    def _make_terminal(
        self, outcome: str, *, won: bool, cap: str | None, reward: float, error: str | None = None
    ) -> E2ETerminal:
        rm = self.rm
        if outcome == "error":
            try:
                fp = run_fingerprint(rm)
            except BaseException as ex:  # 即使状态已损坏仍正常结束片段
                if not ends_segment(ex):
                    raise
                fp = "unavailable"
        else:  # 此处失败说明存在 bug：`_drive` 会将其转为错误终局
            fp = run_fingerprint(rm)
        return E2ETerminal(
            outcome=outcome,
            won=won,
            cap=cap,
            reward=reward,
            total_reward=self.total_reward,
            rewards=self.rewards,
            unassigned_reward=self.unassigned_reward,
            rows=self.rows,
            steps=int(self.run.steps),
            floor=int(rm.total_floor()),
            act=int(rm.act_index),
            seed=self.seed,
            segment=self.segment,
            bosses=self.bosses,
            reached_boss2=self.reached_boss2,
            fingerprint=fp,
            log_idx=self.log_idx,
            counts=self._final_counts(),
            error=error,
        )

    def _final_counts(self) -> collections.Counter:
        c = collections.Counter(self.counts)
        for k, v in self.run.forced.items():
            c[f"forced/{k}"] += v
        return c

    def _terminal(self, outcome: str, *, won: bool, error: str | None = None) -> E2ETerminal:
        if outcome == "no_actions":
            return self._stall()
        if self.fight is not None:
            self._end_fight(won and bool(self.rm.player_won))
        if outcome == "max_steps":
            return self._cap("steps")
        if won:
            self._pending_r += R_WIN
        r = self._assign_pending()
        self._done = True
        out = "won" if won else ("error" if outcome == "error" else "lost")
        self.counts[f"outcome/{out}"] += 1
        self.terminal = self._make_terminal(out, won=won, cap=None, reward=r, error=error)
        return self.terminal

    def _stall(self) -> E2ETerminal:
        """run 步进器在未结束的对局中找不到任何合法动作：这属于引擎卡死而非玩家死亡
        （plan §3 与 §6：仅死亡和触及上限算失败）。片段以 `error/NoActions` 错误结束，
        由 Learner 丢弃并计数，与战斗侧卡死一致（GH #1097 ENVR-2）。"""
        rm = self.rm
        try:
            raise NoActions(
                f"no legal action at act {rm.act_index}, floor {rm.total_floor()}, "
                f"phase {rm.phase()!r}, step {self.run.steps}"
            )
        except NoActions as ex:
            return self._error(ex)

    def _cap(self, reason: str) -> E2ETerminal:
        if self.fight is not None:
            self.fight = None  # 触及上限：按失败处理，无 Boss 奖励
        r = self._assign_pending()
        self._done = True
        self.counts[f"cap/{reason}"] += 1
        self.counts["outcome/capped"] += 1
        self.terminal = self._make_terminal("capped", won=False, cap=reason, reward=r)
        return self.terminal

    # ── 战斗生命周期 ────────────────────────────────────────────────────────

    def _start_fight(self, cs: Any) -> None:
        from ppo.combat_ctx.intent_log import IntentLog

        factory.check_fight(cs)  # plan §3.1：战斗开始时的构建版本校验
        if self.cfg.tokenizer is not None:
            self.cfg.tokenizer.reset_fight()
        rm = self.rm
        room = fight_room(rm)
        self.fight = _Fight(
            seq=self.fights,
            room=room,
            where=(int(rm.act_index), rm.map_coord()),
            act=int(rm.act_index),
            floor=int(rm.total_floor()),
            ilog=IntentLog(),
        )
        self.fights += 1
        self.counts[f"fights/{room}"] += 1
        if room == "boss" and int(rm.act_index) >= 3:
            self._act3_bosses += 1
            if self._act3_bosses >= 2:
                self.reached_boss2 = True

    def _end_fight(self, won: bool) -> None:
        f = self.fight
        self.fight = None
        if f is None:
            return
        rm = self.rm
        if won:
            self.counts[f"fights_won/{f.room}"] += 1
        if won and f.room == "boss" and not (rm.is_over() and rm.player_won):
            self._pending_r += R_BOSS
            self.bosses += 1

    # ── 练习快照采集（plan §3.3） ───────────────────────────────────────────

    def _on_move(self, before: Any, move: dict[str, Any]) -> None:
        rm = self.rm
        room = (rm.current_room() or {}).get("room_type")
        act = int(rm.act_index)
        if act > 3:
            self.counts["capture/act4"] += 1
            return
        if room == "elite":
            cell = f"ELITE_ACT{act}"
        elif room == "boss":
            if act >= 3:
                m = rm.full_map()
                sb = m.get("second_boss")
                cur = m.get("current_coord")
                if sb and cur and (cur["col"], cur["row"]) == (sb["col"], sb["row"]):
                    self.counts["capture/boss2_skipped"] += 1
                    return  # Boss 2 无独立 cell：由双 Boss 起点负责训练
            cell = "BOSS_ACT3_DOUBLE" if act == 3 else f"BOSS_ACT{act}"
        else:
            return
        cb = self.cfg.on_capture
        if cb is None:
            return
        self.counts[f"capture/{cell}"] += 1
        cb(
            Capture(
                cell=cell,
                snap=before,
                move=dict(move),
                seed=self.seed,
                steps=int(self.run.steps),
                rows=self.rows,
                idx=tuple(self.log_idx),
            )
        )

    # ── F9 不变量检查 ───────────────────────────────────────────────────────

    def _f9_step(self) -> None:
        """每执行一步调用一次：检查器按采样率抽检（`maybe_check`）。检查器所容忍的合法状态
        （`InvariantChecker.tolerated`）计入 `f9/tolerated/<reason>`。"""
        chk = self.f9
        calls = chk.calls
        tol = getattr(chk, "tolerated", None)
        before = dict(tol) if tol else None
        found = chk.maybe_check(self.rm, None, run_key=self._f9_key)
        if chk.calls != calls:
            self.counts["f9/checks"] += 1
            if tol:
                for reason, n in tol.items():
                    d = n - (before or {}).get(reason, 0)
                    if d:
                        self.counts["f9/tolerated"] += d
                        self.counts[f"f9/tolerated/{reason}"] += d
        for v in found:
            self.counts["f9/violations"] += 1
            self.counts[f"f9/{v.code}"] += 1
            if len(self.f9_violations) < 8:
                self.f9_violations.append(f"{v.code}: {v.detail}")


def new_env(
    seed: int, *, rm: Any = None, cfg: EnvConfig | None = None, segment: Segment = RUN
) -> Any:
    """构建 `E2EEnv(seed, rm=rm, cfg=cfg, segment=segment)`；若启用 `cfg.rust`，则构建其
    Rust 孪生实现（`rsenv.RsE2EEnv`）。"""
    if cfg is not None and cfg.rust:
        from .rsenv import RsE2EEnv

        return RsE2EEnv(seed, rm=rm, cfg=cfg, segment=segment, rare=cfg.rust_rare)
    if cfg is not None and cfg.distill_shadow:
        # Python Tokenizer 在编码时读取进程级的 "chars" 标志，因此单个进程无法同时以两种方式
        # 对同一局对局做 Tokenize。
        raise ValueError("EnvConfig.distill_shadow needs the Rust env (EnvConfig.rust)")
    return E2EEnv(seed, rm=rm, cfg=cfg, segment=segment)


# ── 环境侧的行批次字段（contracts.ROW_FIELDS） ────────────────────────────────


def segment_rows(
    rows: list[E2EDecision] | list[RowMeta], term: E2ETerminal
) -> dict[str, np.ndarray]:
    """按 contracts 规定的 dtype 组装单个已完成片段中属于环境侧的行批次字段。

    `rows` 为该片段的全部决策或其 `RowMeta`（`E2EEnv.row_meta`，或直接调用
    `E2EEnv.segment_rows()`），须完整且按顺序排列。

    逐行字段包括：`run_uid`、`t`、`is_combat`、`dtype`、`reward`（该决策之后的全部奖励，
    含自动推进步骤：`term.rewards`）、`done`（片段在此行后结束：每个已完成片段的最后一行）、
    `bootstrap`、`n_classes`、`n_mem` 与 `cell`；按 `n_mem` 拼接的变长字段为 `mem_class`；
    按 `n_classes` 拼接的变长字段为 `cls_kind`。其余字段由 Actor 补全（actor、logp_behav、
    action、iter、v_behav、tokens、Teacher 概率分布）。

    最后一行以两种方式之一结束片段（SCHEMA.md §9.1）：终局（won、lost 或 capped；`done` 为真、
    `bootstrap` 为假；其 `reward` 包含终局奖励）或练习截断（练习片段的首个 OOC 决策；`done` 与
    `bootstrap` 均为真，reward 为 0）。迭代切分（`bootstrap` 为真、`done` 为假）属于 Learner，
    绝不由环境产出。`error` 片段同样以 `done` 结束；Actor 应将其丢弃。
    """
    rows = [r.meta() if isinstance(r, E2EDecision) else r for r in rows]
    if len(rows) != term.rows or [r.t for r in rows] != list(range(term.rows)):
        raise ValueError(f"segment_rows needs all {term.rows} rows of the segment, in order")
    n = len(rows)

    def col(name: str, vals: list[Any]) -> np.ndarray:
        return np.asarray(vals, dtype=np.dtype(C.FIELDS[name].dtype))

    out = {
        "run_uid": col("run_uid", [r.run_uid for r in rows]),
        "t": col("t", [r.t for r in rows]),
        "is_combat": col("is_combat", [r.is_combat for r in rows]),
        "dtype": col("dtype", [r.dtype for r in rows]),
        "reward": col("reward", list(term.rewards)),
        "done": col("done", [i == n - 1 for i in range(n)]),
        "bootstrap": col("bootstrap", [r.bootstrap for r in rows]),
        "n_classes": col("n_classes", [r.n_classes for r in rows]),
        "n_mem": col("n_mem", [r.n_mem for r in rows]),
        "cell": col("cell", [r.cell for r in rows]),
        "mem_class": col("mem_class", [c for r in rows for c in r.classes]),
        "cls_kind": col("cls_kind", [k for r in rows for k in r.cls_kind]),
    }
    return out


def _combat_to_rm(a: dict[str, Any]) -> dict[str, Any]:
    from ppo.combat_bench.oracle import combat_to_rm

    return combat_to_rm(a)
