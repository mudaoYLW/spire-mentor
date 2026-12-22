"""Ironclad e2e 无搜索 PPO 的冻结接口契约（GH #1097，WP3a）。

本模块是各个工作包共享内容的唯一事实来源（single source of truth）：

* Token 的 **Section** 及其顺序、类别特征与连续特征 **列（columns）**（逐比特复用
  #1081 的 15 + 122 个 S_ctx 列，其后紧接 e2e 追加列），以及每个 Section 填充的列集合；
* **action-kind** 与 **decision-type** ID 表，包含为已接受的实机游戏差异（accepted
  real-game gaps）预留的 ID 以及备用 ID（D9）；
* 将合法动作归并为选项等价类（merged option classes）的 **去重（dedupe）** 规则；
* 各类尺寸 **上限（caps）**；
* 策略路径允许读取的接口（`POLICY_CALLS`、`POLICY_FILTERS`、`honest_obs`、
  `honest_event_deltas`）与仅限价值路径读取的接口（`PRIV_CALLS`）；
* 环境为每次存储决策产出的 **env decision** 及其校验器；
* actor 到 learner 的 **row batch**（字段名、dtypes、不规则 ragged 布局、
  bootstrap 行）及其校验器；
* 记录于 cfg、checkpoint、stats、eval 行及 row batch 中的 **stamps**（`schema_sha256`、
  vocabulary sha256、填充状态 fill state、战斗 teacher）。

文字说明文档见 `docs/experiments/2026-11-03-ironclad-e2e-v111/SCHEMA.md`。

导入契约：仅依赖标准库和 numpy。导入本模块绝不会导入 torch 或 `sts2_rs`；
少数需要引擎或 #1081 snapshot 代码的辅助函数会在函数内部延迟导入。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Protocol, runtime_checkable

import numpy as np

from . import build as _build

SCHEMA_NAME: Final = "ironclad-e2e-v111"
# 在 G-schema 之前每次变更手动递增；G-schema 之后 Schema 冻结，仅允许预留 ID 与
# 预留列开始承载数据（这不会改变 `schema_sha256`；参见 `FILL_EVENTS`）。
SCHEMA_REVISION: Final = 2
# 通道对应的游戏构建版本（`ppo.e2e.build`，GH #1535）：纳入 Schema 哈希，确保
# v0.113.0 通道绝不会读取未迁移的 v0.111.0 产物。
GAME_VERSION: Final = _build.GAME_VERSION


class SchemaError(ValueError):
    """当 row batch、决策或定义表违反冻结的 Schema 时抛出。"""


# ═══════════════════════════════════════════════════════════════════════════
# 1. S_ctx 镜像（#1081，ppo/combat_ctx/tokens.py）。刻意硬编码：当该模块变更时
#    Schema 哈希不得随之漂移，且有专门测试将下方每个常量与该模块逐一对齐固定。
# ═══════════════════════════════════════════════════════════════════════════

SCTX_SECTIONS: Final[tuple[str, ...]] = (
    "STATE",
    "HAND",
    "DRAW_UNK",
    "DRAW_TOP",
    "DRAW_BOT",
    "DISCARD",
    "EXHAUST",
    "PLAY",
    "RELIC",
    "POTION",
    "PPOWER",
    "ENEMY",
    "EPOWER",
    "EHIST",
    "ACT_PLAY",
    "ACT_END",
    "ACT_POTION",
    "ACT_CHOOSE",
    "ACT_SKIP",
    "ACT_OTHER",
    "ACT_RL2",
)
SCTX_N_SECTION: Final = 21
SCTX_ACT_SECTIONS: Final = frozenset(range(14, 21))

SCTX_SLOTS: Final[tuple[str, ...]] = (
    "card",
    "upgraded",
    "relic",
    "potion",
    "power",
    "monster",
    "enchantment",
    "affliction",
    "intent",
    "enemy_slot",
    "hand_slot",
    "choice_kind",
    "card_type",
    "choice_pile",
    "rl2key",
)
SCTX_N_CAT: Final = 15
SCTX_CONTENT_SLOTS: Final = ("card", "relic", "potion", "power", "monster", "enchantment", "rl2key")
# student 直接读取的小型类别型 S_ctx 槽位。student 绝不读取内容槽位：
# 内容槽位存放经战斗 teacher 的 RareMap 映射后的行索引；student 改为通过追加的 ID 列读取内容。
SCTX_STUDENT_SLOTS: Final = (
    "upgraded",
    "affliction",
    "intent",
    "enemy_slot",
    "hand_slot",
    "choice_kind",
    "card_type",
    "choice_pile",
)
# W1 引擎 wheel（879e44015）上的 `tokens.vocab().digest()`。每张表的布局为
# `[names..., UNK, PAD]`；PAD（= size - 1）表示该槽位的缺省值。
_SCTX_TABLE_SIZES_V0111: Final[Mapping[str, int]] = {
    "card": 601,
    "upgraded": 4,
    "relic": 299,
    "potion": 66,
    "power": 272,
    "monster": 123,
    "enchantment": 25,
    "affliction": 11,
    "intent": 16,
    "enemy_slot": 7,
    "hand_slot": 14,
    "choice_kind": 33,
    "card_type": 8,
    "choice_pile": 8,
    "rl2key": 1267,
}
# v0.113.0 通道的内容表读取各构建版本的全部注册表（`combat_ctx.tokens._kinds`，
# GH #1535）；student 从不对其进行嵌入，因此仅这些表尺寸及 PAD 值会发生变化。
# 对应设置 STS2_E2E_GAME_VERSION=v0.113.0 时的 `tokens.vocab()`。
_SCTX_TABLE_SIZES_V0113: Final[Mapping[str, int]] = {
    **_SCTX_TABLE_SIZES_V0111,
    "card": 722,
    "relic": 318,
    "potion": 69,
    "power": 321,
    "monster": 124,
    "rl2key": 1512,
}
# v0.114.0 通道：在 v0.113.0 基础上，冻结的 `card_v0114` 词表中加入 Optimism 与 Twin Shot
# （两张卡牌，四个 rl2 键）；其余注册表保持不变。
_SCTX_TABLE_SIZES_V0114: Final[Mapping[str, int]] = {
    **_SCTX_TABLE_SIZES_V0113,
    "card": 724,
    "rl2key": 1516,
}
#: 各通道构建版本对应的 S_ctx 表尺寸（`migrate` 据此重建旧版本的 Schema）。
SCTX_TABLE_SIZES_BY_BUILD: Final[Mapping[str, Mapping[str, int]]] = {
    "v0.111.0": _SCTX_TABLE_SIZES_V0111,
    "v0.113.0": _SCTX_TABLE_SIZES_V0113,
    "v0.114.0": _SCTX_TABLE_SIZES_V0114,
}
SCTX_TABLE_SIZES: Final[Mapping[str, int]] = SCTX_TABLE_SIZES_BY_BUILD[_build.GAME_VERSION]
SCTX_PAD: Final[tuple[int, ...]] = tuple(SCTX_TABLE_SIZES[s] - 1 for s in SCTX_SLOTS)
SCTX_INTENT_KINDS: Final = (
    "Attack",
    "Defend",
    "Buff",
    "Debuff",
    "DebuffStrong",
    "Sleep",
    "Stun",
    "StatusCard",
    "Summon",
    "Heal",
    "DeathBlow",
    "Escape",
    "Unknown",
    "NONE",
)

# 122 个连续型 S_ctx 列的 (name, transform) 元组，按列顺序排列。
# `x/k` 表示原始值除以 k；`flag` 表示 0/1 标志位。缺省值为 0。
_CARD_BLOCK = (
    ("COST", "cost (cost_override, else base_cost) / 3"),
    ("BASE_COST", "base_cost / 3"),
    ("DMG", "base_damage / 20"),
    ("BLK", "base_block / 20"),
    ("CALC", "calculated_value / 20"),
    ("HAS_CALC", "flag: calculated_value present"),
    ("ETHEREAL", "flag"),
    ("UNPLAYABLE", "flag"),
    ("INNATE", "flag"),
    ("SLY", "flag"),
    ("SLY_TURN", "flag"),
    ("RETAIN_TURN", "flag"),
    ("ENCH_AMT", "enchantment_amount / 5"),
    ("AFF_STACKS", "affliction_stacks / 5"),
    ("COUNT", "pile multiplicity / 5; DRAW_TOP/DRAW_BOT: pin rank (1 = first) / 5"),
    ("PLAYABLE", "flag: some legal play uses this hand slot"),
    ("DMG_PREV", "max card_damage_preview over targets / 30"),
    ("BLK_PREV", "card_block_preview / 20"),
)
_STATE_BLOCK = (
    ("HP_FRAC", "hp / max(1, max_hp)"),
    ("HP", "hp / 100"),
    ("MAXHP", "max_hp / 100"),
    ("BLOCK", "block / 30"),
    ("ENERGY", "energy / 5"),
    ("MAXE", "max_energy / 5"),
    ("STARS", "stars / 5"),
    ("ROUND", "round / 20"),
    ("PLAYED", "cards played this turn / 10"),
    ("N_HAND", "hand size / 30"),
    ("N_DRAW", "draw pile size / 30"),
    ("N_DISC", "discard pile size / 30"),
    ("N_EXH", "exhaust pile size / 30"),
    ("POT_SLOTS", "potion slots / 5"),
    ("IS_BOSS", "flag: room == boss"),
    ("IS_ELITE", "flag: room == elite"),
    ("IS_HALL", "flag: room == monster"),
    ("CH_MIN", "pending choice min_select / 5"),
    ("CH_MAX", "pending choice max_select / 5"),
    ("CH_SKIP", "flag: pending choice can_skip"),
    ("INCOMING", "sum of live enemies' attack intent totals / 50"),
    ("UNBLOCKED", "max(0, incoming - block) / 50"),
)
_ENEMY_BLOCK = (
    ("E_HPF", "hp / max(1, max_hp)"),
    ("E_HP", "hp / 200"),
    ("E_MAXHP", "max_hp / 200"),
    ("E_BLOCK", "block / 30"),
    ("E_ALIVE", "flag"),
    ("E_REMOVED", "flag: removed_after_death"),
    ("E_AMT", "head intent amount / 30"),
    ("E_EFF", "head intent effective_amount / 30"),
    ("E_TIMES", "head intent times / 5"),
    ("E_TOT", "head intent attack total (effective * times) / 50"),
)
_EHIST_BLOCK = (
    ("H_LAG", "turns ago / 3"),
    ("H_AMT", "amount / 30"),
    ("H_EFF", "effective_amount / 30"),
    ("H_TIMES", "times / 5"),
    ("H_ALIVE", "flag: the enemy is alive now"),
)
_POWER_RELIC_BLOCK = (
    ("P_AMT", "power amount / 10"),
    ("P_DISP", "power display_amount / 10"),
    ("P_CTR", "power counter / 10"),
    ("R_CTR", "relic display counter / 10"),
    ("R_HAS", "flag: relic shows a counter"),
    ("R_WAX", "flag: wax relic"),
    ("R_MELT", "flag: melted wax relic"),
)
_ACTION_BLOCK = (
    ("T_HPF", "target hp / max(1, max_hp)"),
    ("T_EHP", "target (hp + block) / 100"),
    ("T_DMG", "card_damage_preview against the target / 30"),
    ("N_SEL", "len(selection) / 3"),
)
SCTX_CONT: Final[tuple[tuple[str, str], ...]] = (
    _CARD_BLOCK
    + _STATE_BLOCK
    + _ENEMY_BLOCK
    + _EHIST_BLOCK
    + _POWER_RELIC_BLOCK
    + _ACTION_BLOCK
    + tuple((f"RL2_S{i:02d}", f"rollout_features(cs, 1).state[{i}]") for i in range(32))
    + tuple((f"RL2_X{i:02d}", f"rollout_features(cs, 1).x[action][{i}]") for i in range(24))
)
SCTX_N_CONT: Final = 122
SCTX_C: Final[Mapping[str, int]] = {n: i for i, (n, _) in enumerate(SCTX_CONT)}
SCTX_CARD_COLS: Final = tuple(range(0, 18))
SCTX_PILE_CARD_COLS: Final = tuple(range(0, 15))  # 不含仅限手牌的额外列的卡牌块
SCTX_STATE_COLS: Final = tuple(range(18, 40))
SCTX_ENEMY_COLS: Final = tuple(range(40, 50))
SCTX_EHIST_COLS: Final = tuple(range(50, 55))
SCTX_POWER_COLS: Final = tuple(range(55, 58))
SCTX_RELIC_COLS: Final = tuple(range(58, 62))
SCTX_TARGET_COLS: Final = tuple(range(62, 65))
SCTX_NSEL_COL: Final = 65
SCTX_RL2_STATE_COLS: Final = tuple(range(66, 98))
SCTX_RL2_ACTION_COLS: Final = tuple(range(98, 122))


# ═══════════════════════════════════════════════════════════════════════════
# 2. Section 表。ID 0-21 沿用 #1081（21 为其仅限 critic 的 SEC_PRIV，即真实的
#    抽牌堆顶卡牌）；新增 Section 只能向后追加。预留 ID 在对应填充事件
#    （`FILL_EVENTS`）触发前不承载任何 Token。
# ═══════════════════════════════════════════════════════════════════════════

_SECTION_TABLE: Final[tuple[str, ...]] = (
    *SCTX_SECTIONS,  # 0-20
    "PRIV_DRAW",  # 21: 真实的抽牌堆顶卡牌（仅限价值路径；#1081 的 SEC_PRIV）
    "RUNCTX",  # 22: 全局状态 Token，位于每行的位置 0
    "BOSS",  # 23: 当前幕（act）的 Boss，1-2 个 Token
    "SUM_DRAW",  # 24: 池化汇总（pooled summaries，每行 5 个 Token）
    "SUM_DISCARD",  # 25
    "SUM_EXHAUST",  # 26
    "SUM_DECK",  # 27
    "SUM_RELICS",  # 28
    "DECK",  # 29: OOC 卡组多重集（multiset），每种可见卡牌对应一个 Token
    "OFFER",  # 30: 展示的待选内容，但其本身并非选项
    "MAPNODE",  # 31: 可达地图锥（map cone，仅限地图决策）
    "OPT_CARD",  # 32: 选项 Token（OOC），每个归并等价类对应一个
    "OPT_RELIC",  # 33
    "OPT_POTION",  # 34
    "OPT_MOVE",  # 35
    "OPT_EVENT",  # 36
    "OPT_REST",  # 37
    "OPT_FIXED",  # 38: 无内容选项（跳过、离开、拒绝、确认）
    "RES_SHOP_SHELF",  # 39: 预留 - 商店货架上买不起的商品
    "RES_OPT_REWARD",  # 40: 预留 - #1069 奖励界面条目
    "RES_OPT_SPHERE",  # 41: 预留 - Crystal Sphere 工具与格子
    "RES_OPT_POTION_USE",  # 42: 预留 - OOC 药水使用与丢弃
    "RES_OPT_MERCHANT",  # 43: 预留 - Fake Merchant 货架
    "RES_44",
    "RES_45",
    "RES_46",
    "RES_47",
    "PRIV_ENEMY",  # 48: 每个敌人的真实后续行动（仅限价值路径）
    "PRIV_RUN",  # 49: 本幕剩余房间及后续 Boss（仅限价值路径；不含后续幕地图）
    "RES_PRIV_50",
    "RES_PRIV_51",
    "RES_PRIV_52",
    "RES_PRIV_53",
    "RES_PRIV_54",
    "RES_PRIV_55",
    "RES_56",
    "RES_57",
    "RES_58",
    "RES_59",
    "RES_60",
    "RES_61",
    "RES_62",
    "RES_63",
)
SECTIONS: Final = _SECTION_TABLE
N_SECTION: Final = 64  # Section 嵌入表大小
SEC: Final[Mapping[str, int]] = {s: i for i, s in enumerate(SECTIONS)}
PRIV_SECTIONS: Final = frozenset({21, 48, 49, 50, 51, 52, 53, 54, 55})
# 尚未被任何填充事件占用的预留 Section（"chars" 占用了 RES_44 与 RES_45，见第 4b 节；
# "ooc-potion" 占用了 RES_OPT_POTION_USE，见第 4c 节；"#1069" 占用了 RES_OPT_REWARD，
# 见第 4d 节；"fool" 占用了 RES_46 与 RES_47，见第 4e 节）。
RESERVED_SECTIONS: Final = frozenset(
    i
    for i, s in enumerate(SECTIONS)
    if s.startswith("RES_")
    and s
    not in (
        "RES_44",
        "RES_45",
        "RES_46",
        "RES_47",
        "RES_56",
        "RES_57",
        "RES_58",
        "RES_59",
        "RES_60",
        "RES_OPT_POTION_USE",
        "RES_OPT_REWARD",
    )
)
SUMMARY_SECTIONS: Final = (24, 25, 26, 27, 28)
OOC_OPTION_SECTIONS: Final = frozenset(range(32, 39)) | frozenset({39, 40, 41, 42, 43})
OPTION_SECTIONS: Final = SCTX_ACT_SECTIONS | OOC_OPTION_SECTIONS
# 战斗外（OOC）行可复用的 S_ctx Section（语义相同，但不包含 S_ctx 块）。
OOC_SCTX_REUSE: Final = frozenset({SEC["RELIC"], SEC["POTION"]})


# ═══════════════════════════════════════════════════════════════════════════
# 3. 列定义（Columns）。cat = int16 [T, N_CAT]：前 15 列为 S_ctx 槽位，随后是
#    追加列（缺省值为 0）。cont = float16 [T, N_CONT]：前 122 列为 S_ctx 列，
#    随后是追加列（缺省值为 0）。
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Column:
    name: str
    size: int  # 嵌入表大小（类别列 cat）或 0（连续列 cont）
    transform: str
    status: str  # "live" | "reserved:<fill event>"


VOCAB_ROWS: Final = 4096

X_CAT: Final[tuple[Column, ...]] = (
    Column("X_DTYPE", 64, "decision-type id (RUNCTX only)", "live"),
    Column("X_KIND", 128, "action-kind id of the option (every option token)", "live"),
    Column("X_ID_MAIN", VOCAB_ROWS, "primary content id (see SECTION_IDS)", "live"),
    Column("X_ID_MOD", VOCAB_ROWS, "modifier content id, e.g. a card's enchantment", "live"),
    Column("X_ID_REL", VOCAB_ROWS, "related content id, e.g. a play's target monster", "live"),
    Column(
        "X_ID_AUX",
        VOCAB_ROWS,
        "auxiliary id; RUNCTX: the current fight's encounter on combat rows, NONE out of combat",
        "reserved:WP-ENG-1",
    ),
    Column("X_ROOM", 16, "room-type id (ROOM_TYPES)", "live"),
    Column("X_POS", 64, "1 + position (slot, column, option index), capped at 63", "live"),
    Column("X_INTENT_T2", 16, "ENEMY: telegraph intent 2 kind (INTENT_IDS)", "reserved:WP-ENG-1"),
    Column("X_INTENT_T3", 16, "ENEMY: telegraph intent 3 kind (INTENT_IDS)", "reserved:WP-ENG-1"),
    Column("X_FC1", 16, "ENEMY: forecast step 1 head-intent kind", "reserved:WP-ENG-1"),
    Column("X_FC2", 16, "ENEMY: forecast step 2 head-intent kind", "reserved:WP-ENG-1"),
    Column("X_FC3", 16, "ENEMY: forecast step 3 head-intent kind", "reserved:WP-ENG-1"),
    Column("X_RES0", 16, "spare", "reserved:spare"),
    Column("X_RES1", 16, "spare", "reserved:spare"),
    Column("X_RES2", 16, "spare", "reserved:spare"),
    Column("X_RES3", 16, "spare", "reserved:spare"),
)
N_CAT: Final = SCTX_N_CAT + len(X_CAT)  # 32
XC: Final[Mapping[str, int]] = {c.name: SCTX_N_CAT + i for i, c in enumerate(X_CAT)}


def _cols(names: Sequence[tuple[str, str]], status: str = "live") -> tuple[Column, ...]:
    return tuple(Column(n, 0, t, status) for n, t in names)


_RUNCTX_COLS = (
    *_cols(
        (
            ("R_ACT", "act_index (1-3) / 3"),
            ("R_FLOOR", "total_floor / 50"),
            ("R_ACT_FLOOR", "floor within the act / 17"),
            ("R_ROWS_TO_BOSS", "(boss row - current row) / 17"),
            ("R_BOSSES_LEFT", "bosses left in the run, this act's included / 4"),
            ("R_HP", "hp / 100"),
            ("R_MAXHP", "max_hp / 100"),
            ("R_HP_FRAC", "hp / max(1, max_hp)"),
            ("R_GOLD", "gold / 300"),
            ("R_DECK", "deck size / 40"),
            ("R_DECK_UPG", "upgraded deck cards / 20"),
            ("R_RELICS", "relics held / 20"),
            ("R_POTIONS", "potions held / 5"),
            ("R_POT_SLOTS", "potion slots / 5"),
            ("R_ASC", "ascension / 10"),
            ("R_IN_COMBAT", "flag"),
            ("R_SEL_MIN", "selection min picks / 5 (OOC multi-pick, combat choice)"),
            ("R_SEL_MAX", "selection max picks / 5"),
            ("R_SEL_PICKED", "picks already made in the open selection / 5"),
            ("R_SEL_CAN_SKIP", "flag: the selection can end now"),
            ("R_N_CLASSES", "merged options / 64"),
            ("R_DOUBLE_BOSS", "flag: this act ends in two bosses (A10 act 3)"),
        )
    ),
    Column("R_HIST_MISSING", 0, "flag: intent history unavailable (live gap)", "reserved:D9"),
    Column("R_RES0", 0, "spare", "reserved:spare"),
)
_ROUTE_COLS = _cols(
    (
        ("M_ELITE_MIN", "fewest elites on a path from the node to the boss / 5"),
        ("M_ELITE_MAX", "most elites on such a path / 5"),
        ("M_REST_MIN", "fewest rest sites / 5"),
        ("M_REST_MAX", "most rest sites / 5"),
        ("M_SHOP_MAX", "most shops / 5"),
        ("M_UNKNOWN_MAX", "most unknown (?) nodes / 5"),
        ("M_FIGHTS_TO_REST", "fewest monster + elite nodes before the first rest / 5"),
        ("M_ROWS_LEFT", "rows from the node to the boss row / 17"),
    )
)
_MAPNODE_COLS = _cols(
    (
        ("N_ROW_OFF", "(node row - current row) / 17"),
        ("N_COL", "column / 6"),
        ("N_NEXT", "flag: a legal move target now"),
        ("N_PATHS", "log1p(paths from the current node through this node) / 5"),
    )
)
# O_EV_* 仅存放 `honest_event_deltas()`（第 11 节），绝不使用原始的
# `event_option_infos()` 预览：后者会在克隆体上结算选项，从而把随机滚出的
# 遗物拾取效果带入预览数值中（SCHEMA.md 第 2.7 节）。
_OPTION_COLS = _cols(
    (
        ("O_PRICE", "gold price / 300 (shop items, removal service)"),
        ("O_EV_GOLD", "honest event gold delta / 100 (0 if the option gains a relic)"),
        ("O_EV_HP", "honest event hp delta / 20 (0 if the option gains a relic)"),
        ("O_EV_MAXHP", "honest event max_hp delta / 10 (0 if the option gains a relic)"),
        ("O_EV_RELICS_GAIN", "flag: the option gains at least one relic"),
        ("O_EV_POTIONS_GAIN", "honest potions gained / 3 (0 if the option gains a relic)"),
        ("O_EV_CARDS_GAIN", "honest cards gained / 3 (0 if the option gains a relic)"),
        ("O_EV_CARDS_LOSE", "cards lost / 3"),
        ("O_EV_RELICS_LOSE", "relics lost / 3"),
        ("O_EV_POTIONS_LOSE", "potions lost / 3"),
    )
)
_CARD_X_COLS = _cols(
    (
        ("K_PICKED", "flag: already selected in the open multi-pick selection"),
        ("K_DECK_COPIES", "copies of this card already in the deck / 5"),
    )
)
_SUMMARY_COLS = _cols(
    (
        ("U_N", "pool size / 40"),
        ("U_UPG", "upgraded members / 20"),
        ("U_ENCH", "enchanted members / 10"),
        ("U_DISTINCT", "distinct members / 40"),
    )
)
_BOSS_COLS = _cols((("B_ORDER", "0 first boss, 1 second boss"), ("B_ACT", "act / 3")))
_ENEMY_X_COLS = (
    _cols(
        (
            ("E_N_INTENTS", "intents in the current telegraph / 3"),
            ("E_T2_EFF", "telegraph intent 2 effective_amount / 30"),
            ("E_T2_TIMES", "telegraph intent 2 times / 5"),
            ("E_T3_EFF", "telegraph intent 3 effective_amount / 30"),
            ("E_T3_TIMES", "telegraph intent 3 times / 5"),
        ),
        "reserved:WP-ENG-1",
    )
    + _cols(
        tuple(
            (f"E_F{s}_{k}", f"forecast step {s}: {d}")
            for s in (1, 2, 3)
            for k, d in (
                ("CERT", "certainty (highest-weight branch share, product over steps)"),
                ("AMT", "head-intent amount / 30"),
                ("TIMES", "head-intent times / 5"),
                ("TOT", "attack total (amount * times) / 50"),
            )
        ),
        "reserved:WP-ENG-1",
    )
    + _cols(
        (
            ("E_MAXDMG", "most damage dealable to this enemy this turn (knapsack) / 50"),
            ("E_KILLABLE", "flag: E_MAXDMG >= hp + block"),
        )
    )
)
_STATE_X_COLS = _cols((("S_HP_LOSS_END", "hp lost if the turn ended now / 50"),))
_PRIV_RUN_COLS = _cols(
    tuple(
        (f"P_ROOMS_{r}", f"this act's remaining {r.lower()} rooms / 10")
        for r in ("MONSTER", "ELITE", "EVENT", "SHOP", "REST", "TREASURE")
    )
)
_SPARE_CONT = tuple(Column(f"X_C_RES{i}", 0, "spare", "reserved:spare") for i in range(8))

X_CONT: Final[tuple[Column, ...]] = (
    _RUNCTX_COLS
    + _ROUTE_COLS
    + _MAPNODE_COLS
    + _OPTION_COLS
    + _CARD_X_COLS
    + _SUMMARY_COLS
    + _BOSS_COLS
    + _ENEMY_X_COLS
    + _STATE_X_COLS
    + _PRIV_RUN_COLS
    + _SPARE_CONT
)
N_CONT: Final = SCTX_N_CONT + len(X_CONT)
XF: Final[Mapping[str, int]] = {c.name: SCTX_N_CONT + i for i, c in enumerate(X_CONT)}


def _xf(prefix: str) -> tuple[int, ...]:
    return tuple(i for n, i in XF.items() if n.startswith(prefix))


# 内容先验列（Content-prior columns）：虚拟列，从不存储于行数据中。网络从反编译提取器
# 写入的冻结 float32 [VOCAB_ROWS, 48] 缓冲区中按 `PRIOR[X_ID_MAIN]` 查表（对 SUM_*
# Token 则取加权池均值）；全零缓冲区（初始启动状态）不起作用。
PRIOR_COLUMNS: Final[tuple[str, ...]] = (
    "TYPE_ATTACK",
    "TYPE_SKILL",
    "TYPE_POWER",
    "TYPE_STATUS",
    "TYPE_CURSE",
    "TYPE_QUEST",
    "RAR_BASIC",
    "RAR_COMMON",
    "RAR_UNCOMMON",
    "RAR_RARE",
    "RAR_SPECIAL",
    "RAR_BOSS_ANCIENT",
    "COST",
    "X_COST",
    "COST_UPG_DELTA",
    "DMG",
    "HITS",
    "BLOCK",
    "DMG_UPG_DELTA",
    "BLOCK_UPG_DELTA",
    "MAGIC",
    "MAGIC_UPG_DELTA",
    "KW_EXHAUST",
    "KW_ETHEREAL",
    "KW_INNATE",
    "KW_RETAIN",
    "KW_UNPLAYABLE",
    "KW_SLY",
    "KW_ETERNAL",
    "TGT_SELF",
    "TGT_ENEMY",
    "TGT_ALL_ENEMIES",
    "TGT_RANDOM",
    "POOL_IRONCLAD",
    "POOL_COLORLESS",
    "POOL_OTHER",
    "DRAW",
    "ENERGY",
    "APPLIES_DEBUFF",
    "GAINS_STRENGTH",
    "EXHAUSTS_OTHER",
    "MON_MAXHP",
    "MON_IS_ELITE",
    "MON_IS_BOSS",
    "ACT",
    "POWER_IS_DEBUFF",
    "PRIOR_RES0",
    "MISSING",
)
N_PRIOR: Final = 48

ROOM_TYPES: Final = (
    "none",
    "unassigned",
    "unknown",
    "monster",
    "elite",
    "boss",
    "shop",
    "rest_site",
    "treasure",
    "ancient",
    "event",
)
ROOM_ID: Final[Mapping[str, int]] = {r: i for i, r in enumerate(ROOM_TYPES)}
# 追加意图列：0 表示无意图，否则为 1 + SCTX_INTENT_KINDS 中的索引
# （与 #1081 的意图日志一致，MultiAttack 合并计入 Attack）。
INTENT_IDS: Final[Mapping[str, int]] = {k: i + 1 for i, k in enumerate(SCTX_INTENT_KINDS[:-1])}


# ═══════════════════════════════════════════════════════════════════════════
# 4. 各 Section 的活跃列（live columns）。稠密行在紧凑（compact）布局下无损，
#    当且仅当每个 Token 在其所属 Section 活跃列集合之外的所有列均为缺省值
#    （S_ctx 类别列为 PAD；追加类别列为 0；连续列为 0）。`check_compact_lossless`
#    负责断言此性质；S1b 的紧凑行仅存储活跃列。
# ═══════════════════════════════════════════════════════════════════════════

_S = {s: i for i, s in enumerate(SCTX_SLOTS)}


def _cat(*slots: str) -> tuple[int, ...]:
    return tuple(_S[s] if s in _S else XC[s] for s in slots)


_CARD_CATS = ("card", "upgraded", "card_type", "enchantment", "affliction", "X_ID_MAIN", "X_ID_MOD")
# 战斗外（OOC）Token 绝不填充 S_ctx 内容槽位（保持为 PAD）：只有战斗 teacher 会
# 读取这些槽位，而它从不接触战斗外行。
_OOC_CARD_CATS = ("upgraded", "card_type", "X_ID_MAIN", "X_ID_MOD")
_PILE = (_cat(*_CARD_CATS), (*SCTX_PILE_CARD_COLS, XF["K_PICKED"]))
_ACT_TAIL = SCTX_RL2_ACTION_COLS

_SECTION_LIVE_BASE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["STATE"]: (
        _cat("choice_kind"),
        SCTX_STATE_COLS + SCTX_RL2_STATE_COLS + (XF["S_HP_LOSS_END"],),
    ),
    SEC["HAND"]: (_cat(*_CARD_CATS, "hand_slot"), (*SCTX_CARD_COLS, XF["K_PICKED"])),
    SEC["DRAW_UNK"]: _PILE,
    SEC["DRAW_TOP"]: _PILE,
    SEC["DRAW_BOT"]: _PILE,
    SEC["DISCARD"]: _PILE,
    SEC["EXHAUST"]: _PILE,
    SEC["PLAY"]: _PILE,
    SEC["RELIC"]: (_cat("relic", "X_ID_MAIN"), SCTX_RELIC_COLS),
    SEC["POTION"]: (_cat("potion", "X_ID_MAIN", "X_POS"), ()),
    SEC["PPOWER"]: (_cat("power", "X_ID_MAIN"), SCTX_POWER_COLS),
    SEC["ENEMY"]: (
        _cat(
            "monster",
            "enemy_slot",
            "intent",
            "X_ID_MAIN",
            "X_INTENT_T2",
            "X_INTENT_T3",
            "X_FC1",
            "X_FC2",
            "X_FC3",
        ),
        SCTX_ENEMY_COLS + _xf("E_"),
    ),
    # 敌人身上的能力（powers）与被偷走的卡牌。
    SEC["EPOWER"]: (
        _cat(
            "power",
            "monster",
            "enemy_slot",
            "card",
            "upgraded",
            "card_type",
            "X_ID_MAIN",
            "X_ID_REL",
        ),
        SCTX_POWER_COLS + SCTX_PILE_CARD_COLS,
    ),
    SEC["EHIST"]: (_cat("intent", "monster", "enemy_slot", "X_ID_REL"), SCTX_EHIST_COLS),
    SEC["ACT_PLAY"]: (
        _cat(*_CARD_CATS, "hand_slot", "enemy_slot", "monster", "rl2key", "X_KIND", "X_ID_REL"),
        SCTX_CARD_COLS + SCTX_TARGET_COLS + _ACT_TAIL,
    ),
    SEC["ACT_END"]: (_cat("rl2key", "X_KIND"), _ACT_TAIL),
    SEC["ACT_POTION"]: (
        _cat("potion", "enemy_slot", "rl2key", "X_KIND", "X_ID_MAIN", "X_ID_REL", "X_POS"),
        _ACT_TAIL,
    ),
    SEC["ACT_CHOOSE"]: (
        _cat(
            "card",
            "upgraded",
            "card_type",
            "choice_pile",
            "hand_slot",
            "choice_kind",
            "rl2key",
            "X_KIND",
            "X_ID_MAIN",
            "X_ID_MOD",
        ),
        (SCTX_NSEL_COL, *_ACT_TAIL, XF["K_PICKED"]),
    ),
    SEC["ACT_SKIP"]: (_cat("choice_kind", "rl2key", "X_KIND"), _ACT_TAIL),
    SEC["ACT_OTHER"]: (_cat("rl2key", "X_KIND"), _ACT_TAIL),
    SEC["ACT_RL2"]: (_cat("rl2key"), SCTX_RL2_STATE_COLS + _ACT_TAIL),  # 绝不会出现在 e2e 行中
    SEC["PRIV_DRAW"]: _PILE,
    SEC["RUNCTX"]: (_cat("X_DTYPE", "X_ID_MAIN", "X_ID_AUX", "X_ROOM"), _xf("R_")),
    SEC["BOSS"]: (_cat("X_ID_MAIN"), _xf("B_")),
    **{s: ((), _xf("U_")) for s in SUMMARY_SECTIONS},
    SEC["DECK"]: (_cat(*_OOC_CARD_CATS), SCTX_PILE_CARD_COLS),
    SEC["OFFER"]: (_cat("X_KIND", "X_ID_MAIN", "X_ID_MOD"), (XF["O_PRICE"],)),
    SEC["MAPNODE"]: (_cat("X_ROOM", "X_POS"), _xf("N_")),
    SEC["OPT_CARD"]: (
        _cat(*_OOC_CARD_CATS, "X_KIND", "X_POS"),
        (*SCTX_PILE_CARD_COLS, XF["O_PRICE"], XF["K_DECK_COPIES"], XF["K_PICKED"]),
    ),
    SEC["OPT_RELIC"]: (_cat("X_KIND", "X_ID_MAIN", "X_POS"), (XF["O_PRICE"],)),
    SEC["OPT_POTION"]: (_cat("X_KIND", "X_ID_MAIN", "X_POS"), (XF["O_PRICE"],)),
    SEC["OPT_MOVE"]: (_cat("X_KIND", "X_ROOM", "X_POS"), _xf("M_")),
    SEC["OPT_EVENT"]: (_cat("X_KIND", "X_ID_MAIN", "X_ID_MOD", "X_POS"), _xf("O_EV_")),
    SEC["OPT_REST"]: (_cat("X_KIND", "X_ID_MAIN", "X_POS"), ()),
    SEC["OPT_FIXED"]: (_cat("X_KIND", "X_POS"), (XF["O_PRICE"],)),
    SEC["PRIV_ENEMY"]: (_cat("enemy_slot", "X_ID_MAIN", "X_ID_MOD", "X_ID_REL", "X_ID_AUX"), ()),
    SEC["PRIV_RUN"]: (_cat("X_ID_MAIN", "X_ID_MOD", "X_ID_REL"), _xf("P_ROOMS_")),
}

# 各 Section 中每个 X_ID_* 列存放的含义（"-" 表示恒为 0）。用作文档说明及
# tokenizer 契约；`vocab.REGISTRIES` 命名了对应的 ID 区块。
SECTION_IDS: Final[Mapping[str, tuple[str, str, str, str]]] = {
    "HAND/DRAW_*/DISCARD/EXHAUST/PLAY/DECK/PRIV_DRAW": ("card", "enchantment", "-", "-"),
    "RELIC": ("relic", "-", "-", "-"),
    "POTION": ("potion", "-", "-", "-"),
    "PPOWER": ("power", "-", "-", "-"),
    "ENEMY": ("monster", "-", "-", "-"),
    "EPOWER": ("power, or the stolen card", "-", "owner monster", "-"),
    "EHIST": ("-", "-", "monster", "-"),
    "ACT_PLAY": ("card", "enchantment", "target monster", "-"),
    "ACT_POTION": ("potion", "-", "target monster", "-"),
    "ACT_CHOOSE": ("card", "enchantment", "-", "-"),
    "RUNCTX": ("event (event and Neow decisions)", "-", "-", "this fight's encounter (combat)"),
    "BOSS": ("boss encounter", "-", "-", "-"),
    "OFFER": ("pending potion / pending enchantment / offered card", "enchantment", "-", "-"),
    "OPT_CARD": ("card", "enchantment", "-", "-"),
    "OPT_RELIC": ("relic", "-", "-", "-"),
    "OPT_POTION": ("potion (the one to discard, or to buy)", "-", "-", "-"),
    "OPT_EVENT": ("event", "relic named by the option (Neow)", "-", "-"),
    "OPT_REST": ("rest option", "-", "-", "-"),
    "PRIV_ENEMY": ("next move step 1", "step 2", "step 3", "monster"),
    "PRIV_RUN": ("next act boss", "act-3 second boss", "act-3 first boss", "-"),
}


# ═══════════════════════════════════════════════════════════════════════════
# 4b. "chars" 填充事件（GH #1373）：其余角色的专属机制。
#
#    Schema 最初针对 Ironclad 冻结。携带 "chars" 填充事件的行包含其角色
#    （RUNCTX 上的 `X_CHAR`，非零）、玩家宠物（`ALLY`：Necrobinder 的 Osty）、
#    充能球槽位（`ORB`）以及厄运致死标志（ENEMY 上的 `E_DOOMED`）。其余角色的
#    每一局每一行都会携带此事件；Ironclad 行仅在显式声明该事件的启动配置
#    （`factory.fill_chars()`）下携带，此时拥有充能球（Potion of Capacity、
#    Infused Core）或面对厄运（Potion of Doom）的 Ironclad 才会展示这些特征。
#    未声明该事件时，所有 Ironclad 行、测试 fixture 及 checkpoint 均保持原样。
#
#    这是一个填充事件：它以别名方式占用预留的 Section 与备用列，不新增任何
#    张量维度。上方参与哈希的表仍保留原始预留名称（`RES_44`、`X_RES0`、
#    `X_C_RES0` 等），因此 `schema_sha256` 不会变动，旧 Ironclad checkpoint
#    可直接无损加载；网络会将该事件对应输入的权重初始化为零（恒等规则，第 2.12 节）。
# ═══════════════════════════════════════════════════════════════════════════

FILL_CHARS: Final = "chars"
# 可玩角色列表，与 `rm.character` 的命名保持一致。X_CHAR 存放 1 + 列表索引；
# 缺省值 0 表示该行不携带 "chars" 数据。
# Fool 自 v0.113.0 起存在；保留其 ID 以便编码更高版本的对局。
CHARACTERS: Final = ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool")
CHAR_ID: Final[Mapping[str, int]] = {c: i + 1 for i, c in enumerate(CHARACTERS)}
# 首发默认角色：其行仅在显式声明时携带 "chars" 事件。
BASE_CHARACTER: Final = CHARACTERS[0]

# 别名 -> 所占用的预留名称。别名与其他名称一样通过 SEC、XC 和 XF 解析；
# 参与哈希的表中仅列出原始预留名称。
CHARS_SECTIONS: Final[Mapping[str, str]] = {"ALLY": "RES_44", "ORB": "RES_45"}
CHARS_CAT: Final[Mapping[str, str]] = {"X_CHAR": "X_RES0"}
CHARS_CONT: Final[Mapping[str, str]] = {
    "C_ORB_PASSIVE": "X_C_RES0",
    "C_ORB_EVOKE": "X_C_RES1",
    "E_DOOMED": "X_C_RES2",
    # GH #1197：修正及新增的分角色输入特征。
    "C_STAR_COST": "X_C_RES3",
    "E_DIES_FIRST": "X_C_RES4",
    "S_DISCARDS_TURN": "X_C_RES5",
    "S_ATTACKS_TURN": "X_C_RES6",
    "S_PLAYER_DOOMED": "X_C_RES7",
    "R_ARMED": "R_RES0",
}
# 各别名所承载的含义（文档说明；SCHEMA.md 第 13 节有重复描述）。
CHARS_DOC: Final[Mapping[str, str]] = {
    "ALLY": "the player's pet, one token while the run has one (Necrobinder's Osty)",
    "ORB": "one token per orb slot, front (next evoked) first; an empty slot has X_ID_MAIN EMPTY",
    "X_CHAR": "the run's character (CHAR_ID, 1-6; 0 = no chars data; RUNCTX only)",
    "C_ORB_PASSIVE": "ORB: passive value with Focus / 10",
    "C_ORB_EVOKE": "ORB: evoke value with Focus / 20",
    "E_DOOMED": "ENEMY flag: Doom >= hp, the enemy dies at the end of its turn",
    "C_STAR_COST": "HAND, ACT_PLAY: the card's star cost now / 5 (star-X: the stars / 5; 0: none)",
    "E_DIES_FIRST": "ENEMY flag: certain to die before its move (turn-end damage, then Poison)",
    "S_DISCARDS_TURN": "STATE: cards discarded this turn / 10",
    "S_ATTACKS_TURN": "STATE: Attacks played this turn / 10",
    "S_PLAYER_DOOMED": "STATE flag: the player's Doom >= hp, it dies at the end of its turn",
    "R_ARMED": "RELIC flag: the relic fires on its next trigger (Emotion Chip, Mini Regent, Regalite)",
}
# 充能球栏最多有 10 个槽位（OrbCmd.AddSlots 将容量上限设为 10）。
MAX_ORB_TOKENS: Final = 10
# 宠物上限：Necrobinder 的 Osty（"chars"），以及 v0.113.0 的 Wuppy（"fool"）。
MAX_ALLY_TOKENS: Final = 2

SEC.update({a: SEC[r] for a, r in CHARS_SECTIONS.items()})  # type: ignore[attr-defined]
XC.update({a: XC[r] for a, r in CHARS_CAT.items()})  # type: ignore[attr-defined]
XF.update({a: XF[r] for a, r in CHARS_CONT.items()})  # type: ignore[attr-defined]


# ═══════════════════════════════════════════════════════════════════════════
# 4e. "fool" 填充事件（GH #1535）：v0.113.0 的新增机制。
#
#    v0.113.0 新增了 Fool 的箭矢与旋律（`sts2_core::fool`）以及 Wuppy 宠物
#    （任意角色均可通过 WuppyInTrouble 事件获得）。tokenizer 从实时牌局的
#    `$.player.fool` 和 `$.player.wuppy` 读取这些信息，因此只有携带 "chars"
#    数据（提供了 `player`）且运行在 v0.113.0 牌局上的行才会携带它们。
#    与 "chars" 类似，它以别名方式占用预留 Section 与备用类别列；`schema_sha256`
#    不发生变动，且对应输入的初始权重为零。
#
#    * ARROW（RES_46）：按获得顺序每个箭矢槽位对应一个 Token（最多
#      `MAX_ARROW_TOKENS` 个；待定的 Shoot 槽位计作额外一枚就绪箭矢，追加在末尾）：
#      X_POS 为槽位号，X_FOOL1 为其状态（1 就绪、2 离手、3 损毁），
#      X_FOOL2 = 1 + quietus + 2 * next（quietus 表示命中穿透后损毁；next 表示
#      下次射击将使用该箭矢）。
#    * MELODY（RES_47）：当 Fool 状态存在时输出一个 Token：X_FOOL1-3 为本回合已
#      完成的 Wah、Cho、Ki 出牌次数（上限 15），X_POS = 1 + 本回合完成的旋律牌数。
#    * ENEMY：X_FOOL1 = 刺入该敌人的玩家箭矢数量（上限 15）。
#    * ALLY：为 Wuppy 追加的第二个 Token，复用 Osty 的列，排在 Osty 之后。
# ═══════════════════════════════════════════════════════════════════════════

FILL_FOOL: Final = "fool"
FOOL_SECTIONS: Final[Mapping[str, str]] = {"ARROW": "RES_46", "MELODY": "RES_47"}
FOOL_CAT: Final[Mapping[str, str]] = {"X_FOOL1": "X_RES1", "X_FOOL2": "X_RES2", "X_FOOL3": "X_RES3"}
FOOL_DOC: Final[Mapping[str, str]] = {
    "ARROW": "one token per arrow slot, gain order; a pending Shoot slot last",
    "MELODY": "one token while the Fool state exists: this turn's notes",
    "X_FOOL1": "ARROW: status (1 ready, 2 away, 3 destroyed); MELODY: Wah plays this turn; "
    "ENEMY: the player's arrows impaled in it",
    "X_FOOL2": "ARROW: 1 + quietus + 2 * next; MELODY: Cho plays this turn",
    "X_FOOL3": "MELODY: Ki plays this turn",
}
# 玩家开局拥有 1 个槽位，每获得一张无槽位的 Shoot 牌再增加 1 个；
# 上限 8 已覆盖所有观测到的牌局（超出部分由 tokenizer 截断丢弃）。
MAX_ARROW_TOKENS: Final = 8
# X_FOOL 列中计数值的上限（对应嵌入表共 16 行）。
FOOL_COUNT_CAP: Final = 15

SEC.update({a: SEC[r] for a, r in FOOL_SECTIONS.items()})  # type: ignore[attr-defined]
XC.update({a: XC[r] for a, r in FOOL_CAT.items()})  # type: ignore[attr-defined]

# 位于战斗行中 BOSS Token 与 S_ctx 块之间的扩展 Section，按此顺序排列。
# 它们绝不会出现在战斗外行中。
COMBAT_EXT_SECTIONS: Final = (SEC["ALLY"], SEC["ORB"], SEC["ARROW"], SEC["MELODY"])
CHARS_SECTION_IDS: Final = frozenset(SEC[a] for a in CHARS_SECTIONS)
FOOL_SECTION_IDS: Final = frozenset(SEC[a] for a in FOOL_SECTIONS)

# "chars" 填充事件新增的活跃列：包含新增的 Section 以及旧 Section 上新增的列。
_CHARS_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["ALLY"]: (
        _cat("X_ID_MAIN"),
        tuple(SCTX_C[n] for n in ("E_HPF", "E_HP", "E_MAXHP", "E_ALIVE")),
    ),
    SEC["ORB"]: (_cat("X_ID_MAIN", "X_POS"), (XF["C_ORB_PASSIVE"], XF["C_ORB_EVOKE"])),
    SEC["RUNCTX"]: (_cat("X_CHAR"), ()),
    SEC["ENEMY"]: ((), (XF["E_DOOMED"], XF["E_DIES_FIRST"])),
    # GH #1197（SCHEMA.md 第 13.5 节）。
    SEC["HAND"]: ((), (XF["C_STAR_COST"],)),
    SEC["ACT_PLAY"]: ((), (XF["C_STAR_COST"],)),
    SEC["STATE"]: (
        (),
        tuple(XF[a] for a in ("S_DISCARDS_TURN", "S_ATTACKS_TURN", "S_PLAYER_DOOMED")),
    ),
    SEC["RELIC"]: ((), (XF["R_ARMED"],)),
    # 选择选项上的 Sly 标志。（牌堆卡牌来自 `pile_flags` 的 SLY / SLY_TURN / RETAIN_TURN
    # 属于 S_ctx 卡牌列，牌堆 Section 原本就已将其设为活跃。）
    SEC["ACT_CHOOSE"]: ((), (SCTX_C["SLY"],)),
}


def _with_fill(
    base: Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]],
    add: Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]],
) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    out = dict(base)
    for s, (c, f) in add.items():
        bc, bf = out.get(s, ((), ()))
        out[s] = (bc + tuple(x for x in c if x not in bc), bf + tuple(x for x in f if x not in bf))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 4c. "ooc-potion" 填充事件（GH #1606）：药水弹窗菜单。
#
#    游戏允许玩家在战斗外的任意界面直接从腰带饮用部分药水（AnyTime 类药水：
#    Blood Potion、Fruit Juice、Entropic Brew、Ambergris；以及仅限商店中
#    可换取 100 金币的 Foul Potion），也可以随时丢弃任意药水。在开启
#    `ooc_potion_actions` 的对局中，引擎会在界面自有动作之后附带提供这些动作
#    （`use_potion_ooc {potion_slot}`、`discard_potion {potion_slot}`）；
#    声明该事件的启动配置会以此模式构建对局（`factory.fill_ooc_potion`）。
#
#    这些选项直接挂载在当前界面的决策内部（决策类型仍保持 MAP、SHOP、
#    EVENT 等）：动作类型为 USE_POTION_OOC 与 DISCARD_POTION，各自在
#    RES_OPT_POTION_USE 中占一个 Token（含 X_KIND、位于 X_ID_MAIN 的药水 ID、
#    X_POS）。预留的 POTION_MENU 决策类型继续保持未启用：若拆分独立菜单，
#    则每个界面都需增加“打开腰带”选项，菜单内还需“关闭”选项，而参与哈希的表
#    并未为这两者定义动作类型。由于动作类型状态、决策类型的合法动作集以及
#    KIND_SECTION 均参与哈希，本事件通过下方表项追加其动作类型，`schema_sha256`
#    不发生变动。
# ═══════════════════════════════════════════════════════════════════════════

FILL_OOC_POTION: Final = "ooc-potion"
OOC_POTION_SECTION: Final = SEC["RES_OPT_POTION_USE"]
# USE_POTION_OOC 与 DISCARD_POTION（第 5 节为其命名，并在该处断言一致）。
OOC_POTION_KINDS: Final = frozenset({54, 55})
_OOC_POTION_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    OOC_POTION_SECTION: (_cat("X_KIND", "X_ID_MAIN", "X_POS"), ()),
}

# ═══════════════════════════════════════════════════════════════════════════
# 4d. "#1069" 填充事件（GH #1620）：游戏原生的奖励界面。
#
#    战斗房间获胜后以及宝箱房间中，游戏会在一个界面（NRewardsScreen）上列出
#    全部奖励：玩家可按任意顺序领取或跳过每一项，并点击继续（proceed）放弃
#    剩余奖励；宝箱遗物也有独立的跳过选项（NTreasureRoom SkipRelicLocally）。
#    在开启 `reward_screen` 的对局中，引擎直接提供这些动作（`take_reward {idx}`、
#    `skip_reward {idx}`、`proceed_rewards`；`available_actions()` 会在 `reward`、
#    `id`、`amount` 字段中标明各奖励）；声明该事件的启动配置会以此模式构建对局
#    （`factory.fill_reward_screen`）。该事件对应 Schema 自身预留的 "#1069"
#    （SCHEMA.md 第 2.2 节：RES_OPT_REWARD 即为 "#1069's reward screen"），
#    因此其预留的动作类型与决策类型按状态生效。
#
#    战斗房间的奖励界面对应决策类型 REWARD_SCREEN，为每种（领取 | 跳过，奖励类型）
#    分配一个动作类型，外加 PROCEED_REWARDS；没有预留名称的动作类型占用 OOC 与
#    gap 备用槽位，并在 `REWARD_KIND_NAMES` 中命名（不参与哈希）。宝箱界面对应
#    TREASURE_CHOICE：COLLECT_TREASURE 领取遗物，SKIP_TREASURE 放弃遗物（其
#    proceed 动作效果相同），遗物本身由一个 OFFER Token 承载。奖励的选项 Token
#    位于 RES_OPT_REWARD（X_KIND，药水/遗物/卡牌位于 X_ID_MAIN，X_POS，金币数
#    位于 O_PRICE）；卡牌奖励的具体备选卡牌在点击领取前保持隐藏。`schema_sha256`
#    不发生变动。
# ═══════════════════════════════════════════════════════════════════════════

FILL_REWARD_SCREEN: Final = "#1069"
REWARD_SCREEN_SECTION: Final = SEC["RES_OPT_REWARD"]
_REWARD_SCREEN_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    REWARD_SCREEN_SECTION: (_cat("X_KIND", "X_ID_MAIN", "X_POS"), (XF["O_PRICE"],)),
}
# 本事件启用的备用动作类型名称（第 5 节断言这些 ID 确为备用状态）。
REWARD_KIND_NAMES: Final[Mapping[int, str]] = {
    42: "SKIP_REWARD_GOLD",
    43: "TAKE_REWARD_RELIC",
    44: "SKIP_REWARD_RELIC",
    45: "TAKE_REWARD_CARD",
    46: "SKIP_REWARD_CARD",
    47: "PROCEED_REWARDS",
    58: "TAKE_REWARD_SPECIAL_CARD",
    59: "SKIP_REWARD_SPECIAL_CARD",
    60: "TAKE_REWARD_CARD_REMOVAL",
    61: "SKIP_REWARD_CARD_REMOVAL",
}

# ═══════════════════════════════════════════════════════════════════════════
# 4e. "deck-select" 填充事件（GH #1790）：游戏原生的卡组多选界面。
#
#    多选 N 张的卡组选择界面（Morphic Grove 与 Trial 变化 2 张、Yummy Cookie
#    升级 4 张、Cook 及遗物触发的移除 2 张及以上）是对界面打开时卡组快照的
#    一次多选：每次选取从备选列表中移除该卡，最后一次选取时一次性应用所有效果
#    （先执行 `CardSelectCmd.FromDeckFor*`，再逐卡结算效果）。在开启
#    `deck_select_screens` 的对局中，引擎按此流程运行；声明该事件的启动配置会
#    以此模式构建对局（`factory.fill_deck_select`）。决策类型与动作类型均沿用
#    已冻结的定义；已选中的卡牌作为独立的 DECK Token 标记 K_PICKED（该列在
#    HAND 与各牌堆中早已活跃），而剩余选项为原始备选集减去已选卡牌。Smith 与
#    Cook 的取消按钮永不提供（`env.mask_rejectable`）。`schema_sha256` 不发生变动。
# ═══════════════════════════════════════════════════════════════════════════

FILL_DECK_SELECT: Final = "deck-select"
_DECK_SELECT_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["DECK"]: ((), (XF["K_PICKED"],)),
}
# 当该环境变量为 "1" 时，表示当前进程声明启用卡组多选界面；learner 会根据
# `--filled` 自动设置它（`factory.set_fill_deck_select`）。
DECK_SELECT_ENV: Final = "STS2_E2E_DECK_SELECT"


def deck_select_declared() -> bool:
    """当前进程是否声明了 "deck-select" 填充事件。"""
    return os.environ.get(DECK_SELECT_ENV, "") == "1"


# 4f. "run-history" 填充事件：诚实的局内历史（本幕已遇普通怪/精英、本局已遇事件及
# 问号房动态概率），别名占用 RES_56..58 与 X_C_RES0..5，不改变 schema_sha256。
FILL_RUN_HISTORY: Final = "run-history"
RUN_HISTORY_SECTIONS: Final[Mapping[str, str]] = {
    "HIST_CTX": "RES_56",
    "HIST_ENCOUNTERS": "RES_57",
    "HIST_EVENTS": "RES_58",
}
RUN_HISTORY_CONT: Final[Mapping[str, str]] = {
    "H_MONSTERS": "X_C_RES0",
    "H_ELITES": "X_C_RES1",
    "H_EVENTS": "X_C_RES2",
    "H_UNK_MONSTER": "X_C_RES3",
    "H_UNK_SHOP": "X_C_RES4",
    "H_UNK_TREASURE": "X_C_RES5",
}
SEC.update({a: SEC[r] for a, r in RUN_HISTORY_SECTIONS.items()})  # type: ignore[attr-defined]
XF.update({a: XF[r] for a, r in RUN_HISTORY_CONT.items()})  # type: ignore[attr-defined]
RUN_HISTORY_SECTION_IDS: Final = tuple(
    SEC[a] for a in ("HIST_CTX", "HIST_ENCOUNTERS", "HIST_EVENTS")
)
_RUN_HISTORY_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["HIST_CTX"]: (
        (XC["X_ID_MAIN"], XC["X_ID_AUX"]),
        tuple(XF[a] for a in RUN_HISTORY_CONT),
    ),
    SEC["HIST_ENCOUNTERS"]: ((), ()),
    SEC["HIST_EVENTS"]: ((), ()),
}

# 4g. "route-relic" 填充事件：全界面（非 MAP 与战斗）前方路线摘要 + 下一跳子节点预览，
#     以及局外（OOC）RELIC Token 的 4 维计数器（SCTX_RELIC_COLS：R_CTR/R_HAS/R_WAX/R_MELT）。
#     别名占用 RES_59..60，复用已冻结的 X_ROOM/X_POS/_ROUTE_COLS/SCTX_RELIC_COLS，
#     不改变 schema_sha256。
FILL_ROUTE_RELIC: Final = "route-relic"
ROUTE_RELIC_SECTIONS: Final[Mapping[str, str]] = {
    "ROUTE_CTX": "RES_59",
    "ROUTE_NEXT": "RES_60",
}
MAX_ROUTE_NEXT: Final = 7
SEC.update({a: SEC[r] for a, r in ROUTE_RELIC_SECTIONS.items()})  # type: ignore[attr-defined]
ROUTE_RELIC_SECTION_IDS: Final = tuple(SEC[a] for a in ("ROUTE_CTX", "ROUTE_NEXT"))
_ROUTE_RELIC_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["ROUTE_CTX"]: (_cat("X_ROOM", "X_POS"), _xf("M_")),
    SEC["ROUTE_NEXT"]: (_cat("X_ROOM", "X_POS"), _xf("M_")),
}


# 每个 Section 的完整活跃列集合：冻结基础表加上各填充事件追加的槽位。
# `schema_sha256` 仅对 `_SECTION_LIVE_BASE` 计算哈希。
_FOOL_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = {
    SEC["ARROW"]: ((XC["X_POS"], XC["X_FOOL1"], XC["X_FOOL2"]), ()),
    SEC["MELODY"]: ((XC["X_POS"], XC["X_FOOL1"], XC["X_FOOL2"], XC["X_FOOL3"]), ()),
    SEC["ENEMY"]: ((XC["X_FOOL1"],), ()),
}
SECTION_LIVE: Final[Mapping[int, tuple[tuple[int, ...], tuple[int, ...]]]] = _with_fill(
    _with_fill(
        _with_fill(
            _with_fill(
                _with_fill(_with_fill(_SECTION_LIVE_BASE, _CHARS_LIVE), _OOC_POTION_LIVE),
                _REWARD_SCREEN_LIVE,
            ),
            _with_fill(_FOOL_LIVE, _DECK_SELECT_LIVE),
        ),
        _RUN_HISTORY_LIVE,
    ),
    _ROUTE_RELIC_LIVE,
)
# 各填充事件在列状态之外额外占用的预留输入槽位（对于声明了该事件的启动配置，
# `net.layout(filled)` 会将这些槽位初始化为活跃状态）。
FILL_SLOTS: Final[Mapping[str, Mapping[str, tuple[int, ...]]]] = {
    FILL_CHARS: {
        "sections": tuple(sorted(CHARS_SECTION_IDS)),
        "cat": tuple(XC[a] for a in CHARS_CAT),
        "cont": tuple(XF[a] for a in CHARS_CONT),
    },
    FILL_OOC_POTION: {"sections": (OOC_POTION_SECTION,)},
    # 奖励界面的备用动作类型、宝箱的跳过动作，以及宝箱决策类型
    # （原为 "treasure" 预留，现由本事件启用）。
    FILL_REWARD_SCREEN: {
        "sections": (REWARD_SCREEN_SECTION,),
        "kinds": (*sorted(REWARD_KIND_NAMES), 51),
        "dtypes": (41,),
    },
    FILL_FOOL: {
        "sections": tuple(sorted(FOOL_SECTION_IDS)),
        "cat": tuple(XC[a] for a in FOOL_CAT),
        "cont": (),
    },
    FILL_RUN_HISTORY: {
        "sections": RUN_HISTORY_SECTION_IDS,
        "cat": (),
        "cont": tuple(XF[a] for a in RUN_HISTORY_CONT),
    },
    FILL_ROUTE_RELIC: {
        "sections": ROUTE_RELIC_SECTION_IDS,
        "cat": (),
        "cont": (),
    },
}
# 填充事件向策略门面（policy facade）额外开放的 `rm.*` 读取接口（`POLICY_CALLS` 已参与哈希）。
FILL_POLICY_CALLS: Final[Mapping[str, frozenset[str]]] = {
    FILL_CHARS: frozenset({"rm.character"}),
    FILL_RUN_HISTORY: frozenset({"rm.run_history"}),
    FILL_ROUTE_RELIC: frozenset({"rm.relic_states"}),
}


def char_id(character: Any) -> int:
    """返回对局角色（`rm.character`）对应的 X_CHAR 编码；未知角色抛出 `SchemaError`。"""
    try:
        return CHAR_ID[str(character)]
    except KeyError:
        raise SchemaError(f"character {character!r} not in {CHARACTERS}") from None


# ═══════════════════════════════════════════════════════════════════════════
# 5. 动作类型表（传输格式为 uint8，行数据中为 X_KIND）。永不重新编号。
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Kind:
    id: int
    name: str
    status: str  # "live" | "reserved:<gap>" | "spare"
    doc: str


_ACTION_KIND_TABLE: Final[tuple[Kind, ...]] = (
    Kind(0, "NONE", "live", "not an option token"),
    # 战斗内动作（cs.legal_actions()）
    Kind(1, "PLAY", "live", "play {card_index}, no target"),
    Kind(2, "PLAY_TARGET", "live", "play {card_index, target_index}"),
    Kind(3, "END_TURN", "live", "end_turn"),
    Kind(4, "POTION", "live", "drink_potion / potion {slot}, no target"),
    Kind(5, "POTION_TARGET", "live", "drink_potion / potion {slot, target_index}"),
    Kind(6, "CHOOSE", "live", "choose {index, selection: [i]}"),
    Kind(7, "CHOOSE_DONE", "live", "choose {selection: []}: finish or skip the choice"),
    Kind(8, "COMBAT_OTHER", "reserved:non-Ironclad", "channel / evoke / any other combat kind"),
    *(Kind(i, f"COMBAT_SPARE_{i}", "spare", "") for i in range(9, 16)),
    # 战斗外动作（经由 PpoRunEnv 封装的 rm.available_actions()）
    Kind(16, "MOVE", "live", "move {col}"),
    Kind(17, "PICK_CARD_REWARD", "live", "pick_card_reward {idx}"),
    Kind(18, "SKIP_CARD_REWARD", "live", "pick_card_reward {idx: None}"),
    Kind(19, "SACRIFICE_CARD_REWARD", "live", "sacrifice_card_reward (Pael's Wing)"),
    Kind(20, "PICK_CARD_BUNDLE", "live", "pick_card_reward {idx} with card_reward_bundles()"),
    Kind(21, "PICK_RELIC_REWARD", "live", "pick_relic_reward: the head of the relic queue"),
    Kind(22, "SKIP_RELIC_REWARD", "live", "skip_relic"),
    Kind(23, "PICK_BOSS_RELIC", "live", "pick_boss_relic {idx}"),
    Kind(24, "SHOP_BUY_CARD", "live", "shop_buy_card {idx}"),
    Kind(25, "SHOP_BUY_RELIC", "live", "shop_buy_relic {idx}"),
    Kind(26, "SHOP_BUY_POTION", "live", "shop_buy_potion {idx}"),
    Kind(27, "SHOP_REMOVE_CARD", "live", "shop_remove_card {deck_idx}: the removal service"),
    Kind(28, "LEAVE", "live", "leave_shop (also leaves a rest site after Miniature Tent)"),
    Kind(29, "REST_OPTION", "live", "rest_option {idx}; the option id rides in X_ID_MAIN"),
    Kind(30, "OOC_SPARE_30", "spare", ""),
    Kind(31, "SMITH_CARD", "live", "smith_card {idx}"),
    Kind(32, "EVENT_CHOICE", "live", "event_choice {idx} (Neow included)"),
    Kind(33, "COLLECT_TREASURE", "live", "collect_treasure"),
    Kind(34, "POTION_SWAP_DISCARD", "live", "potion_swap {discard_slot: i}"),
    Kind(35, "POTION_SWAP_DECLINE", "live", "potion_swap {discard_slot: None}"),
    Kind(36, "REMOVE_DECK_CARD", "live", "remove_deck_card {idx}"),
    Kind(37, "UPGRADE_DECK_CARD", "live", "upgrade_deck_card {idx}"),
    Kind(38, "TRANSFORM_DECK_CARD", "live", "transform_deck_card {idx}"),
    Kind(39, "ENCHANT_DECK_CARD", "live", "enchant_deck_card {idx}"),
    Kind(40, "GRANT_DECK_CARD", "live", "grant_deck_card {idx < len(card_grant_options())}"),
    Kind(41, "GRANT_CONFIRM", "live", "grant_deck_card {idx == len(options)}: end Sea Glass"),
    *(Kind(i, f"OOC_SPARE_{i}", "spare", "") for i in range(42, 48)),
    # 已接受的实机游戏差异（§3.2）：预留项，仅用于实机在线场景，留待本周之后启用（D9）
    Kind(48, "TAKE_REWARD_POTION", "reserved:#1069", "reward screen: take a potion"),
    Kind(49, "SKIP_REWARD_POTION", "reserved:#1069", "reward screen: leave a potion"),
    Kind(50, "TAKE_REWARD_GOLD", "reserved:#1069", "reward screen: take gold"),
    Kind(51, "SKIP_TREASURE", "reserved:treasure", "treasure room: leave the chest"),
    Kind(52, "SPHERE_TOOL", "reserved:crystal-sphere", "Crystal Sphere: pick a tool"),
    Kind(53, "SPHERE_CELL", "reserved:crystal-sphere", "Crystal Sphere: reveal a cell"),
    Kind(54, "USE_POTION_OOC", "reserved:ooc-potion", "drink a potion out of combat"),
    Kind(55, "DISCARD_POTION", "reserved:ooc-potion", "discard a potion out of combat"),
    Kind(56, "MERCHANT_BUY", "reserved:fake-merchant", "Fake Merchant: buy one item"),
    Kind(57, "MERCHANT_LEAVE", "reserved:fake-merchant", "Fake Merchant: leave"),
    *(Kind(i, f"GAP_SPARE_{i}", "spare", "reserved for further gaps") for i in range(58, 64)),
    *(Kind(i, f"SPARE_{i}", "spare", "D9 spare") for i in range(64, 96)),
)
ACTION_KINDS: Final = _ACTION_KIND_TABLE
N_ACTION_KIND: Final = 128  # X_KIND 嵌入表大小；ID 96-127 永不分配
assert all(ACTION_KINDS[k].status == "spare" for k in REWARD_KIND_NAMES)
# 按名称索引的全部动作类型：包含冻结表中的名称，以及奖励界面占用备用 ID 的名称
# （第 4d 节；不参与哈希）。
AK: Final[Mapping[str, int]] = {k.name: k.id for k in ACTION_KINDS} | {
    n: k for k, n in REWARD_KIND_NAMES.items()
}
assert {AK["USE_POTION_OOC"], AK["DISCARD_POTION"]} == OOC_POTION_KINDS


def kind_name(k: int) -> str:
    """返回动作类型名称：`ACTION_KINDS[k].name`，或奖励界面占用备用 ID 时的
    对应名称（第 4d 节）。"""
    return REWARD_KIND_NAMES.get(int(k)) or ACTION_KINDS[int(k)].name


# 奖励界面的动作类型（第 4d 节）：包含战斗房间奖励界面的所有领取、跳过与继续动作，
# 以及宝箱界面的跳过动作。
REWARD_SCREEN_KINDS: Final = frozenset(
    {AK["TAKE_REWARD_POTION"], AK["SKIP_REWARD_POTION"], AK["TAKE_REWARD_GOLD"]}
    | set(REWARD_KIND_NAMES)
)
REWARD_FILL_KINDS: Final = REWARD_SCREEN_KINDS | {AK["SKIP_TREASURE"]}
LIVE_ACTION_KINDS: Final = frozenset(k.id for k in ACTION_KINDS if k.status == "live" and k.id)
COMBAT_ACTION_KINDS: Final = frozenset(range(1, 16))


# ═══════════════════════════════════════════════════════════════════════════
# 6. 决策类型表（行数据中为 uint8 `dtype`，RUNCTX 上为 X_DTYPE）。决策类型用于
#    选择策略头（policy head）；它完全根据动作集合分类得出，从不依赖 `phase()`。
# ═══════════════════════════════════════════════════════════════════════════

HEAD_COMBAT: Final = 0
HEAD_OOC: Final = 1


@dataclass(frozen=True)
class DType:
    id: int
    name: str
    status: str
    head: int
    kinds: frozenset[int]  # 该决策类型允许提供的动作类型集合


def _k(*names: str) -> frozenset[int]:
    return frozenset(AK[n] for n in names)


_DTYPE_TABLE: Final[tuple[DType, ...]] = (
    DType(0, "NONE", "live", -1, frozenset()),
    DType(
        1,
        "COMBAT_TURN",
        "live",
        HEAD_COMBAT,
        _k("PLAY", "PLAY_TARGET", "END_TURN", "POTION", "POTION_TARGET"),
    ),
    DType(
        2,
        "COMBAT_CHOICE",
        "live",
        HEAD_COMBAT,
        _k("CHOOSE", "CHOOSE_DONE"),
    ),
    *(DType(i, f"COMBAT_SPARE_{i}", "spare", HEAD_COMBAT, frozenset()) for i in range(3, 8)),
    DType(8, "NEOW", "live", HEAD_OOC, _k("EVENT_CHOICE")),
    DType(9, "MAP", "live", HEAD_OOC, _k("MOVE")),
    DType(
        10,
        "CARD_REWARD",
        "live",
        HEAD_OOC,
        _k("PICK_CARD_REWARD", "SKIP_CARD_REWARD", "SACRIFICE_CARD_REWARD"),
    ),
    DType(11, "CARD_BUNDLE", "live", HEAD_OOC, _k("PICK_CARD_BUNDLE")),
    DType(12, "RELIC_REWARD", "live", HEAD_OOC, _k("PICK_RELIC_REWARD", "SKIP_RELIC_REWARD")),
    DType(13, "BOSS_RELIC", "live", HEAD_OOC, _k("PICK_BOSS_RELIC")),
    DType(
        14,
        "SHOP",
        "live",
        HEAD_OOC,
        _k("SHOP_BUY_CARD", "SHOP_BUY_RELIC", "SHOP_BUY_POTION", "SHOP_REMOVE_CARD", "LEAVE"),
    ),
    DType(15, "REST", "live", HEAD_OOC, _k("REST_OPTION", "LEAVE")),
    DType(16, "SMITH", "live", HEAD_OOC, _k("SMITH_CARD")),
    DType(17, "EVENT", "live", HEAD_OOC, _k("EVENT_CHOICE")),
    DType(18, "POTION_SWAP", "live", HEAD_OOC, _k("POTION_SWAP_DISCARD", "POTION_SWAP_DECLINE")),
    DType(19, "CARD_REMOVE", "live", HEAD_OOC, _k("REMOVE_DECK_CARD")),
    DType(20, "CARD_UPGRADE", "live", HEAD_OOC, _k("UPGRADE_DECK_CARD")),
    DType(21, "CARD_TRANSFORM", "live", HEAD_OOC, _k("TRANSFORM_DECK_CARD")),
    DType(22, "CARD_ENCHANT", "live", HEAD_OOC, _k("ENCHANT_DECK_CARD")),
    DType(23, "CARD_GRANT", "live", HEAD_OOC, _k("GRANT_DECK_CARD", "GRANT_CONFIRM")),
    DType(24, "TREASURE", "live", HEAD_OOC, _k("COLLECT_TREASURE")),
    *(DType(i, f"OOC_SPARE_{i}", "spare", HEAD_OOC, frozenset()) for i in range(25, 40)),
    DType(
        40,
        "REWARD_SCREEN",
        "reserved:#1069",
        HEAD_OOC,
        _k("TAKE_REWARD_POTION", "SKIP_REWARD_POTION", "TAKE_REWARD_GOLD"),
    ),
    DType(
        41,
        "TREASURE_CHOICE",
        "reserved:treasure",
        HEAD_OOC,
        _k("COLLECT_TREASURE", "SKIP_TREASURE"),
    ),
    DType(
        42, "CRYSTAL_SPHERE", "reserved:crystal-sphere", HEAD_OOC, _k("SPHERE_TOOL", "SPHERE_CELL")
    ),
    DType(
        43, "POTION_MENU", "reserved:ooc-potion", HEAD_OOC, _k("USE_POTION_OOC", "DISCARD_POTION")
    ),
    DType(
        44,
        "FAKE_MERCHANT",
        "reserved:fake-merchant",
        HEAD_OOC,
        _k("MERCHANT_BUY", "MERCHANT_LEAVE"),
    ),
    *(DType(i, f"GAP_SPARE_{i}", "spare", HEAD_OOC, frozenset()) for i in range(45, 48)),
    *(DType(i, f"SPARE_{i}", "spare", HEAD_OOC, frozenset()) for i in range(48, 64)),
)
DECISION_TYPES: Final = _DTYPE_TABLE
N_DTYPE: Final = 64
DT: Final[Mapping[str, int]] = {d.name: d.id for d in DECISION_TYPES}
LIVE_DTYPES: Final = frozenset(d.id for d in DECISION_TYPES if d.status == "live" and d.id)
COMBAT_DTYPES: Final = frozenset({DT["COMBAT_TURN"], DT["COMBAT_CHOICE"]})

# 每个活跃动作类型的选项 Token 所属的 Section（SCHEMA.md 第 2.7 节）。在战斗内
# 沿用 #1081 的 S_ctx 动作 Section（`tokens._action_tokens`）；在战斗外，等价类的
# Token 位于其载荷对应的 Section，无内容选项（跳过、离开、拒绝、确认、献祭、开箱）
# 则归入 OPT_FIXED。预留动作类型在对应填充事件启用时获得其 Section。
KIND_SECTION: Final[Mapping[int, int]] = {
    AK["PLAY"]: SEC["ACT_PLAY"],
    AK["PLAY_TARGET"]: SEC["ACT_PLAY"],
    AK["END_TURN"]: SEC["ACT_END"],
    AK["POTION"]: SEC["ACT_POTION"],
    AK["POTION_TARGET"]: SEC["ACT_POTION"],
    AK["CHOOSE"]: SEC["ACT_CHOOSE"],
    AK["CHOOSE_DONE"]: SEC["ACT_SKIP"],
    **{
        AK[k]: SEC["OPT_CARD"]
        for k in (
            "PICK_CARD_REWARD",
            "PICK_CARD_BUNDLE",
            "SHOP_BUY_CARD",
            "SHOP_REMOVE_CARD",
            "SMITH_CARD",
            "REMOVE_DECK_CARD",
            "UPGRADE_DECK_CARD",
            "TRANSFORM_DECK_CARD",
            "ENCHANT_DECK_CARD",
            "GRANT_DECK_CARD",
        )
    },
    **{AK[k]: SEC["OPT_RELIC"] for k in ("PICK_RELIC_REWARD", "PICK_BOSS_RELIC", "SHOP_BUY_RELIC")},
    **{AK[k]: SEC["OPT_POTION"] for k in ("SHOP_BUY_POTION", "POTION_SWAP_DISCARD")},
    AK["MOVE"]: SEC["OPT_MOVE"],
    AK["EVENT_CHOICE"]: SEC["OPT_EVENT"],
    AK["REST_OPTION"]: SEC["OPT_REST"],
    **{
        AK[k]: SEC["OPT_FIXED"]
        for k in (
            "SKIP_CARD_REWARD",
            "SACRIFICE_CARD_REWARD",
            "SKIP_RELIC_REWARD",
            "LEAVE",
            "COLLECT_TREASURE",
            "POTION_SWAP_DECLINE",
            "GRANT_CONFIRM",
        )
    },
}
# "ooc-potion" 动作类型（第 4c 节）与奖励界面动作类型（第 4d 节）对应的 Section，
# 以及允许提供药水弹窗的决策类型集合。不参与哈希（由对应填充事件动态追加）。
FILL_KIND_SECTION: Final[Mapping[int, int]] = {
    **{k: OOC_POTION_SECTION for k in OOC_POTION_KINDS},
    **{k: REWARD_SCREEN_SECTION for k in REWARD_SCREEN_KINDS - {AK["PROCEED_REWARDS"]}},
    AK["PROCEED_REWARDS"]: SEC["OPT_FIXED"],
    AK["SKIP_TREASURE"]: SEC["OPT_FIXED"],
}
# 奖励界面的决策类型（第 4d 节）。
REWARD_SCREEN_DTYPES: Final = frozenset({DT["REWARD_SCREEN"], DT["TREASURE_CHOICE"]})
# 当该环境变量为 "1" 时，表示当前进程声明启用奖励界面（"#1069"）；learner 会根据
# `--filled` 自动设置它（`factory.set_fill_reward_screen`）。
REWARD_SCREEN_ENV: Final = "STS2_E2E_REWARD_SCREEN"


def reward_screen_declared() -> bool:
    """当前进程是否声明了 "#1069"（奖励界面）填充事件。"""
    return os.environ.get(REWARD_SCREEN_ENV, "") == "1"


OOC_POTION_HOST_DTYPES: Final = frozenset(
    DT[n]
    for n in (
        "NEOW",
        "MAP",
        "CARD_REWARD",
        "CARD_BUNDLE",
        "RELIC_REWARD",
        "BOSS_RELIC",
        "SHOP",
        "REST",
        "EVENT",
        "TREASURE",
        "REWARD_SCREEN",
        "TREASURE_CHOICE",
    )
)


def dtype_kinds(dtype: int) -> frozenset[int]:
    """返回决策类型 `dtype` 允许提供的动作类型集合：基础 `DType.kinds`，在支持药水弹窗的
    界面上追加 "ooc-potion" 动作类型（第 4c 节），在奖励界面上追加其对应动作类型（第 4d 节）。"""
    kinds = DECISION_TYPES[dtype].kinds
    if dtype == DT["REWARD_SCREEN"]:
        kinds = kinds | REWARD_SCREEN_KINDS
    return kinds | OOC_POTION_KINDS if dtype in OOC_POTION_HOST_DTYPES else kinds


# 战斗外行中位于头部与选项 Token 之间的主体 Section，按此固定顺序排列（SCHEMA.md 第 2.1 节）。
OOC_BODY_SECTIONS: Final = (SEC["DECK"], SEC["RELIC"], SEC["POTION"], SEC["OFFER"], SEC["MAPNODE"])


# ═══════════════════════════════════════════════════════════════════════════
# 7. 上限（Caps）。
# ═══════════════════════════════════════════════════════════════════════════

TOKEN_BUCKETS: Final = (32, 48, 64, 96, 128, 192, 256)
MAX_TOKENS: Final = 256
MAX_OPTIONS: Final = 64  # 每次决策的归并选项类上限（强断言）
MAX_MEMBERS: Final = 255  # 每次决策的原始合法动作上限（uint8 安全，强断言）
MAX_FIGHT_TURNS: Final = 100  # 战斗达到回合上限视作失败
MAX_FIGHT_DECISIONS: Final = 1000
MAX_RUN_DECISIONS: Final = 6000
CAP_ALARM_RATE: Final = 0.001
MAX_MAPNODES: Final = 40
MAX_BOSS_TOKENS: Final = 2
N_SUMMARY_TOKENS: Final = 5
MAX_PRIV: Final = 16  # PRIV_DRAW <= 10 + PRIV_ENEMY <= 5 + PRIV_RUN 1
PRIV_DRAW_K: Final = 10
PRIV_ENEMY_K: Final = 5  # 每个敌人槽位一个
PRIV_RUN_K: Final = 1
MAX_POOL: Final = 1024  # 每行池化条目上限，主干（pool_*）与 PRIV（ppool_*）各自独立计

# 专项练习单元（Practice cells，§3.3）；255 表示非练习片段。
CELLS: Final = (
    "ELITE_ACT1",
    "ELITE_ACT2",
    "ELITE_ACT3",
    "BOSS_ACT1",
    "BOSS_ACT2",
    "BOSS_ACT3_DOUBLE",
)
CELL_NONE: Final = 255
ACTORS: Final = ("student", "combat_teacher", "run_teacher")

# Token 标志位（每个 Token 占 1 字节 uint8）。
TF_OPTION: Final = 1  # 选项 Token（属于某个选项等价类的成员）
TF_REP: Final = 2  # 等价类代表元：供 student 看到的选项 Token
TF_HIDDEN: Final = 4  # 对 student 隐藏（非代表元的同类成员）
TF_TEACHER: Final = 8  # 位于战斗 teacher 视野内（S_ctx 块）
TF_POOLED: Final = 16  # 池化汇总 Token（SUM_*）：拥有对应的池化条目
TF_KNOWN: Final = TF_OPTION | TF_REP | TF_HIDDEN | TF_TEACHER | TF_POOLED

# 预留列与预留 ID 仅在以下填充事件发生后才开始承载数据。Schema 哈希不会
# 改变；`filled` stamp 负责记录哪些填充事件已启用。
FILL_EVENTS: Final = (
    "WP-ENG-1",
    "content-prior",
    "D9",
    "#1069",
    FILL_CHARS,
    FILL_OOC_POTION,
    FILL_FOOL,
    FILL_DECK_SELECT,
    FILL_RUN_HISTORY,
    FILL_ROUTE_RELIC,
)


# ═══════════════════════════════════════════════════════════════════════════
# 8. 分类规则：每次决策唯一映射到一种决策类型，每个选项唯一映射到一种动作类型，
#    否则抛出异常。
# ═══════════════════════════════════════════════════════════════════════════

_OOC_SIMPLE: Final[Mapping[str, str]] = {
    "move": "MOVE",
    "sacrifice_card_reward": "SACRIFICE_CARD_REWARD",
    "pick_relic_reward": "PICK_RELIC_REWARD",
    "skip_relic": "SKIP_RELIC_REWARD",
    "pick_boss_relic": "PICK_BOSS_RELIC",
    "shop_buy_card": "SHOP_BUY_CARD",
    "shop_buy_relic": "SHOP_BUY_RELIC",
    "shop_buy_potion": "SHOP_BUY_POTION",
    "shop_remove_card": "SHOP_REMOVE_CARD",
    "leave_shop": "LEAVE",
    "rest_option": "REST_OPTION",
    "smith_card": "SMITH_CARD",
    "event_choice": "EVENT_CHOICE",
    "collect_treasure": "COLLECT_TREASURE",
    "remove_deck_card": "REMOVE_DECK_CARD",
    "upgrade_deck_card": "UPGRADE_DECK_CARD",
    "transform_deck_card": "TRANSFORM_DECK_CARD",
    "enchant_deck_card": "ENCHANT_DECK_CARD",
    # "ooc-potion" 填充事件（第 4c 节）；绝不作为主导动作类型（leading kind）。
    "use_potion_ooc": "USE_POTION_OOC",
    "discard_potion": "DISCARD_POTION",
}

# 主导动作类型 -> 决策类型，按此顺序依次匹配。
_DTYPE_BY_KIND: Final = (
    ("REST_OPTION", "REST"),
    ("SHOP_BUY_CARD", "SHOP"),
    ("SHOP_BUY_RELIC", "SHOP"),
    ("SHOP_BUY_POTION", "SHOP"),
    ("SHOP_REMOVE_CARD", "SHOP"),
    ("LEAVE", "SHOP"),
    ("MOVE", "MAP"),
    ("PICK_CARD_BUNDLE", "CARD_BUNDLE"),
    ("PICK_CARD_REWARD", "CARD_REWARD"),
    ("SKIP_CARD_REWARD", "CARD_REWARD"),
    ("SACRIFICE_CARD_REWARD", "CARD_REWARD"),
    ("PICK_RELIC_REWARD", "RELIC_REWARD"),
    ("SKIP_RELIC_REWARD", "RELIC_REWARD"),
    ("PICK_BOSS_RELIC", "BOSS_RELIC"),
    ("SMITH_CARD", "SMITH"),
    ("POTION_SWAP_DISCARD", "POTION_SWAP"),
    ("POTION_SWAP_DECLINE", "POTION_SWAP"),
    ("REMOVE_DECK_CARD", "CARD_REMOVE"),
    ("UPGRADE_DECK_CARD", "CARD_UPGRADE"),
    ("TRANSFORM_DECK_CARD", "CARD_TRANSFORM"),
    ("ENCHANT_DECK_CARD", "CARD_ENCHANT"),
    ("GRANT_DECK_CARD", "CARD_GRANT"),
    ("GRANT_CONFIRM", "CARD_GRANT"),
    # 奖励界面（第 4d 节）：战斗房间的奖励界面恒提供 proceed，宝箱界面恒提供跳过。
    ("PROCEED_REWARDS", "REWARD_SCREEN"),
    ("SKIP_TREASURE", "TREASURE_CHOICE"),
    ("COLLECT_TREASURE", "TREASURE"),
    ("EVENT_CHOICE", "EVENT"),
)

# 奖励界面的奖励类型（`available_actions()` 中的 `reward`）-> 动作类型词干。
_REWARD_KIND_STEM: Final[Mapping[str, str]] = {
    "gold": "REWARD_GOLD",
    "potion": "REWARD_POTION",
    "relic": "REWARD_RELIC",
    "card": "REWARD_CARD",
    "special_card": "REWARD_SPECIAL_CARD",
    "card_removal": "REWARD_CARD_REMOVAL",
}


def _reward_action_kind(action: Mapping[str, Any]) -> int:
    """根据奖励界面动作所指代的奖励，返回其动作类型 ID（第 4d 节）。"""
    a = action.get("action")
    if a == "proceed_rewards":
        return AK["SKIP_TREASURE"] if action.get("chest") else AK["PROCEED_REWARDS"]
    take = a == "take_reward"
    reward = action.get("reward")
    if reward == "chest_relic":
        return AK["COLLECT_TREASURE"] if take else AK["SKIP_TREASURE"]
    stem = _REWARD_KIND_STEM.get(str(reward))
    if stem is None:
        raise SchemaError(f"{a} names no known reward: {reward!r}")
    return AK[("TAKE_" if take else "SKIP_") + stem]


def ooc_action_kind(
    action: Mapping[str, Any], *, bundles: bool = False, grant_n_options: int | None = None
) -> int:
    """返回单个战斗外环境动作对应的动作类型 ID。

    参数:
        action: `Decision.actions` 中的单个条目（经过 `mask_rejectable` 处理后）。
        bundles: `rm.card_reward_bundles()` 是否非空（如 Scroll Boxes）。
        grant_n_options: `len(rm.card_grant_options())`；仅 `grant_deck_card` 需要，
            其中 `idx == n` 表示 Sea Glass 的确认结束选项。

    异常:
        SchemaError: 遇到未知动作类型（如 `unhandled`、`unknown` 或新增类型）。
    """
    a = action.get("action")
    if a == "pick_card_reward":
        if action.get("idx") is None:
            if bundles:
                raise SchemaError("a card bundle offers no skip")
            return AK["SKIP_CARD_REWARD"]
        return AK["PICK_CARD_BUNDLE"] if bundles else AK["PICK_CARD_REWARD"]
    if a == "potion_swap":
        slot = action.get("discard_slot")
        return AK["POTION_SWAP_DECLINE"] if slot is None else AK["POTION_SWAP_DISCARD"]
    if a == "grant_deck_card":
        if grant_n_options is None:
            raise SchemaError("grant_deck_card needs grant_n_options")
        idx = int(action["idx"])
        if idx == grant_n_options:
            return AK["GRANT_CONFIRM"]
        if not 0 <= idx < grant_n_options:
            raise SchemaError(f"grant_deck_card idx {idx} outside 0..{grant_n_options}")
        return AK["GRANT_DECK_CARD"]
    if a in ("take_reward", "skip_reward", "proceed_rewards"):
        return _reward_action_kind(action)
    name = _OOC_SIMPLE.get(str(a))
    if name is None:
        raise SchemaError(f"unknown out-of-combat action kind {a!r}")
    return AK[name]


def combat_action_kind(action: Mapping[str, Any]) -> int:
    """返回 `cs.legal_actions()` 中单个条目的动作类型 ID。"""
    a = action.get("action")
    if a == "play":
        return AK["PLAY"] if action.get("target_index") is None else AK["PLAY_TARGET"]
    if a == "end_turn":
        return AK["END_TURN"]
    if a in ("potion", "drink_potion"):
        return AK["POTION"] if action.get("target_index") is None else AK["POTION_TARGET"]
    if a == "choose":
        return AK["CHOOSE"] if action.get("selection") else AK["CHOOSE_DONE"]
    if a in ("channel", "evoke"):
        return AK["COMBAT_OTHER"]
    raise SchemaError(f"unknown combat action kind {a!r}")


def classify_ooc(
    actions: Sequence[Mapping[str, Any]],
    *,
    event_name: str | None = None,
    bundles: bool = False,
    grant_n_options: int | None = None,
) -> tuple[int, list[int]]:
    """根据动作集合分类战斗外决策，返回 `(dtype, kinds)`。

    `event_name` 为 `rm.current_event_name()`（在 `materialize_event()` 之后）；
    当其为 `"Neow"` 时，事件决策将被归类为 NEOW。
    """
    if not actions:
        raise SchemaError("a decision needs at least one action")
    kinds = [ooc_action_kind(a, bundles=bundles, grant_n_options=grant_n_options) for a in actions]
    names = {kind_name(k) for k in kinds}
    for kind, dtype in _DTYPE_BY_KIND:
        if kind in names:
            if dtype == "EVENT" and event_name == "Neow":
                dtype = "NEOW"
            d = DT[dtype]
            check_kinds(d, kinds)
            return d, kinds
    raise SchemaError(f"no decision type for action kinds {sorted(names)}")


def classify_combat(
    legal: Sequence[Mapping[str, Any]], pending_choice: Mapping[str, Any] | None
) -> tuple[int, list[int]]:
    """根据 `cs.legal_actions()` 与 `cs.pending_choice()` 分类战斗决策，返回 `(dtype, kinds)`。"""
    if not legal:
        raise SchemaError("a decision needs at least one action")
    kinds = [combat_action_kind(a) for a in legal]
    d = DT["COMBAT_CHOICE"] if pending_choice is not None else DT["COMBAT_TURN"]
    check_kinds(d, kinds)
    return d, kinds


def check_kinds(dtype: int, kinds: Sequence[int]) -> None:
    """检查 `kinds` 中的每个动作类型是否均为 `dtype` 所允许（`dtype_kinds`），否则抛出异常。"""
    allowed = dtype_kinds(dtype)
    bad = sorted({kind_name(k) for k in kinds if k not in allowed})
    if bad:
        raise SchemaError(f"{DECISION_TYPES[dtype].name} cannot offer {bad}")


# ═══════════════════════════════════════════════════════════════════════════
# 9. 去重（Dedupe）。同一等价类的成员共享相同的键；等价类顺序按首次出现排序；
#    代表元取第一个成员。该规则在 G-schema 时冻结。
# ═══════════════════════════════════════════════════════════════════════════


def _canon(x: Any) -> str:
    return json.dumps(x, sort_keys=True, default=str)


def card_key(card: Mapping[str, Any]) -> str:
    """卡牌的可见身份键：即 #1081 的 `_canon(_card(card))`。

    包含费用、附魔（及其数值）、折磨（affliction）、单卡伤害与格挡、
    计算值与各类标志位，因此带附魔的 Strike 与普通 Strike，或已打出过的与
    全新的 Rampage 绝不会合并；而完全相同的普通 Strike 会合并。
    """
    from ppo.combat_ctx.snapshot import _card

    return _canon(_card(dict(card)))


_PILES: Final = {
    "hand": "hand",
    "draw": "draw_pile",
    "discard": "discard_pile",
    "exhaust": "exhaust_pile",
}


def choice_option_key(
    choice: Mapping[str, Any], s: int, piles: Mapping[str, Sequence[Mapping[str, Any]]]
) -> str:
    """待定选择（pending choice）中选项 `s` 的可见内容键：当它位于玩家可见的牌堆中时，
    包含其所属牌堆与完整卡牌信息（`card_key`），否则取选项自身的字段
    （id、upgraded、type、pile）。

    牌堆名称必须纳入键中，因为 tokenizer 会对其进行编码（`choice_pile`）：
    位于手牌与抽牌堆中的同一张卡属于两个不同选项（#1097，某次同时提供手牌与
    抽牌堆中 TEAR_ASUNDER 的 card_select 曾将两者误合并）。"""
    opt = (choice.get("cards") or choice.get("options") or [])[s]
    pile = piles.get(_PILES.get(str(opt.get("pile")), ""), None)
    idx = opt.get("index")
    if pile is not None and isinstance(idx, int) and 0 <= idx < len(pile):
        return _canon({"pile": opt.get("pile"), "card": card_key(pile[idx])})
    return _canon({k: opt.get(k) for k in ("id", "upgraded", "type", "pile")})


def _in_unordered_pile(choice: Mapping[str, Any], s: int, piles: Mapping[str, Any]) -> bool:
    """判断选项 `s` 是否属于抽牌堆、弃牌堆或消耗堆中的卡牌（即 `choice_option_key`
    的完整卡牌分支，且不在手牌中）。"""
    opt = (choice.get("cards") or choice.get("options") or [])[s]
    name = str(opt.get("pile"))
    pile = piles.get(_PILES.get(name, ""), None)
    idx = opt.get("index")
    return (
        name in ("draw", "discard", "exhaust")
        and pile is not None
        and isinstance(idx, int)
        and 0 <= idx < len(pile)
    )


def combat_class_keys(
    legal: Sequence[Mapping[str, Any]],
    hand: Sequence[Mapping[str, Any]],
    potions: Sequence[Any],
    *,
    choice: Mapping[str, Any] | None = None,
    outcome: Callable[[int], str] | None = None,
    piles: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
) -> list[str]:
    """为每个合法战斗动作生成一个去重键；键相同的动作合并为同一等价类。

    参数:
        legal: belief view 索引空间下的合法动作列表（`snapshot.obs_actions`）。
        hand: `state_to_dict(bv)["deck"]["hand"]`。
        potions: 按槽位排列的 belief view 药水 ID 列表。
        choice: `bv.pending_choice()`；存在 `choose` 动作时必填。
        outcome: `i -> choose_outcome_key(bv.clone() after legal[i])`；
            存在 `choose` 动作时必填。
        piles: `state_to_dict(bv)["deck"]`（hand、draw_pile、discard_pile、
            exhaust_pile），用于读取所选选项的内容。

    出牌（play）以 `(card_key(card), target_index)` 为键，药水（potion）以
    `(potion id, target_index)` 为键。选择（choose）则同时以结算结果 AND
    所选选项的内容为键：多选过程中的单步增量选择（如 `discard_from_hand_and_draw`，
    最多选 3-6 张）无论选哪张牌都不会立刻改变诚实快照（honest snapshot），
    因此仅凭结果键会把不同卡牌错误合并。
    """
    keys = []
    for i, a in enumerate(legal):
        kind = combat_action_kind(a)
        if kind in (AK["PLAY"], AK["PLAY_TARGET"]):
            keys.append(
                _canon(["play", card_key(hand[int(a["card_index"])]), a.get("target_index")])
            )
        elif kind in (AK["POTION"], AK["POTION_TARGET"]):
            slot = int(a["slot"])
            pid = potions[slot] if slot < len(potions) else None
            keys.append(_canon(["potion", pid, a.get("target_index")]))
        elif kind in (AK["CHOOSE"], AK["CHOOSE_DONE"]):
            if outcome is None or choice is None:
                raise SchemaError("choose actions need choice and outcome")
            picks = [int(x) for x in a.get("selection") or []]
            sel = [choice_option_key(choice, x, piles or {}) for x in picks]
            # GH #1800：仅由抽牌堆、弃牌堆或消耗堆卡牌组成的选择（向玩家展示时已排序，
            # 相同副本对玩家完全无差别）只按内容建键。其结算结果引入的差异仅仅来自
            # 引擎内部 uid 在随机抽牌下的牌堆顺序。
            unordered = bool(picks) and all(
                _in_unordered_pile(choice, x, piles or {}) for x in picks
            )
            keys.append(_canon(["choose", "" if unordered else outcome(i), sorted(sel)]))
        else:
            keys.append(_canon([ACTION_KINDS[kind].name, i]))
    return keys


def ooc_class_keys(kinds: Sequence[int], payloads: Sequence[Any]) -> list[str]:
    """为每个战斗外选项生成一个去重键；键相同的选项合并为同一等价类。

    只有载荷为纯内容的选项会合并：卡组选牌（移除、升级、变化、附魔、锻造、
    商店删牌服务；载荷为可见卡组卡牌）、备选卡牌（卡牌奖励、赐牌；载荷为卡牌）、
    商店商品（载荷为含价格的商品信息）以及药水替换丢弃（载荷为药水 ID）。
    其余所有类型（含卡包 bundle）均按位置建键，绝不合并。
    """
    mergeable = {
        AK[n]
        for n in (
            "PICK_CARD_REWARD",
            "SHOP_BUY_CARD",
            "SHOP_BUY_RELIC",
            "SHOP_BUY_POTION",
            "SHOP_REMOVE_CARD",
            "SMITH_CARD",
            "POTION_SWAP_DISCARD",
            "REMOVE_DECK_CARD",
            "UPGRADE_DECK_CARD",
            "TRANSFORM_DECK_CARD",
            "ENCHANT_DECK_CARD",
            "GRANT_DECK_CARD",
        )
    }
    if len(kinds) != len(payloads):
        raise SchemaError("kinds and payloads differ in length")
    return [
        _canon([k, p]) if k in mergeable else _canon([k, "pos", i])
        for i, (k, p) in enumerate(zip(kinds, payloads, strict=True))
    ]


def _at(xs: Any, i: Any) -> Any:
    try:
        return xs[int(i)]
    except (IndexError, KeyError, TypeError, ValueError):
        raise SchemaError(f"option index {i!r} outside its offer list") from None


def _deck_card(obs: Mapping[str, Any], deck_i: Any) -> list[Any]:
    ench = obs.get("deck_enchantments") or []
    e = ench[int(deck_i)] if int(deck_i) < len(ench) else None
    return [_at(obs["deck"], deck_i), e]


def ooc_payloads(
    obs: Mapping[str, Any], actions: Sequence[Mapping[str, Any]], kinds: Sequence[int]
) -> list[Any]:
    """提取每个战斗外选项的可见载荷（作为 `ooc_class_keys` 的输入）。

    `obs` 为该决策对应的 `PpoRunEnv.observe()`。卡组卡牌的载荷为
    `master_deck_detailed()` 条目加上其 `master_deck_enchantments()` 条目；
    备选卡牌为 `(id, upgraded, enchantment)`；商店商品为其库存字典
    （id、price、打折标志、upgraded）；药水替换丢弃为对应槽位中的药水。
    """
    out: list[Any] = []
    for a, k in zip(actions, kinds, strict=True):
        n = ACTION_KINDS[k].name
        if n in ("PICK_CARD_REWARD", "PICK_CARD_BUNDLE"):
            i = a["idx"]
            ench = obs.get("card_reward_option_enchantments") or []
            upg = obs.get("card_reward_option_upgraded") or []
            out.append(
                [
                    _at(obs.get("card_reward_option_ids") or [], i),
                    upg[int(i)] if int(i) < len(upg) else None,
                    ench[int(i)] if int(i) < len(ench) else None,
                ]
            )
        elif n == "SMITH_CARD":
            i = a["idx"]
            ench = obs.get("smith_option_enchantments") or []
            out.append([_at(obs["smith_options"], i), ench[int(i)] if int(i) < len(ench) else None])
        elif n == "REMOVE_DECK_CARD":
            i = a["idx"]
            ench = obs.get("card_removal_option_enchantments") or []
            out.append(
                [_at(obs["card_removal_options"], i), ench[int(i)] if int(i) < len(ench) else None]
            )
        elif n in ("UPGRADE_DECK_CARD", "TRANSFORM_DECK_CARD", "ENCHANT_DECK_CARD"):
            field = {
                "UPGRADE_DECK_CARD": "upgrade_select_deck_indices",
                "TRANSFORM_DECK_CARD": "transform_select_deck_indices",
                "ENCHANT_DECK_CARD": "enchant_select_deck_indices",
            }[n]
            out.append(_deck_card(obs, _at(obs[field], a["idx"])))
        elif n == "GRANT_DECK_CARD":
            i = a["idx"]
            ench = obs.get("card_grant_option_enchantments") or []
            out.append(
                [_at(obs["card_grant_options"], i), ench[int(i)] if int(i) < len(ench) else None]
            )
        elif n in ("SHOP_BUY_CARD", "SHOP_BUY_RELIC", "SHOP_BUY_POTION"):
            shelf = {"SHOP_BUY_CARD": "cards", "SHOP_BUY_RELIC": "relics"}.get(n, "potions")
            items = {int(x["idx"]): x for x in obs["shop"][shelf]}
            item = dict(_at(items, a["idx"]))
            item.pop("idx", None)
            out.append(item)
        elif n == "SHOP_REMOVE_CARD":
            out.append(_deck_card(obs, a["deck_idx"]))
        elif n == "POTION_SWAP_DISCARD":
            out.append(_at(obs["potions"], a["discard_slot"]))
        else:
            out.append(None)
    return out


def merge_classes(keys: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """根据成员键归并等价类，返回 `(member_class uint16 [M], rep_member uint16 [C])`。"""
    first: dict[str, int] = {}
    cls = np.empty(len(keys), np.uint16)
    reps: list[int] = []
    for i, k in enumerate(keys):
        c = first.get(k)
        if c is None:
            c = first[k] = len(reps)
            reps.append(i)
        cls[i] = c
    return cls, np.asarray(reps, np.uint16)


def merge_probs(member_logits: np.ndarray, member_class: np.ndarray, n_classes: int) -> np.ndarray:
    """由成员 logits 归并计算 teacher 的等价类概率分布（使用 log-sum-exp 归并）。"""
    lg = np.asarray(member_logits, np.float64)
    out = np.full(n_classes, -np.inf)
    for c in range(n_classes):
        m = lg[member_class == c]
        if len(m):
            hi = m.max()
            out[c] = hi + np.log(np.exp(m - hi).sum())
    out -= out.max()
    p = np.exp(out)
    return (p / p.sum()).astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════
# 10. Actor -> learner 的 row batch：结构体数组（struct of arrays），按每行计数呈不规则（ragged）布局。
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str
    axis: str  # row | tok | mem | cls | priv | pool | ppool
    width: int  # 0 表示一维，否则为第二维宽度
    doc: str


ROW_FIELDS: Final[tuple[Field, ...]] = (
    # 必需字段（任务契约；名称固定）
    Field("run_uid", "int64", "row", 0, "unique per run or practice segment"),
    Field("t", "int32", "row", 0, "order of the stored row within its run or segment"),
    Field("is_combat", "bool", "row", 0, "combat decision"),
    Field("dtype", "uint8", "row", 0, "decision type (DECISION_TYPES)"),
    Field(
        "reward",
        "float32",
        "row",
        0,
        "all reward from this row to the next stored row of the run, or to the end;"
        " 0 on a bootstrap row",
    ),
    Field(
        "done",
        "bool",
        "row",
        0,
        "the run or segment ended: after this row, or at it when it is a bootstrap row",
    ),
    Field(
        "bootstrap",
        "bool",
        "row",
        0,
        "value-only row, its run's last: an iteration cut (stored again next iteration,"
        " same t) or, with done, a practice segment's end; no loss or statistic",
    ),
    Field("actor", "uint8", "row", 0, "0 student, 1 combat teacher, 2 run teacher"),
    Field("logp_behav", "float32", "row", 0, "log prob of the taken class under the actor"),
    Field("n_classes", "uint16", "row", 0, "merged options (>= 2)"),
    Field("action", "uint16", "row", 0, "index of the taken merged class"),
    Field("iter", "int32", "row", 0, "collection iteration"),
    Field("v_behav", "float32", "row", 0, "acting-time value (logging only)"),
    Field("cell", "uint8", "row", 0, "practice cell (CELLS), 255 = not practice"),
    # 不规则（ragged）布局字段
    Field("n_tok", "int32", "row", 0, "tokens in the row"),
    Field("n_mem", "uint16", "row", 0, "members (raw legal actions)"),
    Field("n_priv", "int32", "row", 0, "PRIV tokens"),
    Field("n_pool", "int32", "row", 0, "pooled entries"),
    Field("n_ppool", "int32", "row", 0, "PRIV pooled entries"),
    Field("sctx_lo", "uint16", "row", 0, "first S_ctx token (combat rows)"),
    Field("n_sctx", "uint16", "row", 0, "S_ctx tokens (0 out of combat)"),
    Field("t_src", "uint8", "row", 0, "teacher of `tprob`: 0 none, 1 combat, 2 run"),
    Field("cat", "int16", "tok", N_CAT, "categorical columns"),
    Field("cont", "float16", "tok", N_CONT, "continuous columns"),
    Field("sec", "int8", "tok", 0, "section id"),
    Field("tok_flags", "uint8", "tok", 0, "TF_* bits"),
    Field("mem_tok", "uint16", "mem", 0, "token of each member, env action order"),
    Field("mem_class", "uint16", "mem", 0, "class of each member"),
    Field("cls_tok", "uint16", "cls", 0, "representative token of each class"),
    Field("cls_kind", "uint8", "cls", 0, "action kind of each class"),
    Field("tprob", "float32", "cls", 0, "teacher class probabilities, NaN when none"),
    Field("pcat", "int16", "priv", N_CAT, "PRIV categorical columns"),
    Field("pcont", "float16", "priv", N_CONT, "PRIV continuous columns"),
    Field("psec", "int8", "priv", 0, "PRIV section id"),
    Field("pool_tok", "uint16", "pool", 0, "token owning the entry"),
    Field("pool_vid", "uint16", "pool", 0, "vocabulary id"),
    Field("pool_w", "float16", "pool", 0, "weight (count)"),
    Field("ppool_tok", "uint16", "ppool", 0, "PRIV token owning the entry"),
    Field("ppool_vid", "uint16", "ppool", 0, "vocabulary id"),
    Field("ppool_w", "float16", "ppool", 0, "weight (count)"),
)
REQUIRED_ROW_FIELDS: Final = (
    "run_uid",
    "t",
    "is_combat",
    "dtype",
    "reward",
    "done",
    "bootstrap",
    "actor",
    "logp_behav",
    "n_classes",
    "action",
    "iter",
    "v_behav",
    "cell",
)
FIELDS: Final[Mapping[str, Field]] = {f.name: f for f in ROW_FIELDS}
_AXIS_COUNT: Final = {
    "tok": "n_tok",
    "mem": "n_mem",
    "cls": "n_classes",
    "priv": "n_priv",
    "pool": "n_pool",
    "ppool": "n_ppool",
}


def row_numpy_dtype() -> np.dtype:
    """将所有固定宽度的逐行字段打包为单个 numpy 结构化 dtype。"""
    return np.dtype([(f.name, f.dtype) for f in ROW_FIELDS if f.axis == "row"])


def empty_row_batch() -> dict[str, np.ndarray]:
    """构造合法的零行批次（所有字段齐备，dtype 与第二维宽度正确）。"""
    return {
        f.name: np.zeros((0, f.width) if f.width else (0,), np.dtype(f.dtype)) for f in ROW_FIELDS
    }


def _fail(msg: str) -> None:
    raise SchemaError(msg)


def concat_row_batches(batches: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """按顺序将多个 `batches` 拼接为单个批次（行内局部索引无需偏移，
    因此直接沿第 0 维拼接每个字段即可）。"""
    if not batches:
        return empty_row_batch()
    return {f.name: np.concatenate([np.asarray(b[f.name]) for b in batches]) for f in ROW_FIELDS}


def take_rows(
    b: Mapping[str, np.ndarray], rows: Sequence[int] | np.ndarray
) -> dict[str, np.ndarray]:
    """按给定索引顺序从 `b` 中抽取 `rows` 对应的子批次，同步切片所有不规则轴：
    用于构造 minibatch 或分层样本（stratum）。"""
    rows = np.asarray(rows, np.int64)
    off = row_offsets(b)
    out: dict[str, np.ndarray] = {}
    for f in ROW_FIELDS:
        x = b[f.name]
        if f.axis == "row":
            out[f.name] = x[rows]
            continue
        o = off[f.axis]
        parts = [np.arange(o[r], o[r + 1]) for r in rows]
        out[f.name] = x[np.concatenate(parts) if parts else np.zeros(0, np.int64)]
    return out


def validate_row_batch(
    b: Mapping[str, np.ndarray], *, allow_reserved: bool = False, runs: bool = False
) -> None:
    """校验 `b` 是否为格式完好的 actor-to-learner 批次，否则抛出 `SchemaError`。

    批次级检查：字段完整性、dtype 与宽度；不规则轴长度；各类上限；ID 范围；
    reward、价值与对数概率的有限性；actor 与 teacher 来源与行类型匹配；bootstrap 行
    （SCHEMA.md 第 9.1 节）：reward 为 0，且 `done` 仅允许出现在练习片段的战斗外终止行上。

    逐行检查（`_check_row`）：头部结构（RUNCTX、按序排列的 5 个 SUM_* Token、1-2 个 BOSS，
    以及其余角色战斗行上的 ALLY 与 ORB Token，见第 4b 节）；RUNCTX 的 X_DTYPE 等于 `dtype`，
    其遭遇 ID 在战斗外为 NONE，事件 ID 仅出现在 EVENT 与 NEOW 行上；成员 -> 等价类映射
    （满射、按首次出现编号、`action` 在范围内）；等价类代表 Token 等于其首个成员的 Token；
    TF_OPTION、TF_REP、TF_HIDDEN、TF_TEACHER 与 TF_POOLED 恰好标记对应 Token；每个成员的
    X_KIND 与 Section 符合其等价类动作类型（`KIND_SECTION`）；战斗行的 S_ctx 块从
    `sctx_lo` = 6 + bosses（+ 其 ALLY 与 ORB Token）延伸至行尾，以 STATE 开头、以 `n_mem`
    个动作 Token 结尾；战斗外行的主体 Section 按固定顺序排列，选项 Token 位于末尾且按
    等价类排序；池化条目挂在 SUM_* Token（PRIV 挂在 PRIV_RUN）上，索引合法、无重复、权重
    为有限正值；PRIV Section 及其分 Section 上限；以及 teacher 概率分布（无 teacher 时全为
    NaN，否则构成合法概率分布）。

    逐局检查（`runs=True`：用于单次迭代新采集的完整表，包含各局自上次截断以来存储的所有行）：
    每局的 `t` 互异且连续、归属同一练习单元，且以最后一行闭合——该行是本局唯一的 done 或
    bootstrap 行（终局、迭代截断或练习结束）。对于派生批次（minibatch、分层样本、含留存行
    的 learner 表）应保持 `runs=False`。紧凑格式批次（`COMPACT_ROW_FIELDS`）会先还原为
    稠密行（`dense_rows`）再行校验。
    """
    if "ccont" in b:
        b = dense_rows(b)
    for f in ROW_FIELDS:
        if f.name not in b:
            _fail(f"missing field {f.name!r}")
        x = b[f.name]
        if not isinstance(x, np.ndarray):
            _fail(f"{f.name}: not a numpy array")
        if x.dtype != np.dtype(f.dtype):
            _fail(f"{f.name}: dtype {x.dtype} != {f.dtype}")
        want = 2 if f.width else 1
        if x.ndim != want or (f.width and x.shape[1] != f.width):
            _fail(f"{f.name}: shape {x.shape}, want ndim {want} width {f.width or '-'}")
    n = len(b["run_uid"])
    for f in ROW_FIELDS:
        if f.axis == "row" and len(b[f.name]) != n:
            _fail(f"{f.name}: {len(b[f.name])} rows != {n}")
    for axis, cnt in _AXIS_COUNT.items():
        total = int(b[cnt].astype(np.int64).sum())
        for f in ROW_FIELDS:
            if f.axis == axis and len(b[f.name]) != total:
                _fail(f"{f.name}: length {len(b[f.name])} != sum({cnt}) = {total}")
    if n == 0:
        return
    nc = b["n_classes"].astype(np.int64)
    nt = b["n_tok"].astype(np.int64)
    nm = b["n_mem"].astype(np.int64)
    if (nc < 2).any() or (nc > MAX_OPTIONS).any():
        _fail(f"n_classes outside 2..{MAX_OPTIONS}")
    if (nm < nc).any() or (nm > MAX_MEMBERS).any():
        _fail("n_mem must be in n_classes..MAX_MEMBERS")
    if (nt < 1).any() or (nt > MAX_TOKENS).any():
        _fail(f"n_tok outside 1..{MAX_TOKENS}")
    if (b["n_priv"] < 0).any() or (b["n_priv"] > MAX_PRIV).any():
        _fail(f"n_priv outside 0..{MAX_PRIV}")
    for cnt in ("n_pool", "n_ppool"):
        if (b[cnt] < 0).any() or (b[cnt] > MAX_POOL).any():
            _fail(f"{cnt} outside 0..{MAX_POOL}")
    if (b["t"] < 0).any() or (b["t"] >= MAX_RUN_DECISIONS).any():
        _fail(f"t outside 0..{MAX_RUN_DECISIONS - 1} (the run cap)")
    if (b["iter"] < 0).any():
        _fail("iter must be >= 0")
    if (b["action"].astype(np.int64) >= nc).any():
        _fail("action >= n_classes")
    if (b["actor"] > 2).any():
        _fail("actor not in 0..2")
    if ((b["cell"] >= len(CELLS)) & (b["cell"] != CELL_NONE)).any():
        _fail("cell not in CELLS or 255")
    if (b["t_src"] > 2).any():
        _fail("t_src not in 0..2")
    comb = b["is_combat"]
    if ((b["actor"] == 1) & ~comb).any() or ((b["actor"] == 2) & comb).any():
        _fail("actor 1 (combat teacher) acts only on combat rows, actor 2 (run teacher) only OOC")
    for name in ("reward", "v_behav"):
        if not np.isfinite(b[name]).all():
            _fail(f"{name} must be finite")
    lp = b["logp_behav"]
    if not np.isfinite(lp).all() or (lp > 1e-6).any():
        _fail("logp_behav must be finite and <= 0")
    boot = b["bootstrap"]
    if (boot & (b["reward"] != 0)).any():
        _fail("a bootstrap row carries reward 0 (its reward belongs to its next storing)")
    end = boot & b["done"]
    if (end & ((b["cell"] == CELL_NONE) | comb)).any():
        _fail("done on a bootstrap row marks a practice segment's out-of-combat end only")
    ok_dt = (
        LIVE_DTYPES
        | (REWARD_SCREEN_DTYPES if reward_screen_declared() else frozenset())
        | (
            frozenset(d.id for d in DECISION_TYPES if d.status != "live")
            if allow_reserved
            else set()
        )
    )
    for d in np.unique(b["dtype"]):
        if int(d) not in ok_dt:
            _fail(f"dtype {int(d)} not live")
    combat_dt = np.isin(b["dtype"], list(COMBAT_DTYPES))
    if (combat_dt != comb).any():
        _fail("is_combat disagrees with dtype")
    # "ooc-potion" 动作类型（第 4c 节）与奖励界面动作类型（第 4d 节）允许出现在声明对应事件的对局中。
    ok_kind = (
        LIVE_ACTION_KINDS
        | OOC_POTION_KINDS
        | REWARD_FILL_KINDS
        | (
            frozenset(k.id for k in ACTION_KINDS if k.status != "live" and k.id)
            if allow_reserved
            else set()
        )
    )
    sec, psec = b["sec"].astype(np.int64), b["psec"].astype(np.int64)
    if ((sec < 0) | (sec >= N_SECTION)).any() or ((psec < 0) | (psec >= N_SECTION)).any():
        _fail("section id out of range")
    if np.isin(sec, list(PRIV_SECTIONS)).any():
        _fail("PRIV section in the trunk tokens")
    if len(psec) and not np.isin(psec, list(PRIV_SECTIONS)).all():
        _fail("non-PRIV section in the PRIV arrays")
    if not allow_reserved and (
        np.isin(sec, list(RESERVED_SECTIONS)).any() or np.isin(psec, list(RESERVED_SECTIONS)).any()
    ):
        _fail("reserved section used")
    if (b["tok_flags"] & ~np.uint8(TF_KNOWN)).any():
        _fail("unknown token flag bits")
    _check_cat_ranges(b["cat"], "cat")
    _check_cat_ranges(b["pcat"], "pcat")
    for name in ("cont", "pcont"):
        if not np.isfinite(b[name]).all():
            _fail(f"{name}: non-finite value")
    for pre in ("pool", "ppool"):
        vid, w = b[f"{pre}_vid"].astype(np.int64), b[f"{pre}_w"]
        if ((vid < 1) | (vid >= VOCAB_ROWS)).any():
            _fail(f"{pre}_vid outside 1..{VOCAB_ROWS - 1}")
        if not np.isfinite(w).all() or (w <= 0).any():
            _fail(f"{pre}_w must be finite and > 0")
    off = row_offsets(b)
    for i in range(n):
        _check_row(b, i, off, ok_kind)
    if runs:
        _check_runs(b)


def _check_cat_ranges(cat: np.ndarray, name: str) -> None:
    sizes = np.asarray([SCTX_TABLE_SIZES[s] for s in SCTX_SLOTS] + [c.size for c in X_CAT])
    if len(cat) and ((cat < 0) | (cat >= sizes[None, :])).any():
        _fail(f"{name}: categorical id outside its table")


def _sec_mask(secs: Iterable[int]) -> np.ndarray:
    m = np.zeros(N_SECTION, bool)
    m[list(secs)] = True
    return m


# `_check_row` 使用的查表数组（每行调用 np.isin 会消耗约三分之一的时间）。
_SUM_SECS: Final = np.asarray(SUMMARY_SECTIONS, np.int64)
_IS_SUM_SEC: Final = _sec_mask(SUMMARY_SECTIONS)
_IS_ACT_SEC: Final = _sec_mask(SCTX_ACT_SECTIONS)
_IS_OPT_SEC: Final = _sec_mask(OPTION_SECTIONS)
_KIND_SEC: Final = np.full(256, -1, np.int64)
for _k, _s in {**KIND_SECTION, **FILL_KIND_SECTION}.items():
    _KIND_SEC[_k] = _s
_DTYPE_KIND: Final = np.zeros((N_DTYPE, 256), bool)
for _d in DECISION_TYPES:
    _DTYPE_KIND[_d.id, list(dtype_kinds(_d.id))] = True
_IS_EXT_SEC: Final = _sec_mask(COMBAT_EXT_SECTIONS)
_EXT_RANK: Final = np.full(N_SECTION, -1, np.int64)
for _r, _s in enumerate(COMBAT_EXT_SECTIONS):
    _EXT_RANK[_s] = _r
_BODY_RANK: Final = np.full(N_SECTION, -1, np.int64)
for _r, _s in enumerate(OOC_BODY_SECTIONS):
    _BODY_RANK[_s] = _r


def _check_pool(
    tok: np.ndarray, vid: np.ndarray, owner_ok: np.ndarray, n_owner: int, where: str
) -> None:
    """行内局部池化检查：归属 Token 位于行内且合法，同一 Token 下无重复词表 ID。"""
    if (tok >= n_owner).any():
        _fail(f"{where}: pool entry owner outside the row")
    if not owner_ok[tok].all():
        _fail(f"{where}: pool entries belong to SUM_* tokens (PRIV: PRIV_RUN)")
    if len(np.unique(tok * VOCAB_ROWS + vid)) != len(tok):
        _fail(f"{where}: duplicate (token, id) pool entry")


def _check_row(
    b: Mapping[str, np.ndarray],
    i: int,
    off: Mapping[str, np.ndarray],
    ok_kind: frozenset[int],
) -> None:
    t0, t1 = int(off["tok"][i]), int(off["tok"][i + 1])
    m0, m1 = int(off["mem"][i]), int(off["mem"][i + 1])
    c0, c1 = int(off["cls"][i]), int(off["cls"][i + 1])
    nt, nm, nc = t1 - t0, m1 - m0, c1 - c0
    sec = b["sec"][t0:t1].astype(np.int64)
    flags = b["tok_flags"][t0:t1]
    cat = b["cat"][t0:t1]
    dtype = int(b["dtype"][i])
    combat = bool(b["is_combat"][i])
    where = f"row {i}"
    # 头部：RUNCTX、按序排列的 5 个 SUM_* Token，以及 1-2 个 BOSS Token。
    if sec[0] != SEC["RUNCTX"]:
        _fail(f"{where}: token 0 is not RUNCTX")
    if nt < 2 + N_SUMMARY_TOKENS or (sec[1 : 1 + N_SUMMARY_TOKENS] != _SUM_SECS).any():
        _fail(
            f"{where}: tokens 1-5 must be SUM_DRAW, SUM_DISCARD, SUM_EXHAUST, SUM_DECK, SUM_RELICS"
        )
    h = 1 + N_SUMMARY_TOKENS
    nb = 0
    while h + nb < nt and sec[h + nb] == SEC["BOSS"]:
        nb += 1
    if not 1 <= nb <= MAX_BOSS_TOKENS:
        _fail(f"{where}: {nb} BOSS tokens after the summaries (want 1-{MAX_BOSS_TOKENS})")
    body0 = h + nb
    # "run-history" 填充事件（第 4f 节）：位于 BOSS 之后的 3 个头部 Token（战斗与 OOC 行均有）。
    if (
        body0 + 3 <= nt
        and sec[body0] == SEC["HIST_CTX"]
        and sec[body0 + 1] == SEC["HIST_ENCOUNTERS"]
        and sec[body0 + 2] == SEC["HIST_EVENTS"]
    ):
        body0 += 3
    if np.isin(sec[body0:], RUN_HISTORY_SECTION_IDS).any():
        _fail(f"{where}: HIST_* tokens may appear only as a triple right after BOSS")
    # "route-relic" 填充事件（第 4g 节）：位于 BOSS / HIST_* 之后的 ROUTE_CTX（1 个）
    # 以及非 MAP 行上的 0..MAX_ROUTE_NEXT 个 ROUTE_NEXT Token。
    if body0 < nt and sec[body0] == SEC["ROUTE_CTX"]:
        body0 += 1
        n_rn = 0
        while body0 + n_rn < nt and sec[body0 + n_rn] == SEC["ROUTE_NEXT"]:
            n_rn += 1
        if n_rn > MAX_ROUTE_NEXT:
            _fail(f"{where}: more than {MAX_ROUTE_NEXT} ROUTE_NEXT tokens")
        if n_rn and dtype == DT["MAP"]:
            _fail(f"{where}: ROUTE_NEXT tokens must not appear on MAP rows")
        body0 += n_rn
    if np.isin(sec[body0:], ROUTE_RELIC_SECTION_IDS).any():
        _fail(f"{where}: ROUTE_* tokens may appear only right after BOSS / HIST_*")
    # "chars" 填充事件（第 4b 节）：战斗行的 ALLY 与 ORB Token 位于头部与 S_ctx 块之间；
    # 仅当设置了 X_CHAR（其余角色的对局或显式声明）时，行内才允许携带该事件的输入。
    n_ext = 0
    while combat and body0 + n_ext < nt and _IS_EXT_SEC[sec[body0 + n_ext]]:
        n_ext += 1
    ext = sec[body0 : body0 + n_ext]
    if (np.diff(_EXT_RANK[ext]) < 0).any():
        _fail(f"{where}: the ALLY, ORB, ARROW and MELODY tokens must come in that order")
    if int((ext == SEC["ALLY"]).sum()) > MAX_ALLY_TOKENS:
        _fail(f"{where}: more than {MAX_ALLY_TOKENS} ALLY tokens")
    if int((ext == SEC["ORB"]).sum()) > MAX_ORB_TOKENS:
        _fail(f"{where}: more than {MAX_ORB_TOKENS} ORB tokens")
    if int((ext == SEC["ARROW"]).sum()) > MAX_ARROW_TOKENS:
        _fail(f"{where}: more than {MAX_ARROW_TOKENS} ARROW tokens")
    if int((ext == SEC["MELODY"]).sum()) > 1:
        _fail(f"{where}: more than one MELODY token")
    if _IS_EXT_SEC[sec[body0 + n_ext :]].any():
        _fail(f"{where}: an ALLY, ORB, ARROW or MELODY token outside a combat row's head")
    if cat[0, XC["X_CHAR"]] == 0 and (
        n_ext or ((sec != SEC["HIST_CTX"]) & (b["cont"][t0:t1][:, XF["E_DOOMED"]] != 0)).any()
    ):
        _fail(f'{where}: "chars" inputs on a row without X_CHAR')
    body0 += n_ext
    if cat[0, XC["X_DTYPE"]] != dtype:
        _fail(f"{where}: RUNCTX X_DTYPE {int(cat[0, XC['X_DTYPE']])} != dtype {dtype}")
    if not combat and cat[0, XC["X_ID_AUX"]] != 0:
        _fail(f"{where}: RUNCTX X_ID_AUX (the fight's encounter) must be NONE out of combat")
    if dtype not in (DT["EVENT"], DT["NEOW"]) and cat[0, XC["X_ID_MAIN"]] != 0:
        _fail(f"{where}: RUNCTX X_ID_MAIN (the event) is set only on EVENT and NEOW rows")
    # 成员与等价类检查。
    mcls = b["mem_class"][m0:m1].astype(np.int64)
    mtok = b["mem_tok"][m0:m1].astype(np.int64)
    ctok = b["cls_tok"][c0:c1].astype(np.int64)
    ckind = b["cls_kind"][c0:c1].astype(np.int64)
    if (mcls >= nc).any() or len(np.unique(mcls)) != nc:
        _fail(f"{where}: member -> class map not onto 0..{nc - 1}")
    if (mtok >= nt).any() or (ctok >= nt).any():
        _fail(f"{where}: member or class token outside the row")
    _, first = np.unique(mcls, return_index=True)
    if (np.diff(first) <= 0).any():
        _fail(f"{where}: classes are not numbered by first occurrence")
    if (ctok != mtok[first]).any():
        _fail(f"{where}: a class token is not its first member's token")
    is_opt = np.zeros(nt, bool)
    is_opt[mtok] = True
    is_rep = np.zeros(nt, bool)
    is_rep[ctok] = True
    if not np.array_equal((flags & TF_OPTION) != 0, is_opt):
        _fail(f"{where}: TF_OPTION must mark exactly the member tokens")
    if not np.array_equal((flags & TF_REP) != 0, is_rep):
        _fail(f"{where}: TF_REP must mark exactly the class tokens")
    if not np.array_equal((flags & TF_HIDDEN) != 0, is_opt & ~is_rep):
        _fail(f"{where}: TF_HIDDEN must mark exactly the non-representative members")
    for k in np.unique(ckind):
        if int(k) not in ok_kind:
            _fail(f"{where}: action kind {int(k)} not allowed")
    if not _DTYPE_KIND[dtype, ckind].all():
        _fail(f"{where}: class kind not allowed for {DECISION_TYPES[dtype].name}")
    mkind = ckind[mcls]
    if (cat[mtok, XC["X_KIND"]] != mkind).any():
        _fail(f"{where}: X_KIND of a member token != its class kind")
    want_sec = _KIND_SEC[mkind]
    known = want_sec >= 0
    if (sec[mtok][known] != want_sec[known]).any():
        _fail(f"{where}: an option token is not in its kind's section (KIND_SECTION)")
    if not _IS_OPT_SEC[sec[mtok][~known]].all():
        _fail(f"{where}: an option token is not in an option section")
    # Token 流布局检查。
    lo, ns = int(b["sctx_lo"][i]), int(b["n_sctx"][i])
    in_sctx = sec < SCTX_N_SECTION
    if combat:
        if lo != body0 or lo + ns != nt or ns < 1 + nm:
            _fail(f"{where}: the S_ctx block must run from sctx_lo = {body0} to the row's end")
        if not in_sctx[lo:].all():
            _fail(f"{where}: a non-S_ctx section inside the S_ctx block")
        if sec[lo] != SEC["STATE"]:
            _fail(f"{where}: the S_ctx block does not start with STATE")
        acts = np.arange(nt - nm, nt)
        if not _IS_ACT_SEC[sec[acts]].all():
            _fail(f"{where}: the S_ctx block does not end with its {nm} action tokens")
        if _IS_ACT_SEC[sec[lo : nt - nm]].any():
            _fail(f"{where}: an S_ctx action token before the action block")
        if (mtok != acts).any():
            _fail(f"{where}: combat members are not the S_ctx action tokens in order")
        if not np.array_equal((flags & TF_TEACHER) != 0, np.arange(nt) >= lo):
            _fail(f"{where}: TF_TEACHER must mark exactly the S_ctx block")
    else:
        if ns != 0 or lo != 0:
            _fail(f"{where}: an out-of-combat row has an S_ctx block")
        if (flags & TF_TEACHER).any():
            _fail(f"{where}: out-of-combat tokens are never teacher tokens")
        if (ctok != np.arange(nt - nc, nt)).any():
            _fail(f"{where}: out-of-combat option tokens must be the last {nc}, in class order")
        if (mtok != ctok[mcls]).any():
            _fail(f"{where}: an out-of-combat member does not point at its class token")
        body = sec[body0 : nt - nc]
        rank = _BODY_RANK[body]
        if (rank < 0).any() or (np.diff(rank) < 0).any():
            _fail(
                f"{where}: out-of-combat body must be DECK, RELIC, POTION, OFFER, MAPNODE in order"
            )
        n_map = int((body == SEC["MAPNODE"]).sum())
        if n_map > MAX_MAPNODES or (n_map and dtype != DT["MAP"]):
            _fail(f"{where}: MAPNODE tokens only on MAP rows, at most {MAX_MAPNODES}")
    # 池化条目：TF_POOLED 精确标记 5 个 SUM_* Token 及可选的 HIST_ENCOUNTERS / HIST_EVENTS。
    is_sum = _IS_SUM_SEC[sec] | (sec == SEC["HIST_ENCOUNTERS"]) | (sec == SEC["HIST_EVENTS"])
    if not np.array_equal((flags & TF_POOLED) != 0, is_sum):
        _fail(
            f"{where}: TF_POOLED must mark exactly the SUM_* / HIST_ENCOUNTERS / HIST_EVENTS tokens"
        )
    p0, p1 = int(off["pool"][i]), int(off["pool"][i + 1])
    _check_pool(
        b["pool_tok"][p0:p1].astype(np.int64),
        b["pool_vid"][p0:p1].astype(np.int64),
        is_sum,
        nt,
        where,
    )
    v0, v1 = int(off["priv"][i]), int(off["priv"][i + 1])
    ps = b["psec"][v0:v1].astype(np.int64)
    for s, k in ((SEC["PRIV_DRAW"], PRIV_DRAW_K), (SEC["PRIV_ENEMY"], PRIV_ENEMY_K)):
        if int((ps == s).sum()) > k:
            _fail(f"{where}: more than {k} {SECTIONS[s]} tokens")
    if int((ps == SEC["PRIV_RUN"]).sum()) > PRIV_RUN_K:
        _fail(f"{where}: more than {PRIV_RUN_K} PRIV_RUN token")
    q0, q1 = int(off["ppool"][i]), int(off["ppool"][i + 1])
    _check_pool(
        b["ppool_tok"][q0:q1].astype(np.int64),
        b["ppool_vid"][q0:q1].astype(np.int64),
        ps == SEC["PRIV_RUN"],
        v1 - v0,
        f"{where} (PRIV)",
    )
    # teacher 概率分布检查。
    tp = b["tprob"][c0:c1]
    src = int(b["t_src"][i])
    if src == 0:
        if not np.isnan(tp).all():
            _fail(f"{where}: tprob must be NaN without a teacher")
    elif not np.isfinite(tp).all() or (tp < 0).any() or abs(float(tp.sum()) - 1.0) > 1e-4:
        _fail(f"{where}: tprob must be a distribution over the classes")
    if src == 1 and not combat:
        _fail(f"{where}: combat-teacher probs on an out-of-combat row")
    if src == 2 and combat:
        _fail(f"{where}: run-teacher probs on a combat row")


def _check_runs(b: Mapping[str, np.ndarray]) -> None:
    """校验单次迭代新采集表的逐局账目一致性（SCHEMA.md 第 9.1 节）。"""
    order = np.lexsort((b["t"], b["run_uid"]))
    uid = b["run_uid"][order]
    t = b["t"][order].astype(np.int64)
    closer = (b["bootstrap"] | b["done"])[order]
    cell = b["cell"][order]
    starts = np.flatnonzero(np.r_[True, uid[1:] != uid[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(uid)], strict=True):
        where = f"run {int(uid[s])}"
        tt = t[s:e]
        if (np.diff(tt) != 1).any():
            _fail(f"{where}: its rows' t are not distinct and contiguous")
        if (cell[s:e] != cell[s]).any():
            _fail(f"{where}: its rows carry different practice cells")
        if not closer[e - 1]:
            _fail(f"{where}: its last row is neither done nor a bootstrap row")
        if closer[s : e - 1].any():
            _fail(f"{where}: a done or bootstrap row before its last row")


def check_compact_lossless(cat: np.ndarray, cont: np.ndarray, sec: np.ndarray) -> None:
    """检查每个 Token 在所属 Section 活跃列之外是否全为缺省值（从而确保 S1b 紧凑布局无损），
    否则抛出异常。"""
    pad = np.asarray(list(SCTX_PAD) + [0] * len(X_CAT), np.int64)
    for s in np.unique(sec):
        live_cat, live_cont = SECTION_LIVE.get(int(s), ((), ()))
        rows = sec == s
        dead_cat = np.ones(N_CAT, bool)
        dead_cat[list(live_cat)] = False
        dead_cont = np.ones(N_CONT, bool)
        dead_cont[list(live_cont)] = False
        c = cat[rows][:, dead_cat].astype(np.int64)
        if (c != pad[dead_cat][None, :]).any():
            _fail(f"section {SECTIONS[int(s)]}: categorical value outside its live columns")
        if (cont[rows][:, dead_cont] != 0).any():
            _fail(f"section {SECTIONS[int(s)]}: continuous value outside its live columns")


def compact_token_bytes(section: int) -> int:
    """计算 `section` 的单个 Token 在紧凑布局下占用的字节数（int16 cat、
    float16 cont、int8 section、uint8 flags）。"""
    live_cat, live_cont = SECTION_LIVE[section]
    return 2 * len(live_cat) + 2 * len(live_cont) + 2


_W_CAT: Final = np.asarray([len(SECTION_LIVE.get(s, ((), ()))[0]) for s in range(N_SECTION)])
_W_CONT: Final = np.asarray([len(SECTION_LIVE.get(s, ((), ()))[1]) for s in range(N_SECTION)])
_ABSENT_CAT: Final = np.asarray(list(SCTX_PAD) + [0] * len(X_CAT), np.int16)


def to_compact(cat: np.ndarray, cont: np.ndarray, sec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """转换为紧凑布局：按 Token 顺序仅保留每个 Token 的活跃列。

    返回 `(ccat int16 [活跃类别列宽度之和], ccont float16 [...])`；
    `sec` 保持不变并决定每个 Token 的宽度。若稠密 Token 在紧凑布局下有信息丢失则抛出异常。
    """
    check_compact_lossless(cat, cont, sec)
    s64 = sec.astype(np.int64)
    wc, wf = _W_CAT[s64], _W_CONT[s64]
    oc = np.concatenate([[0], np.cumsum(wc)])[:-1]
    of = np.concatenate([[0], np.cumsum(wf)])[:-1]
    ccat = np.empty(int(wc.sum()), np.int16)
    ccont = np.empty(int(wf.sum()), np.float16)
    for sid in np.unique(s64):
        rows = np.flatnonzero(s64 == sid)
        lc, lf = SECTION_LIVE.get(int(sid), ((), ()))
        if lc:
            ccat[oc[rows][:, None] + np.arange(len(lc))] = cat[rows][:, list(lc)]
        if lf:
            ccont[of[rows][:, None] + np.arange(len(lf))] = cont[rows][:, list(lf)]
    return ccat, ccont


def from_compact(
    ccat: np.ndarray, ccont: np.ndarray, sec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """从紧凑布局还原稠密矩阵 `(cat, cont)`（`to_compact` 的逆操作）。"""
    s64 = sec.astype(np.int64)
    wc, wf = _W_CAT[s64], _W_CONT[s64]
    if int(wc.sum()) != len(ccat) or int(wf.sum()) != len(ccont):
        raise SchemaError("compact arrays do not match the sections' live widths")
    oc = np.concatenate([[0], np.cumsum(wc)])[:-1]
    of = np.concatenate([[0], np.cumsum(wf)])[:-1]
    cat = np.tile(_ABSENT_CAT, (len(sec), 1))
    cont = np.zeros((len(sec), N_CONT), np.float16)
    for sid in np.unique(s64):
        rows = np.flatnonzero(s64 == sid)
        lc, lf = SECTION_LIVE.get(int(sid), ((), ()))
        if lc:
            cat[np.ix_(rows, list(lc))] = ccat[oc[rows][:, None] + np.arange(len(lc))]
        if lf:
            cont[np.ix_(rows, list(lf))] = ccont[of[rows][:, None] + np.arange(len(lf))]
    return cat, cont


# 紧凑行（compact ROW）布局（#1550）：将 row batch 的四个稠密 Token 矩阵替换为
# 各自独立不规则轴上的紧凑数组（`to_compact`）。每行在这些轴上的条目数可由其
# Token 的 Section 唯一推导，因此不需要额外的计数字段（见 `compact_counts`）。
# 其余字段与 `ROW_FIELDS` 完全一致。
DENSE_TOKEN_FIELDS: Final = ("cat", "cont", "pcat", "pcont")
_COMPACT_OF: Final = {
    "cat": Field("ccat", "int16", "ccat", 0, "`cat`'s live columns (`to_compact`)"),
    "cont": Field("ccont", "float16", "ccont", 0, "`cont`'s live columns"),
    "pcat": Field("pccat", "int16", "pccat", 0, "`pcat`'s live columns"),
    "pcont": Field("pccont", "float16", "pccont", 0, "`pcont`'s live columns"),
}
COMPACT_ROW_FIELDS: Final[tuple[Field, ...]] = tuple(_COMPACT_OF.get(f.name, f) for f in ROW_FIELDS)
#: 紧凑轴 -> (对应的 Token 轴、Section 字段名、各 Section 宽度数组)。
COMPACT_AXES: Final[Mapping[str, tuple[str, str, np.ndarray]]] = {
    "ccat": ("tok", "sec", _W_CAT),
    "ccont": ("tok", "sec", _W_CONT),
    "pccat": ("priv", "psec", _W_CAT),
    "pccont": ("priv", "psec", _W_CONT),
}


def _live_table(k: int) -> np.ndarray:
    """构建 `[N_SECTION, widest]` 查表矩阵：每行为该 Section 的活跃列索引，右侧以 0 填充。"""
    w = max(1, int((_W_CAT if k == 0 else _W_CONT).max()))
    out = np.zeros((N_SECTION, w), np.int64)
    for s in range(N_SECTION):
        live = SECTION_LIVE.get(s, ((), ()))[k]
        out[s, : len(live)] = live
    return out


LIVE_CAT_TABLE: Final = _live_table(0)
LIVE_CONT_TABLE: Final = _live_table(1)


def is_compact(rb: Mapping[str, Any]) -> bool:
    """判断 `rb` 是否采用紧凑行批次布局（`COMPACT_ROW_FIELDS`）。"""
    return "ccont" in rb


def row_fields(rb: Mapping[str, Any]) -> tuple[Field, ...]:
    """返回 row batch `rb` 对应的字段列表：`COMPACT_ROW_FIELDS` 或 `ROW_FIELDS`。"""
    return COMPACT_ROW_FIELDS if "ccont" in rb else ROW_FIELDS


def compact_places(
    sec: np.ndarray, width: np.ndarray, live: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """按紧凑顺序返回每个紧凑条目对应的 `(token 索引, 稠密列索引)`：
    逐 Token 排列，同一 Token 内部按 `SECTION_LIVE` 顺序排列。"""
    s32 = np.asarray(sec, np.int32)
    w = width[s32]
    tok = np.repeat(np.arange(len(s32), dtype=np.int32), w)
    j = np.arange(len(tok), dtype=np.int32) - np.repeat(np.cumsum(w, dtype=np.int32) - w, w)
    return tok, live[s32[tok], j]


def _nonzero_f16(x: np.ndarray) -> int:
    """通过位运算统计 float16 数组 `x` 中非零元素的个数（-0.0 计为零）：
    直接用 numpy 统计 float16 非零值要慢约 20 倍。"""
    if x.dtype != np.float16:
        return int(np.count_nonzero(x))
    xc = x if x.flags.c_contiguous else np.ascontiguousarray(x)
    return int(np.count_nonzero(xc.view(np.uint16) & np.uint16(0x7FFF)))


def _compact_pair(
    cat: np.ndarray,
    cont: np.ndarray,
    sec: np.ndarray,
    what: str,
    *,
    verify: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """每个矩阵仅用一次 gather 实现 `to_compact`，并以非缺省值计数校验替代
    `check_compact_lossless`：压缩前后非缺省值数量必须完全一致。"""
    tok, col = compact_places(sec, _W_CAT, LIVE_CAT_TABLE)
    cat_c = cat if cat.flags.c_contiguous else np.ascontiguousarray(cat)
    ccat = cat_c.reshape(-1).take(tok * N_CAT + col)
    if verify and int((cat != _ABSENT_CAT[None, :]).sum()) != int((ccat != _ABSENT_CAT[col]).sum()):
        _fail(f"{what}: a categorical value outside its section's live columns")
    tok, col = compact_places(sec, _W_CONT, LIVE_CONT_TABLE)
    cont_c = cont if cont.flags.c_contiguous else np.ascontiguousarray(cont)
    ccont = cont_c.reshape(-1).take(tok * N_CONT + col)
    if verify and _nonzero_f16(cont) != _nonzero_f16(ccont):
        _fail(f"{what}: a continuous value outside its section's live columns")
    return ccat, ccont


def compact_rows(rb: Mapping[str, np.ndarray], *, verify: bool = True) -> dict[str, np.ndarray]:
    """将 row batch `rb` 转换为紧凑行布局（`COMPACT_ROW_FIELDS`）；若已是紧凑批次则
    原样返回副本。`verify=True` 时若有非活跃列信息丢失则抛出 `SchemaError`。"""
    if is_compact(rb):
        return dict(rb)
    out = {f.name: rb[f.name] for f in ROW_FIELDS if f.name not in DENSE_TOKEN_FIELDS}
    out["ccat"], out["ccont"] = _compact_pair(
        rb["cat"], rb["cont"], rb["sec"], "tokens", verify=verify
    )
    out["pccat"], out["pccont"] = _compact_pair(
        rb["pcat"], rb["pcont"], rb["psec"], "PRIV tokens", verify=verify
    )
    return {f.name: out[f.name] for f in COMPACT_ROW_FIELDS}


def _dense_pair(
    ccat: np.ndarray, ccont: np.ndarray, sec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    n = len(sec)
    cat = np.tile(_ABSENT_CAT, (n, 1))
    tok, col = compact_places(sec, _W_CAT, LIVE_CAT_TABLE)
    if len(tok) != len(ccat):
        raise SchemaError("compact arrays do not match the sections' live widths")
    cat.reshape(-1)[tok * N_CAT + col] = ccat
    cont = np.zeros((n, N_CONT), np.float16)
    tok, col = compact_places(sec, _W_CONT, LIVE_CONT_TABLE)
    if len(tok) != len(ccont):
        raise SchemaError("compact arrays do not match the sections' live widths")
    cont.reshape(-1)[tok * N_CONT + col] = ccont
    return cat, cont


def dense_rows(rb: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """将 row batch `rb` 还原为稠密布局（`ROW_FIELDS`），为 `compact_rows` 的逆操作；
    若已是稠密批次则原样返回。"""
    if not is_compact(rb):
        return {f.name: rb[f.name] for f in ROW_FIELDS}
    out = {f.name: rb[f.name] for f in ROW_FIELDS if f.name not in DENSE_TOKEN_FIELDS}
    out["cat"], out["cont"] = _dense_pair(rb["ccat"], rb["ccont"], rb["sec"])
    out["pcat"], out["pcont"] = _dense_pair(rb["pccat"], rb["pccont"], rb["psec"])
    return {f.name: out[f.name] for f in ROW_FIELDS}


def compact_counts(rb: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """根据各行 Token 的 Section，计算每行在每个紧凑轴上的条目数（int64 `[B]`）。"""
    out = {}
    for axis, (tok_axis, sec_name, width) in COMPACT_AXES.items():
        n = np.asarray(rb[_AXIS_COUNT[tok_axis]], np.int64)
        cum = np.concatenate([[0], np.cumsum(width[np.asarray(rb[sec_name], np.int64)])])
        ends = np.cumsum(n)
        out[axis] = cum[ends] - cum[ends - n]
    return out


def row_offsets(b: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """返回每个不规则轴的起始偏移数组（长度为 B + 1），以轴名为键。"""
    return {
        axis: np.concatenate([[0], np.cumsum(b[cnt].astype(np.int64))])
        for axis, cnt in _AXIS_COUNT.items()
    }


def teacher_slice(b: Mapping[str, np.ndarray], i: int) -> dict[str, Any]:
    """提取战斗行 `i` 的战斗 teacher 视角（X-C）：返回 S_ctx 块的
    `cat[:, :15]`、`cont[:, :122]`、`sec` 与 `n_act`，与 #1081 的
    `Encoder.encode()` 对同一决策生成的数组逐字节一致。"""
    if not b["is_combat"][i]:
        raise SchemaError(f"row {i} is not a combat row")
    t0 = int(row_offsets(b)["tok"][i]) + int(b["sctx_lo"][i])
    t1 = t0 + int(b["n_sctx"][i])
    return {
        "cat": b["cat"][t0:t1, :SCTX_N_CAT],
        "cont": b["cont"][t0:t1, :SCTX_N_CONT],
        "sec": b["sec"][t0:t1],
        "n_act": int(b["n_mem"][i]),
    }


def student_mask(b: Mapping[str, np.ndarray]) -> np.ndarray:
    """bool `[sum T]`：返回 student 注意力机制可见的 Token 掩码（排除 `TF_HIDDEN`）。"""
    return (b["tok_flags"] & TF_HIDDEN) == 0


# ═══════════════════════════════════════════════════════════════════════════
# 11. Env -> tokenizer 接口：定义策略路径允许读取的接口，以及仅限价值路径读取的接口。
#     WP1 的 AST 守卫会对照这些白名单检查所有调用点。
# ═══════════════════════════════════════════════════════════════════════════

# 策略路径允许读取的事件选项预览信息。`rm.event_option_infos()` 会在对局克隆体上
# 结算每个选项（sts2-content events/dispatch.rs 中的 `preview_option_effect`）。
# 在 e2e 环境的 `mode="agent"` 下，若选项给予遗物，该遗物会在克隆体上直接被获取，
# 导致随机滚出的遗物的拾取效果混入金币、生命值、最大生命值、药水与卡牌的变化量中，
# 且能再给予遗物的遗物还会改变遗物计数：这构成策略输入中的隐藏 RNG 泄漏
# （69 个事件 × 30 个种子，深度 <= 2：510 个可见选项组中有 12 个在不同种子下预览不同；
# 应用本过滤规则后降至 0 个；见 SCHEMA.md 第 2.7 节）。
EVENT_DELTA_FIELDS: Final = (
    "gold_delta",
    "hp_delta",
    "max_hp_delta",
    "relics_gained",
    "relics_lost",
    "potions_gained",
    "potions_lost",
    "cards_gained",
    "cards_lost",
)
# 当选项会获得遗物时归零的字段：随机遗物的拾取效果会落在这些字段中。
EVENT_RELIC_MASKED: Final = (
    "gold_delta",
    "hp_delta",
    "max_hp_delta",
    "potions_gained",
    "cards_gained",
)
# 每个变化量对应的 O_EV_* 列及其缩放分母（供 `event_delta_columns` 使用）。
EVENT_DELTA_COLUMNS: Final[tuple[tuple[str, str, float], ...]] = (
    ("O_EV_GOLD", "gold_delta", 100.0),
    ("O_EV_HP", "hp_delta", 20.0),
    ("O_EV_MAXHP", "max_hp_delta", 10.0),
    ("O_EV_RELICS_GAIN", "relics_gained", 1.0),
    ("O_EV_POTIONS_GAIN", "potions_gained", 3.0),
    ("O_EV_CARDS_GAIN", "cards_gained", 3.0),
    ("O_EV_CARDS_LOSE", "cards_lost", 3.0),
    ("O_EV_RELICS_LOSE", "relics_lost", 3.0),
    ("O_EV_POTIONS_LOSE", "potions_lost", 3.0),
)


def honest_event_deltas(info: Mapping[str, Any]) -> dict[str, int] | None:
    """提取单个 `event_option_infos()` 条目中策略路径允许读取的预览变化量。

    当该选项无预览信息时返回 None。若选项会获得遗物，则仅保留 `relics_gained` = 1
    以及损失类变化量：金币、生命值、最大生命值、药水与卡牌的获得量一律置 0，
    因为它们在预览克隆体中包含了随机滚出遗物的拾取效果。该函数满足幂等性，重复调用无害。
    """
    if any(info.get(k) is None for k in EVENT_DELTA_FIELDS[:3]):
        return None
    d = {k: int(info.get(k) or 0) for k in EVENT_DELTA_FIELDS}
    if d["relics_gained"] > 0:
        for k in EVENT_RELIC_MASKED:
            d[k] = 0
        d["relics_gained"] = 1
    return d


def honest_event_option(info: Mapping[str, Any]) -> dict[str, Any]:
    """返回将 `info` 中的预览变化量替换为 `honest_event_deltas(info)` 后的字典
    （若该选项无预览信息则移除变化量键）；其余字段保持不变。"""
    out = {k: v for k, v in info.items() if k not in EVENT_DELTA_FIELDS}
    d = honest_event_deltas(info)
    if d is not None:
        out.update(d)
    return out


def honest_event_options(infos: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """返回策略路径允许读取的 `rm.event_option_infos()` 列表（见 `POLICY_FILTERS`）。"""
    return [honest_event_option(o) for o in infos or ()]


def event_delta_columns(info: Mapping[str, Any]) -> dict[str, float]:
    """根据 `honest_event_deltas(info)` 计算单个事件选项 Token 的 O_EV_* 列值
    （列名 -> 数值）；无预览信息时全部返回 0。"""
    d = honest_event_deltas(info) or {}
    return {col: float(d.get(key, 0)) / scale for col, key, scale in EVENT_DELTA_COLUMNS}


# `PpoRunEnv.observe()` 中策略路径绝不可读取的字段：对局随机种子。
OBS_HIDDEN_FIELDS: Final = ("seed",)


def honest_obs(obs: Mapping[str, Any]) -> dict[str, Any]:
    """返回策略 tokenizer 允许读取的 `EnvDecision.obs`：剔除 `OBS_HIDDEN_FIELDS`，
    并对 `event_options` 应用 `honest_event_options` 过滤。
    run teacher 仍继续读取原始 `obs`（SCHEMA.md 第 12 节）。"""
    out = {k: v for k, v in obs.items() if k not in OBS_HIDDEN_FIELDS}
    if out.get("event_options") is not None:
        out["event_options"] = honest_event_options(out["event_options"])
    return out


# 策略 tokenizer 允许调用的引擎接口白名单。战斗内只读取 belief view
# `bv = cs.belief_view(0)`；仅为了获取玩家收到的合法动作（`legal_actions`、
# `pending_choice`，并由 `snapshot.obs_actions` 重映射到 `bv` 索引空间）才访问真实状态 `cs`。
# 战斗外仅读取 `honest_obs(d.obs)` 以及对局门面（`PolicySource.run()`），该门面只暴露
# 下方列出的 `rm.*` 成员，并对 `POLICY_FILTERS` 中的每次读取自动应用过滤器。
POLICY_CALLS: Final = frozenset(
    {
        "cs.belief_view",
        "cs.legal_actions",
        "cs.pending_choice",
        "bv.pending_choice",
        "bv.card_damage_preview",
        "bv.card_block_preview",
        "bv.clone",  # choose_outcome_key：执行选择动作后的 bv 克隆体
        "bv.apply",
        "honest_snapshot(bv)",
        "state_to_dict(bv)",
        "rollout_features(bv)",  # 在 4,871 个实测决策上与 rollout_features(cs) 完全相等
        # WP-ENG-1 读取器（feat/e2e-getters）：在已承载这些信息的 bv 上调用
        "bv.telegraph",
        "bv.peek_intents",  # 绝不读取某一步的 `move_id`：属于隐藏行动状态（PRIV_ENEMY）
        "bv.encounter_id",  # 本场战斗的遭遇 ID；仅限战斗行
        "honest_obs(obs)",
        "rm.master_deck_detailed",
        "rm.master_deck_enchantments",
        "rm.relics",
        "rm.potions",
        "rm.max_potion_slots",
        "rm.gold",
        "rm.current_hp",
        "rm.max_hp",
        "rm.ascension_level",
        "rm.full_map",  # 仅限当前幕（act）的地图
        "rm.map_coord",
        "rm.current_room",
        "rm.current_event_name",
        "rm.event_option_infos",  # 经由 POLICY_FILTERS：honest_event_options 过滤
        "rm.materialize_event",
        "rm.rest_site_options",
        "rm.card_reward_bundles",
        "rm.card_grant_options",
        "rm.pending_card_grant_min",
        "rm.pending_enchantment",
        "rm.pending_potion_swap",
        "rm.shop_inventory",
        "rm.available_actions",
        "rm.act_index",
        "rm.act_floor",
        "rm.total_floor",
    }
)
# 原始返回值携带隐藏信息的策略读取接口：策略门面会返回过滤后的结果而非原始值。
POLICY_FILTERS: Final[Mapping[str, Callable[[Any], Any]]] = {
    "rm.event_option_infos": honest_event_options,
}
# 仅限价值路径调用的接口（PRIV）。绝不可从任何策略输入路径触达；
# F7 测试会对它们读取的数据做置换，并要求策略 logits 保持逐比特一致。
PRIV_CALLS: Final = frozenset(
    {
        "state_to_dict(cs)",
        "rollout_features(cs)",
        "cs.get_state",
        "cs.sample_world",
        "cs.true_draw_top",  # WP-ENG-1：真实的抽牌堆顶 k 张牌（PRIV_DRAW）
        "cs.peek_intents:move_id",  # WP-ENG-1：敌人真实的后续行动（PRIV_ENEMY）
        "rm.generated_rooms",  # 当前幕及后续幕的房间队列（PRIV_RUN）
        "rm.act_map_for",  # 后续幕的地图；首发时不读取（SCHEMA.md 第 12 节）
    }
)


@runtime_checkable
class PolicySource(Protocol):
    """环境为单次决策向策略 tokenizer 提供的输入源。"""

    def belief(self) -> Any: ...  # 战斗内为 cs.belief_view(0)，战斗外为 None
    def legal(self) -> list[dict[str, Any]]: ...
    def run(
        self,
    ) -> Any: ...  # 只读 RunManager 门面：仅暴露 POLICY_CALLS 中的 rm.* 并应用 POLICY_FILTERS


@runtime_checkable
class PrivSource(Protocol):
    """环境向价值路径提供的特权输入源；绝不会传递给策略 tokenizer。

    `act_rooms()` 返回当前幕的 `rm.generated_rooms()` 记录本身（含 `normal`、
    `elite`、`events_shuffled`、`boss`、`second_boss` 字段的映射），超过最后一幕时
    返回 `{}`；`future()` 返回后续各幕的记录列表。PRIV_RUN 统计当前记录中的房间队列，
    并读取后续记录中的 Boss（第 2.10 节）。
    """

    def true_state(self) -> Any: ...
    def act_rooms(self) -> Mapping[str, Any]: ...
    def future(self) -> Sequence[Mapping[str, Any]]: ...


# ═══════════════════════════════════════════════════════════════════════════
# 11b. 环境决策对象（EnvDecision）：环境（WP2）为每次存储决策产出的数据结构，
#      供 tokenizer（WP3b）与 actor 读取。仅在进程内流转（从不持久化），
#      因此不纳入 `schema_sha256`。
# ═══════════════════════════════════════════════════════════════════════════

# 带有进行中多选状态的决策类型（对应 RUNCTX 的 `R_SEL_*`）。
SELECTION_DTYPES: Final = frozenset({DT["COMBAT_CHOICE"], DT["CARD_GRANT"]})
# 可立即结束当前多选状态的动作类型（对应 `Selection.can_skip`）。
_SELECTION_END_KINDS: Final = frozenset({AK["CHOOSE_DONE"], AK["GRANT_CONFIRM"]})
# 每种活跃或预留的战斗外动作类型允许对应的原始环境动作名称集合。
_OOC_RAW: Final[Mapping[int, frozenset[str]]] = {
    **{AK[k]: frozenset({a}) for a, k in _OOC_SIMPLE.items()},
    AK["PICK_CARD_REWARD"]: frozenset({"pick_card_reward"}),
    AK["SKIP_CARD_REWARD"]: frozenset({"pick_card_reward"}),
    AK["PICK_CARD_BUNDLE"]: frozenset({"pick_card_reward"}),
    AK["POTION_SWAP_DISCARD"]: frozenset({"potion_swap"}),
    AK["POTION_SWAP_DECLINE"]: frozenset({"potion_swap"}),
    AK["GRANT_DECK_CARD"]: frozenset({"grant_deck_card"}),
    AK["GRANT_CONFIRM"]: frozenset({"grant_deck_card"}),
    # 奖励界面（第 4d 节）。
    **{
        k: frozenset({"take_reward" if kind_name(k).startswith("TAKE_") else "skip_reward"})
        for k in REWARD_SCREEN_KINDS - {AK["PROCEED_REWARDS"]}
    },
    AK["PROCEED_REWARDS"]: frozenset({"proceed_rewards"}),
    AK["COLLECT_TREASURE"]: frozenset({"collect_treasure", "take_reward"}),
    AK["SKIP_TREASURE"]: frozenset({"skip_reward", "proceed_rewards"}),
}


@dataclass(frozen=True)
class Selection:
    """进行中的多选状态：对应 RUNCTX 的 `R_SEL_MIN/MAX/PICKED/CAN_SKIP`。

    仅在 `SELECTION_DTYPES` 上设置；其余所有决策均携带默认值。

    * COMBAT_CHOICE：`min`/`max` 来自 `bv.pending_choice()` 的 `min_select` /
      `max_select`。`picked` 等于 `len(pending_choice()["cards"])` 减去当前提供的
      CHOOSE 选项数：引擎会将 `max_select > 1` 的选择拆分为对每个未选选项的单步
      增量选取，并在每步后重新打开同一个选择（sts2-core lib.rs:14385-14436）；
      其内部的 `picked` 列表未直接暴露在接口上。
    * CARD_GRANT：`min` 为 `rm.pending_card_grant_min`（属性：仍需选取的张数），
      `max` 为提供的备选卡牌数（`len(card_grant_options())`），
      `picked` 为自赐牌界面打开以来环境已执行的选取次数。
    * `can_skip`：当前是否提供了 CHOOSE_DONE 或 GRANT_CONFIRM 选项，即选择能否
      立即结束。（在尚需选牌的选择界面中，它不同于 `pending_choice()["can_skip"]`：
      一旦选满 `min_select` 张，引擎同样会提供 FINALIZE 选项。）
    """

    min: int = 0
    max: int = 0
    picked: int = 0
    can_skip: bool = False


NO_SELECTION: Final = Selection()


@dataclass
class EnvDecision:
    """环境产出的单次存储决策（SCHEMA.md 第 8 节）。

    成员（members）为按环境顺序排列的合法动作：战斗外为 `PpoRunEnv` 的
    `Decision.actions`（经 `mask_rejectable` 处理）；战斗内为经 `snapshot.obs_actions`
    重映射到 belief view 的 `cs.legal_actions()`。`kinds` 保存每个成员对应的动作类型
    （`classify_combat` / `classify_ooc`），`keys` 保存每个成员的去重键
    （`combat_class_keys` / `ooc_class_keys`），`member_class` 与 `rep` 则由
    `merge_classes(keys)` 生成。actor 选择等价类 `c` 时，实际向环境执行
    `actions[rep[c]]`（`member_action`）。

    `policy` 是策略 tokenizer 允许读取的全部来源；`priv`（价值路径关闭时为 None）
    仅供价值路径使用，绝不传递给策略 tokenizer。`obs` 与 `metrics` 分别为
    `PpoRunEnv.observe()` 和 `metrics_snapshot()`：在战斗外必填（作为 run teacher 的
    `featurize_row` 与 `ooc_payloads` 的输入），在战斗内为 None。策略 tokenizer
    仅能通过 `honest_obs(obs)` 读取 `obs`。
    """

    run_uid: int
    t: int  # 行数据中的 `t`：该存储决策在其所属对局或练习片段中的序号
    dtype: int
    actions: Sequence[Mapping[str, Any]]
    kinds: np.ndarray  # uint8 [M]
    keys: Sequence[str]  # [M]
    member_class: np.ndarray  # uint16 [M]
    rep: np.ndarray  # uint16 [C]
    policy: PolicySource
    priv: PrivSource | None = None
    sel: Selection = NO_SELECTION
    event_name: str | None = None  # EVENT 与 NEOW 决策上的 rm.current_event_name()
    obs: Mapping[str, Any] | None = None
    metrics: Mapping[str, Any] | None = None
    cell: int = CELL_NONE
    fight_turn: int = 0  # 战斗内：本场战斗的回合数（从 1 开始）；战斗外为 0
    fight_decision: int = 0  # 战斗内：本场战斗中在此之前已存储的决策数

    @property
    def is_combat(self) -> bool:
        return self.dtype in COMBAT_DTYPES

    @property
    def head(self) -> int:
        return DECISION_TYPES[self.dtype].head

    @property
    def n_members(self) -> int:
        return len(self.actions)

    @property
    def n_classes(self) -> int:
        return len(self.rep)

    def class_kinds(self) -> np.ndarray:
        """uint8 `[C]`：返回每个等价类的动作类型（即行数据中的 `cls_kind`）。"""
        return np.asarray(self.kinds, np.uint8)[np.asarray(self.rep, np.intp)]

    def member_action(self, c: int) -> Mapping[str, Any]:
        """返回对应等价类 `c` 的环境动作：即其代表成员。"""
        return self.actions[int(self.rep[c])]


def make_decision(
    *,
    run_uid: int,
    t: int,
    dtype: int,
    actions: Sequence[Mapping[str, Any]],
    kinds: Sequence[int],
    keys: Sequence[str],
    policy: PolicySource,
    **kw: Any,
) -> EnvDecision:
    """根据 `merge_classes(keys)` 计算 `member_class` 与 `rep` 并构造 `EnvDecision`。"""
    cls, rep = merge_classes(keys)
    return EnvDecision(
        run_uid=run_uid,
        t=t,
        dtype=dtype,
        actions=list(actions),
        kinds=np.asarray(kinds, np.uint8),
        keys=list(keys),
        member_class=cls,
        rep=rep,
        policy=policy,
        **kw,
    )


def validate_decision(d: EnvDecision, *, allow_reserved: bool = False) -> None:
    """校验 `d` 是否为格式完好的存储决策，否则抛出 `SchemaError`。

    检查内容包括：决策类型（必须为活跃类型，或在 `allow_reserved=True` 时允许预留类型）；
    每个成员对应一个动作类型且均被该决策类型允许；每个成员的原始动作名称与其动作类型匹配；
    等价类映射（严格等于 `merge_classes(keys)`：按首次出现编号、代表元为首个成员、
    同一等价类不混杂不同动作类型）；成员数与等价类数上限（2 <= classes <= MAX_OPTIONS）；
    多选状态规范；事件名称；`obs`/`metrics` 的存在性；练习单元；对局与战斗步数上限；
    以及策略输入源不得暴露任何 PRIV 访问接口。
    """
    if not 0 < d.dtype < N_DTYPE:
        _fail(f"dtype {d.dtype} outside 1..{N_DTYPE - 1}")
    dt = DECISION_TYPES[d.dtype]
    reward = d.dtype in REWARD_SCREEN_DTYPES and reward_screen_declared()  # 第 4d 节
    if dt.status == "spare" or (dt.status != "live" and not allow_reserved and not reward):
        _fail(f"decision type {dt.name} is {dt.status}")
    m = len(d.actions)
    if not 1 <= m <= MAX_MEMBERS:
        _fail(f"{m} members outside 1..{MAX_MEMBERS}")
    kinds = np.asarray(d.kinds)
    if kinds.dtype != np.uint8 or kinds.shape != (m,):
        _fail(f"kinds must be uint8 [{m}], got {kinds.dtype} {kinds.shape}")
    if len(d.keys) != m:
        _fail(f"{len(d.keys)} keys for {m} members")
    check_kinds(d.dtype, kinds.tolist())
    for a, k in zip(d.actions, kinds.tolist(), strict=True):
        if d.is_combat:
            if combat_action_kind(a) != k:
                _fail(f"combat action {a!r} is not kind {ACTION_KINDS[k].name}")
        elif k in _OOC_RAW:
            if a.get("action") not in _OOC_RAW[k]:
                _fail(f"action {a.get('action')!r} cannot be kind {kind_name(k)}")
        elif ACTION_KINDS[k].status == "live":
            _fail(f"no raw action names for live kind {ACTION_KINDS[k].name}")
    cls, rep = merge_classes(d.keys)
    got_cls, got_rep = np.asarray(d.member_class), np.asarray(d.rep)
    if got_cls.dtype != np.uint16 or got_rep.dtype != np.uint16:
        _fail("member_class and rep must be uint16")
    if not (np.array_equal(got_cls, cls) and np.array_equal(got_rep, rep)):
        _fail("member_class / rep differ from merge_classes(keys)")
    if not 2 <= len(rep) <= MAX_OPTIONS:
        _fail(f"{len(rep)} merged classes outside 2..{MAX_OPTIONS}")
    if (kinds != kinds[rep.astype(np.intp)][cls.astype(np.intp)]).any():
        _fail("a merged class mixes action kinds")
    _check_selection(d, kinds)
    if (d.dtype in (DT["EVENT"], DT["NEOW"])) != bool(d.event_name):
        _fail(f"event_name {d.event_name!r} on a {dt.name} decision")
    if (d.dtype == DT["NEOW"]) != (d.event_name == "Neow"):
        _fail(f"event {d.event_name!r} on a {dt.name} decision")
    if d.is_combat != (d.obs is None) or d.is_combat != (d.metrics is None):
        _fail("obs and metrics are required out of combat and None in combat")
    if d.cell != CELL_NONE and not 0 <= d.cell < len(CELLS):
        _fail(f"practice cell {d.cell}")
    if not 0 <= d.t < MAX_RUN_DECISIONS:
        _fail(f"t {d.t} outside the run cap {MAX_RUN_DECISIONS}")
    if d.is_combat:
        if not 1 <= d.fight_turn <= MAX_FIGHT_TURNS:
            _fail(f"fight_turn {d.fight_turn} outside 1..{MAX_FIGHT_TURNS}")
        if not 0 <= d.fight_decision < MAX_FIGHT_DECISIONS:
            _fail(f"fight_decision {d.fight_decision} outside the fight cap")
    elif d.fight_turn or d.fight_decision:
        _fail("fight counters must be 0 out of combat")
    if not isinstance(d.policy, PolicySource):
        _fail("policy is not a PolicySource")
    if isinstance(d.policy, PrivSource):
        _fail("the policy source exposes PRIV accessors")
    if d.priv is not None and not isinstance(d.priv, PrivSource):
        _fail("priv is not a PrivSource")


def _check_selection(d: EnvDecision, kinds: np.ndarray) -> None:
    s = d.sel
    if d.dtype not in SELECTION_DTYPES:
        if s != NO_SELECTION:
            _fail(f"a selection on a {DECISION_TYPES[d.dtype].name} decision")
        return
    if not 0 <= s.min <= s.max or s.picked < 0:
        _fail(f"selection {s}")
    ends = bool(_SELECTION_END_KINDS & set(kinds.tolist()))
    if s.can_skip != ends:
        _fail(f"selection can_skip={s.can_skip}, end option offered={ends}")
    if d.dtype == DT["CARD_GRANT"]:
        n_cards = int((kinds == AK["GRANT_DECK_CARD"]).sum())
        if s.max != n_cards:
            _fail(f"grant selection max {s.max} != {n_cards} offered cards")


@runtime_checkable
class Tokenizer(Protocol):
    """WP3b 的 tokenizer 协议，由环境与 actor 共同驱动。

    每场战斗开始时调用 `reset_fight()`（重置 `IntentLog`）；在**每一个**战斗步骤
    执行动作前（包括单选项与自动推进的步骤）调用 `observe()`（对应 #1081 的
    `Encoder.observe`），以确保意图历史完整；对每次存储决策调用 `encode()`；
    仅在价值路径上调用 `encode_priv()`。两者均按 `ROW_FIELDS` 的字段名返回该行的数组
    （`cat`、`cont`、`sec`、`tok_flags`、`mem_tok`、`mem_class`、`cls_tok`、`cls_kind`、
    `pool_*`、`sctx_lo`、`n_sctx`；以及 `pcat`、`pcont`、`psec`、`ppool_*`）。
    `encode()` 仅读取 `d.policy` 与 `honest_obs(d.obs)`，并使用 `event_delta_columns`
    填充 O_EV_* 列。
    """

    def reset_fight(self) -> None: ...
    def observe(self, policy: PolicySource) -> None: ...
    def encode(self, d: EnvDecision) -> Mapping[str, Any]: ...
    def encode_priv(self, d: EnvDecision) -> Mapping[str, Any]: ...


# ═══════════════════════════════════════════════════════════════════════════
# 12. 印记（Stamps）。
# ═══════════════════════════════════════════════════════════════════════════

STAMP_KEYS: Final = (
    "schema_sha256",
    "vocab_sha256",
    "prior_sha256",
    "filled",
    "teacher",
    "game_version",
    "wheel",
    "source_digest",
)


def _json_sha256(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def teacher_stamp(
    *,
    ckpt_sha256: str,
    rare: Mapping[str, Sequence[int]] | None,
    sctx_vocab: Mapping[str, int],
) -> dict[str, str]:
    """构造战斗 teacher 的印记（stamp）：包含其 checkpoint 文件、RareMap 与
    S_ctx 表尺寸。行数据中的 S_ctx 内容槽位通过该 RareMap 映射存储（第 3.1 节），
    因此行数据与 teacher 仅在两者印记一致时才匹配。

    参数:
        ckpt_sha256: teacher checkpoint 文件的 sha256 哈希。
        rare: `RareMap.to_json()` 给出的 checkpoint RareMap（`ck["rare"]`：
            按内容槽位记录每个表 ID 映射到的行索引），无则为 None。
        sctx_vocab: checkpoint 的 S_ctx 表尺寸（`ck["vocab"]`）。
    """
    return {
        "ckpt_sha256": str(ckpt_sha256),
        "rare_sha256": _json_sha256(
            None if rare is None else {str(k): [int(x) for x in v] for k, v in rare.items()}
        ),
        "sctx_vocab_sha256": _json_sha256({k: int(v) for k, v in sctx_vocab.items()}),
    }


def schema_spec() -> dict[str, Any]:
    """将 Schema 哈希覆盖的全部定义以纯 JSON 可序列化数据结构返回。"""
    return {
        "name": SCHEMA_NAME,
        "revision": SCHEMA_REVISION,
        "game_version": GAME_VERSION,
        "sctx": {
            "sections": list(SCTX_SECTIONS),
            "slots": list(SCTX_SLOTS),
            "content_slots": list(SCTX_CONTENT_SLOTS),
            "student_slots": list(SCTX_STUDENT_SLOTS),
            "table_sizes": dict(SCTX_TABLE_SIZES),
            "intent_kinds": list(SCTX_INTENT_KINDS),
            "cont": [list(c) for c in SCTX_CONT],
        },
        "sections": list(SECTIONS),
        "priv_sections": sorted(PRIV_SECTIONS),
        "x_cat": [[c.name, c.size, c.transform, c.status] for c in X_CAT],
        "x_cont": [[c.name, c.transform, c.status] for c in X_CONT],
        "section_live": {
            SECTIONS[s]: [list(c), list(f)] for s, (c, f) in _SECTION_LIVE_BASE.items()
        },
        "prior_columns": list(PRIOR_COLUMNS),
        "room_types": list(ROOM_TYPES),
        "action_kinds": [[k.id, k.name, k.status] for k in ACTION_KINDS],
        "decision_types": [
            [d.id, d.name, d.status, d.head, sorted(d.kinds)] for d in DECISION_TYPES
        ],
        "caps": {
            "buckets": list(TOKEN_BUCKETS),
            "max_tokens": MAX_TOKENS,
            "max_options": MAX_OPTIONS,
            "max_members": MAX_MEMBERS,
            "fight_turns": MAX_FIGHT_TURNS,
            "fight_decisions": MAX_FIGHT_DECISIONS,
            "run_decisions": MAX_RUN_DECISIONS,
            "mapnodes": MAX_MAPNODES,
            "boss_tokens": MAX_BOSS_TOKENS,
            "summary_tokens": N_SUMMARY_TOKENS,
            "priv": MAX_PRIV,
            "priv_draw_k": PRIV_DRAW_K,
            "priv_enemy_k": PRIV_ENEMY_K,
            "priv_run_k": PRIV_RUN_K,
            "pool": MAX_POOL,
            "vocab_rows": VOCAB_ROWS,
            "n_section": N_SECTION,
            "n_action_kind": N_ACTION_KIND,
            "n_dtype": N_DTYPE,
            "n_prior": N_PRIOR,
        },
        "cells": list(CELLS),
        "actors": list(ACTORS),
        "token_flags": {
            "OPTION": TF_OPTION,
            "REP": TF_REP,
            "HIDDEN": TF_HIDDEN,
            "TEACHER": TF_TEACHER,
            "POOLED": TF_POOLED,
        },
        "row_fields": [[f.name, f.dtype, f.axis, f.width] for f in ROW_FIELDS],
        "kind_section": {
            ACTION_KINDS[k].name: SECTIONS[s] for k, s in sorted(KIND_SECTION.items())
        },
        "ooc_body_sections": [SECTIONS[s] for s in OOC_BODY_SECTIONS],
        "event_preview": {
            "fields": list(EVENT_DELTA_FIELDS),
            "relic_masked": list(EVENT_RELIC_MASKED),
            "columns": [list(c) for c in EVENT_DELTA_COLUMNS],
        },
        "obs_hidden_fields": list(OBS_HIDDEN_FIELDS),
        "policy_calls": sorted(POLICY_CALLS),
        "policy_filters": {k: f.__name__ for k, f in sorted(POLICY_FILTERS.items())},
        "priv_calls": sorted(PRIV_CALLS),
        "stamp_keys": list(STAMP_KEYS),
    }


def schema_sha256() -> str:
    """计算 `schema_spec()` 规范化 JSON 的 SHA-256 哈希。"""
    return _json_sha256(schema_spec())


def stamps(
    *,
    vocab_sha256: str,
    prior_sha256: str | None = None,
    filled: Sequence[str] = (),
    teacher: Mapping[str, str] | None = None,
    wheel: str | None = None,
    source_digest: str | None = None,
) -> dict[str, Any]:
    """构造所有 cfg、checkpoint、stats 文件、eval 行与 row batch 均携带的印记字典。
    凡涉及战斗 teacher 或经其 RareMap 映射的行数据时，`teacher` 设为
    `teacher_stamp(...)`，否则为 None。`prior_sha256` 仅当且仅当 `filled` 包含
    "content-prior" 时为填充先验的哈希（`content_prior.sha256()`）：声明填充却缺少先验，
    或提供先验却未声明该填充事件，均会抛出 `SchemaError`。"""
    bad = sorted(set(filled) - set(FILL_EVENTS))
    if bad:
        raise SchemaError(f"unknown fill events {bad}")
    if ("content-prior" in filled) != (prior_sha256 is not None):
        raise SchemaError(
            f"filled {sorted(filled)} with prior_sha256 {prior_sha256!r}: the "
            '"content-prior" event and the prior\'s sha256 come together'
        )
    return {
        "schema_sha256": schema_sha256(),
        "vocab_sha256": vocab_sha256,
        "prior_sha256": prior_sha256,
        "filled": sorted(filled),
        "teacher": None if teacher is None else dict(teacher),
        "game_version": GAME_VERSION,
        "wheel": wheel,
        "source_digest": source_digest,
    }


def check_stamps(
    have: Mapping[str, Any], want: Mapping[str, Any], *, restart: bool = False
) -> None:
    """校验产物的印记（`have`）是否与当前进程（`want`）兼容，否则抛出异常。

    恒定要求：Schema、词表与游戏版本必须一致；当双方均指定了 teacher 时，
    teacher 印记也必须一致。默认情况下填充状态必须完全一致：相同的 `filled` 事件集与
    `prior_sha256`。当 `restart=True`（重启加载 `have`，遵循第 2.12 节恒等规则）时，
    允许 `want` 追加新的填充事件与内容先验：`have` 的事件集须为 `want` 的子集，且
    `have` 的 `prior_sha256` 须等于 `want` 或为 None。已经读取过已填充列的 checkpoint
    绝不允许由将这些列置零的进程提供服务。
    """
    for k in ("schema_sha256", "vocab_sha256", "game_version"):
        if have.get(k) != want.get(k):
            raise SchemaError(f"stamp {k}: {have.get(k)!r} != {want.get(k)!r}")
    th, tw = have.get("teacher"), want.get("teacher")
    if th is not None and tw is not None and dict(th) != dict(tw):
        raise SchemaError(f"stamp teacher: {th!r} != {tw!r}")
    fh, fw = set(have.get("filled") or ()), set(want.get("filled") or ())
    ph, pw = have.get("prior_sha256"), want.get("prior_sha256")
    if restart:
        if not fh <= fw:
            raise SchemaError(f"stamp filled: {sorted(fh - fw)} filled before, not now")
        if ph is not None and ph != pw:
            raise SchemaError(f"stamp prior_sha256: {ph!r} != {pw!r}")
    else:
        if fh != fw:
            raise SchemaError(f"stamp filled: {sorted(fh)} != {sorted(fw)}")
        if ph != pw:
            raise SchemaError(f"stamp prior_sha256: {ph!r} != {pw!r}")
