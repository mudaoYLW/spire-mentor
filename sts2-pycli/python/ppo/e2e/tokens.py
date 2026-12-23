"""端到端（e2e）Tokenizer：每次决策生成一行符合 SCHEMA.md 规范的数据，同时覆盖战斗内与战斗外（WP3b）。

`encode(d)` 将单条已存储决策（`ppo.e2e.env.E2EDecision` 或任意具备其字段的对象；`decision_from_state` 可从录制状态构造该对象）编码为一个 `Tok`，即行批次（`contracts.ROW_FIELDS`）中单行的 Token 数组，布局遵循 `docs/experiments/2026-11-03-ironclad-e2e-v111/SCHEMA.md` 的定义：

* Token 0 为 `RUNCTX`（状态 Token），Token 1-5 为汇总 Token（抽牌堆、弃牌堆、消耗堆、牌组、遗物，各自拥有对应的 pool 条目），随后是 1 个或 2 个 `BOSS` Token（`full_map()["boss"]`、`["second_boss"]`）；
* 战斗行紧接着包含 #1081 的 S_ctx 区块，逐比特一致：即 `combat_ctx.tokens.tokens(snapshot, obs_actions, rollout_features(bv), "S_ctx")` 构建的 Token，其 15 个类别槽位（categorical slots）与 `combat_ppo.encode.Encoder.encode` 完全一致地经过战斗 teacher 的 `RareMap`，其 122 个连续列饱和截断为 float16（`teacher_slice` 与 `Encoder.encode` 的数组按字节完全一致，X-C）。Tokenizer 仅在末尾追加扩展列：内容 ID（`X_ID_*`，取自经过 RareMap 之前的原始槽位，以便 student 看到全部 ID）、`X_KIND`、`X_POS`、战术列（`E_MAXDMG`、`E_KILLABLE`、`S_HP_LOSS_END`）、`K_PICKED`，以及在 wheel 提供对应 getter 后填入的 WP-ENG-1 telegraph 与 forecast 信息。每个合法动作都会保留其 Token；同一合并等价类（merged class）中除首个成员外的其余成员均带有 `TF_HIDDEN` 标志；
* 战斗外（OOC）行紧接着包含局内主体 Token（`DECK`、`RELIC`、`POTION`、`OFFER`，以及地图决策时的 `MAPNODE`），随后每个合并等价类对应一个 `OPT_*` Token。

其他角色对局的行，以及在声明该事件的启动配置下的 Ironclad 行，还会携带 "chars" 填充事件（GH #1373，SCHEMA.md 第 13 节）：在 RUNCTX 的 `X_CHAR` 中记录角色，并在战斗行的 `BOSS` Token 与 S_ctx 区块之间插入宠物（`ALLY`：Osty）与充能球栏位（`ORB`），在敌人 Token 上写入 `E_DOOMED`，并在 `S_HP_LOSS_END` 中计入 Osty 与 Frost 项。自 GH #1197 起，此类行还会实时计算其战术列与 S_ctx 伤害/格挡列（`tactical.live_snapshot`，SCHEMA.md 13.5），并携带 star 消耗、先死判定（dies-first）、回合计数器、玩家 Doom 以及遗物就绪（armed-relic）列（13.2）。未声明该事件时，Ironclad 行的布局保持不变。

PRIV Token（仅限 Value 使用）存放在独立的 `pcat`/`pcont`/`psec` 数组中：真实抽牌堆顶 10 张牌（`PRIV_DRAW`）、敌人真实后续行动（`PRIV_ENEMY`，在 wheel 提供 `peek_intents` 后启用）以及本幕房间队列与后续幕的 Boss（`PRIV_RUN`，来自 `PrivSource`）。Policy 部分仅读取 belief view、其索引空间中的合法动作，以及经由 env 的 `contracts.POLICY_CALLS` 外观（facade）暴露的对局信息；绝不会读取任何 PRIV 数据源。

两个入口点：

* `Tokenizer`：由 env 和 actor 通过 `contracts.EnvDecision` 驱动的 `contracts.Tokenizer`（SCHEMA.md §8.2），提供 `reset_fight`、`observe`、`encode`、`encode_priv` 方法，并自行维护每场战斗的 `IntentLog`。
* `encode(d)`：面向自带战斗视图（含 `ehist` 的 `snap`、`d_bv`）与 `rm` 的类 `env.E2EDecision` 对象；`decision_from_state` 可从录制状态（`RecordedDecision`）构造此类对象。

Policy 部分严格按 `contracts.POLICY_CALLS`（schema revision 2）的许可读取对局信息：战斗外通过 `honest_obs(obs)` 读取（不含对局种子；事件预览经由 `honest_event_options`，因此 `O_EV_*` 列由 `event_delta_columns` 生成），其余通过 run facade（包括 `rm.master_deck_enchantments`、`rm.ascension_level`、`rm.pending_enchantment`、`rm.act_floor`）读取；战斗内则读取 belief view，其中 `encounter_id`（WP-ENG-1）用于填充 RUNCTX 的 `X_ID_AUX`。

缓存机制（X-T）：对局静态只读数据（地图、Boss、PRIV 房间计数）按 `(run, act, floor)` 缓存一次；对于下一次决策通常会重复相同输入的纯函数部分，则使用单条目备忘录（one-entry memos）：牌组汇总、遗物计数以及 PRIV_DRAW 行（抽牌时复用仍在窗口内的卡牌行）。输出结果绝不与缓存数组共享引用（alias）；`memo_state` 与 `memo_restore` 支持计时测试框架按对局当时的备忘录状态重放调用（`ppo.e2e.tokcheck`）。
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from ppo.combat_ctx import tokens as T

from . import contracts as CT
from . import tactical as TC
from . import vocab as V

N_CAT, N_CONT = CT.N_CAT, CT.N_CONT
NS_CAT, NS_CONT = CT.SCTX_N_CAT, CT.SCTX_N_CONT
XC, XF, SEC, AK, DT = CT.XC, CT.XF, CT.SEC, CT.AK, CT.DT
_ABSENT_CAT = np.asarray(list(CT.SCTX_PAD) + [0] * (N_CAT - NS_CAT), np.int16)
_ROOM_OF_NODE = {
    "Monster": "monster",
    "Elite": "elite",
    "Boss": "boss",
    "Shop": "shop",
    "RestSite": "rest_site",
    "Treasure": "treasure",
    "Ancient": "ancient",
    "Unknown": "unknown",
    "Event": "event",
}
_CARDLIKE = ("HAND", "DRAW_UNK", "DRAW_TOP", "DRAW_BOT", "DISCARD", "EXHAUST", "PLAY", "ACT_PLAY")


# ── 行数据结构（row） ────────────────────────────────────────────────────


def _u16(x: Any) -> np.ndarray:
    return np.asarray(x, np.uint16)


@dataclass
class Tok:
    """行批次中单次决策对应的切片：包含除 actor 侧字段之外的全部数据。"""

    is_combat: bool
    dtype: int
    cat: np.ndarray  # int16 [T, 32]
    cont: np.ndarray  # float16 [T, 210]
    sec: np.ndarray  # int8 [T]
    tok_flags: np.ndarray  # uint8 [T]
    mem_tok: np.ndarray  # uint16 [M]
    mem_class: np.ndarray  # uint16 [M]
    cls_tok: np.ndarray  # uint16 [C]
    cls_kind: np.ndarray  # uint8 [C]
    sctx_lo: int = 0
    n_sctx: int = 0
    pool_tok: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    pool_vid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    pool_w: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float16))
    pcat: np.ndarray = field(default_factory=lambda: np.zeros((0, N_CAT), np.int16))
    pcont: np.ndarray = field(default_factory=lambda: np.zeros((0, N_CONT), np.float16))
    psec: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int8))
    ppool_tok: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    ppool_vid: np.ndarray = field(default_factory=lambda: np.zeros(0, np.uint16))
    ppool_w: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float16))

    @property
    def n_tok(self) -> int:
        return len(self.sec)

    @property
    def n_classes(self) -> int:
        return len(self.cls_tok)

    @property
    def n_priv(self) -> int:
        return len(self.psec)

    def policy_arrays(self) -> tuple[np.ndarray, ...]:
        """Policy 主干与各个 head 所读取的全部数组（T14 用于对比这些数组）。"""
        return (
            self.cat,
            self.cont,
            self.sec,
            self.tok_flags,
            self.mem_tok,
            self.mem_class,
            self.cls_tok,
            self.cls_kind,
            self.pool_tok,
            self.pool_vid,
            self.pool_w,
            np.asarray([self.sctx_lo, self.n_sctx, self.dtype], np.int64),
        )

    def teacher(self) -> dict[str, Any]:
        """战斗 teacher 视角的切片（该行的 `contracts.teacher_slice`）。"""
        lo, hi = self.sctx_lo, self.sctx_lo + self.n_sctx
        return {
            "cat": self.cat[lo:hi, :NS_CAT],
            "cont": self.cont[lo:hi, :NS_CONT],
            "sec": self.sec[lo:hi],
            "n_act": len(self.mem_tok),
        }


ACTOR_DEFAULTS: dict[str, Any] = {
    "reward": 0.0,
    "done": False,
    "bootstrap": False,
    "actor": 0,
    "logp_behav": 0.0,
    "action": 0,
    "iter": 0,
    "v_behav": 0.0,
    "cell": CT.CELL_NONE,
    "t_src": 0,
}


def row_batch(
    toks: list[Tok],
    *,
    run_uid: list[int] | None = None,
    t: list[int] | None = None,
    tprob: list[np.ndarray] | None = None,
    **row_fields: Any,
) -> dict[str, np.ndarray]:
    """将一组 `toks` 组装为 `contracts` 规范的行批次。逐行字段默认取自
    `ACTOR_DEFAULTS`（可传入标量或逐行列表覆盖），`tprob` 默认填充 NaN。"""
    n = len(toks)
    F = CT.FIELDS

    def col(name: str, vals: Any) -> np.ndarray:
        return np.asarray(vals, np.dtype(F[name].dtype))

    def per_row(name: str, default: Any) -> np.ndarray:
        v = row_fields.get(name, default)
        return col(name, v if isinstance(v, (list, tuple, np.ndarray)) else [v] * n)

    def cat0(name: str, xs: list[np.ndarray]) -> np.ndarray:
        f = F[name]
        if not xs:
            return np.zeros((0, f.width) if f.width else (0,), np.dtype(f.dtype))
        return np.concatenate(xs).astype(np.dtype(f.dtype), copy=False)

    b = {
        "run_uid": col("run_uid", run_uid if run_uid is not None else [0] * n),
        "t": col("t", t if t is not None else list(range(n))),
        "is_combat": col("is_combat", [k.is_combat for k in toks]),
        "dtype": col("dtype", [k.dtype for k in toks]),
        "n_classes": col("n_classes", [k.n_classes for k in toks]),
        "n_tok": col("n_tok", [k.n_tok for k in toks]),
        "n_mem": col("n_mem", [len(k.mem_tok) for k in toks]),
        "n_priv": col("n_priv", [k.n_priv for k in toks]),
        "n_pool": col("n_pool", [len(k.pool_tok) for k in toks]),
        "n_ppool": col("n_ppool", [len(k.ppool_tok) for k in toks]),
        "sctx_lo": col("sctx_lo", [k.sctx_lo for k in toks]),
        "n_sctx": col("n_sctx", [k.n_sctx for k in toks]),
    }
    for name, default in ACTOR_DEFAULTS.items():
        b[name] = per_row(name, default)
    for name in (
        "cat",
        "cont",
        "sec",
        "tok_flags",
        "mem_tok",
        "mem_class",
        "cls_tok",
        "cls_kind",
        "pcat",
        "pcont",
        "psec",
        "pool_tok",
        "pool_vid",
        "pool_w",
        "ppool_tok",
        "ppool_vid",
        "ppool_w",
    ):
        b[name] = cat0(name, [getattr(k, name) for k in toks])
    b["tprob"] = cat0(
        "tprob",
        tprob if tprob is not None else [np.full(k.n_classes, np.nan, np.float32) for k in toks],
    )
    return b


# ── 查找表 ───────────────────────────────────────────────────────────────


@lru_cache(maxsize=4)
def _luts(game_version: str) -> dict[str, np.ndarray]:
    """按内容槽位建立 S_ctx 词表行号 -> 内容 ID 的映射表（PAD -> NONE，UNK -> UNK_*）。"""
    del game_version  # 仅作为缓存键：S_ctx 词表随当前选定的游戏构建版本变化
    tv, v = T.vocab(), V.load()
    out = {}
    for slot, reg in (
        ("card", "card"),
        ("relic", "relic"),
        ("potion", "potion"),
        ("power", "power"),
        ("monster", "monster"),
        ("enchantment", "enchantment"),
    ):
        tab = tv.tables[T.S[slot]]
        lut = np.zeros(tab.size, np.int16)
        for i, name in enumerate(tab.names):
            lut[i] = v.id(reg, name)
        lut[tab.unk] = V.UNK_ID[reg]
        lut[tab.pad] = V.NONE_ID
        out[slot] = lut
    return out


def luts() -> dict[str, np.ndarray]:
    import sts2_client

    return _luts(sts2_client.GAME_VERSION)


_ID_SLOTS = ("card", "relic", "potion", "power", "monster", "enchantment")


@lru_cache(maxsize=4)
def _id_tables(game_version: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """一次 gather 完成各 Section 的 S_ctx 内容 ID 查找：针对每个 Section 与角色
    （MAIN、MOD、REL 以及 MAIN 的 EPOWER 卡牌回退），返回其读取的 S_ctx 槽位列索引
    （`col`，`[64, 4]`）及该槽位在 `joined` 中的偏移量（`base`）；`joined` 由一段
    零值块后接各槽位的 `luts()` 表拼接而成（某 Section 缺失的角色会读取零值块）。"""
    L = _luts(game_version)
    zero = max(len(L[x]) for x in _ID_SLOTS)
    off, parts, at = {}, [np.zeros(zero, np.int16)], zero
    for x in _ID_SLOTS:
        off[x] = at
        parts.append(L[x])
        at += len(L[x])
    col = np.full((CT.N_SECTION, 4), T.S["card"], np.int64)
    base = np.zeros((CT.N_SECTION, 4), np.int64)

    def put(sec: str, role: int, slot: str) -> None:
        col[SEC[sec], role] = T.S[slot]
        base[SEC[sec], role] = off[slot]

    for sec in _CARDLIKE:
        put(sec, 0, "card")
        put(sec, 1, "enchantment")
    put("RELIC", 0, "relic")
    put("POTION", 0, "potion")
    put("ACT_POTION", 0, "potion")
    put("PPOWER", 0, "power")
    put("EPOWER", 0, "power")
    put("EPOWER", 2, "monster")
    put("EPOWER", 3, "card")
    put("ENEMY", 0, "monster")
    put("EHIST", 2, "monster")
    put("ACT_PLAY", 2, "monster")
    return col, base, np.concatenate(parts)


def id_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import sts2_client

    return _id_tables(sts2_client.GAME_VERSION)


@lru_cache(maxsize=8192)
def _vid(registry: str, name: Any) -> int:
    return V.load().id(registry, None if name is None else str(name))


@lru_cache(maxsize=4096)
def _tslot(slot: str, name: str) -> int:
    return T.vocab().tables[T.S[slot]].index(name)[0]


def _f(x: Any) -> float:
    try:
        return float(x or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _at(xs: Any, i: Any) -> Any:
    try:
        i = int(i)
    except (TypeError, ValueError):
        return None
    if xs is None or not 0 <= i < len(xs):
        return None
    return xs[i]


def _ench_name(e: Any) -> str | None:
    if not e:
        return None
    if isinstance(e, (list, tuple)):
        return str(e[0]) if e else None
    if isinstance(e, dict):
        return e.get("id") or e.get("name")
    return str(e)


def _pos(i: int) -> int:
    return min(int(i) + 1, 63)


# ── Token 缓冲区 ────────────────────────────────────────────────────────


# 单条目备忘录（X-T "SUMMARY caching"），按对局各自维护一组：行中属于其键的纯函数的
# 部分，只要键与同一对局上一次调用相同即可直接复用。同一场战斗中的连续决策几乎每步都
# 共享相同的主牌组与遗物，同一回合内也共享真实的抽牌堆顶 10 张牌。单个 worker 会轮询
# 编码其各个 env 槽位，因此备忘录按 `(run, slot)` 索引，使每局都能像独立运行一样命中
# 自身缓存（GH #1097 TOK-1）。缓存值仅依赖内容键，run 键只决定命中归属。缓存值从不
# 对外直接暴露：调用方会将其拷贝至输出行中。`clear_cache` 会随对局静态缓存一并清除
# 该局的备忘录；其余条目由 `_MEMO_MAX` 限制总容量。
_MEMO: dict[tuple[Any, str], tuple[Any, Any]] = {}
_MEMO_MAX = 4096


def _memo(slot: str, key: Any, fn: Any, run: Any = None) -> Any:
    hit = _MEMO.get((run, slot))
    if hit is not None and hit[0] == key:
        return hit[1]
    v = fn()
    _memo_put(run, slot, (key, v))
    return v


def _memo_put(run: Any, slot: str, entry: tuple[Any, Any]) -> None:
    if len(_MEMO) >= _MEMO_MAX and (run, slot) not in _MEMO:
        _MEMO.clear()
    _MEMO[run, slot] = entry


def _memo_key(d: Any) -> Any:
    """获取单次决策在备忘录中的 run 键：无需构造 `_Run` 即可得到与 `_Run.key` 一致的键。"""
    rk = getattr(d, "run_key", None)
    if rk is not None:
        return rk
    rm = getattr(d, "rm", None)
    return None if rm is None else id(rm)


def memo_state() -> dict[tuple[Any, str], tuple[Any, Any]]:
    """导出当前备忘录状态，供计时测试框架按对局实际运行状态重放调用。"""
    return dict(_MEMO)


def memo_restore(state: dict[tuple[Any, str], tuple[Any, Any]]) -> None:
    _MEMO.clear()
    _MEMO.update(state)


_ABSENT_ROWS: dict[int, np.ndarray] = {}


def _absent_rows(n: int) -> np.ndarray:
    """生成 `n` 行默认缺省 cat 数组（对缓存平铺模板的拷贝）。"""
    t = _ABSENT_ROWS.get(n)
    if t is None:
        t = _ABSENT_ROWS[n] = np.tile(_ABSENT_CAT, (n, 1))
    return t.copy()


class _Buf:
    """用于行头部与 OOC 主体的可动态扩容 Token 行缓冲区。

    所有行存放在预分配数组中（X-T：避免逐 Token 分配与堆叠）；`new` 返回下一行的
    数组视图，因此调用方必须在请求下一行前填完当前行（扩容时会拷贝已有行）。"""

    def __init__(self, cap: int = 16) -> None:
        self._cat = _absent_rows(cap)
        self._cont = np.zeros((cap, N_CONT), np.float32)
        self._sec = np.zeros(cap, np.int8)
        self._flags = np.zeros(cap, np.uint8)
        self.n = 0
        self.pool_tok: list[int] = []
        self.pool_vid: list[int] = []
        self.pool_w: list[float] = []

    def __len__(self) -> int:
        return self.n

    def new(self, sec: str, flags: int = 0) -> tuple[np.ndarray, np.ndarray]:
        i = self.n
        if i == len(self._sec):
            self._grow()
        self.n = i + 1
        self._sec[i] = SEC[sec]
        self._flags[i] = flags
        return self._cat[i], self._cont[i]

    def _grow(self) -> None:
        n, cap = self.n, 2 * len(self._sec)
        cat = _absent_rows(cap)
        cat[:n] = self._cat
        cont = np.zeros((cap, N_CONT), np.float32)
        cont[:n] = self._cont
        sec = np.zeros(cap, np.int8)
        sec[:n] = self._sec
        flags = np.zeros(cap, np.uint8)
        flags[:n] = self._flags
        self._cat, self._cont, self._sec, self._flags = cat, cont, sec, flags

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = self.n
        return self._cat[:n], self._cont[:n], self._sec[:n], self._flags[:n]


# ── 局内只读视图：Policy 可读取的内容 ───────────────────────────────────


class _Run:
    """单次决策的对局读取入口：战斗外优先读取 `honest_obs(run_obs)`，其次通过
    Policy 外观（`contracts.POLICY_CALLS` 中的 `rm.*`）读取，即 env 的
    `PolicySource.run()` 或旧版决策对象的 `rm`。"""

    def __init__(self, d: Any) -> None:
        self.d = d
        pol = getattr(d, "policy", None)
        if pol is None:
            self.f = d.rm
        else:
            self.f = (pol() if callable(pol) else pol).run()
        obs = getattr(d, "run_obs", None)
        # Policy 仅允许以 `honest_obs(obs)` 形式读取 `obs`；`_EnvView` 的 obs 已预先净化。
        self.obs = {} if not obs else obs if isinstance(d, _EnvView) else CT.honest_obs(obs)
        self._relics: list[Any] | None = None
        self._deck: list[Any] | None = None
        self._act: int | None = None
        self._floor: int | None = None
        self._char: int | None = None
        rk = getattr(d, "run_key", None)
        # 对局静态缓存键：在 env 路径下使用 run uid，否则使用 run 对象本身（以 `is` 校验）。
        self.key, self.anchor = (rk, rk) if rk is not None else (id(d.rm), d.rm)

    def act(self) -> int:
        if self._act is None:
            self._act = int(self.f.act_index)
        return self._act

    def floor(self) -> int:
        if self._floor is None:
            self._floor = int(self.f.total_floor())
        return self._floor

    def read(self, name: str) -> Any:
        """执行外观读取（`rm.<name>`，若是方法则调用之）；外观不支持时返回 None。"""
        v = getattr(self.f, name, None)
        return v() if callable(v) else v

    def deck(self) -> list[Any]:
        if self._deck is None:
            self._deck = self.obs["deck"] if "deck" in self.obs else self.f.master_deck_detailed()
        return self._deck

    def deck_ench(self) -> list[Any]:
        if "deck_enchantments" in self.obs:
            return self.obs["deck_enchantments"]
        return self.read("master_deck_enchantments") or []

    def relics(self) -> list[Any]:
        if "relics" in self.obs:
            return self.obs["relics"]
        if self._relics is None:
            self._relics = self.f.relics()
        return self._relics

    def potions(self) -> list[Any]:
        return self.obs["potions"] if "potions" in self.obs else self.f.potions()

    def full_map(self) -> dict[str, Any]:
        return self.obs["map"] if "map" in self.obs else self.f.full_map()

    def act_floor(self, fm: dict[str, Any]) -> int:
        """读取 `rm.act_floor()`；若无此接口，则回退为地图行号 + 1（首个节点前为 0），
        该值在全部 916 条录制状态上均与 `rm.act_floor()` 一致。"""
        if "act_floor" in self.obs:
            return int(self.obs["act_floor"])
        a = self.read("act_floor")
        if a is not None:
            return int(a)
        cc = fm.get("current_coord")
        return int(cc["row"]) + 1 if cc else 0

    def ascension(self) -> int:
        if "ascension" in self.obs:
            return int(self.obs["ascension"])
        a = self.read("ascension_level")
        if a is not None:
            return int(a)
        from . import factory

        return int(factory.ASCENSION)  # 本次训练计划的默认构造配置（plan §3.1）


# ── 头部：RUNCTX、SUMMARY、BOSS ──────────────────────────────────────────


def _bosses(fm: dict[str, Any]) -> list[str]:
    return [str(b["id"]) for b in (fm.get("boss"), fm.get("second_boss")) if b and b.get("id")]


def bosses_left(act: int, n_this_act: int, ascension: int) -> int:
    """本局剩余的 Boss 战总数（含本幕）：基于可见对局结构（共三幕；从 A10 起
    第 3 幕末尾包含双 Boss）。`n_this_act` 为本幕尚未击败的 Boss 数（见 `bosses_beaten`）。"""
    later = sum(2 if a == 3 and ascension >= 10 else 1 for a in range(act + 1, 4))
    return n_this_act + later


def bosses_beaten(fm: dict[str, Any], in_combat: bool) -> int:
    """统计本幕已击败的 Boss 数量（评审发现 TOK-3）：包括位于当前行下方地图行上的
    Boss（如 A10 第 3 幕第 2 个 Boss 战期间的第 1 个 Boss），以及当前行 Boss 在战斗
    结束后（卡牌奖励与 Boss 遗物阶段）的计数。Boss 房战斗结束前的所有决策均为战斗决策。"""
    cur = _cur_row(fm)
    rows = [
        int(b["row"])
        for b in (fm.get("boss"), fm.get("second_boss"))
        if b and b.get("id") and b.get("row") is not None
    ]
    return sum(1 for r in rows if r < cur or (r == cur and not in_combat))


def _cur_row(fm: dict[str, Any]) -> int:
    cc = fm.get("current_coord")
    return int(cc["row"]) if cc else -1


def _boss_row(fm: dict[str, Any]) -> int:
    b = fm.get("boss") or {}
    return int(b.get("row", len(fm.get("rows") or [])))


def _sel_spec(d: Any) -> tuple[float, ...]:
    """当前打开选择界面的 `(min, max, picked, can_skip)` 原始计数：取自 env 的
    `Selection`（`d.sel`，SCHEMA.md §2.4；除 COMBAT_CHOICE 与 CARD_GRANT 外均为 0）。"""
    s = getattr(d, "sel", None) or CT.NO_SELECTION
    return float(s.min), float(s.max), float(s.picked), float(s.can_skip)


def _encounter_id(d: Any) -> Any:
    """当前战斗的 encounter ID：取自 `bv.encounter_id`（WP-ENG-1，`POLICY_CALLS`），
    在 wheel 提供该 getter 前返回 None。"""
    bv = getattr(d, "bv", None)
    enc = getattr(bv, "encounter_id", None) if bv is not None else None
    return enc() if callable(enc) else enc


def _event_name(d: Any, run: _Run) -> Any:
    """EVENT 与 NEOW 决策下的 `rm.current_event_name()`：优先取 env 提供的 `event_name`。"""
    ev = getattr(d, "event_name", None)
    if ev:
        return ev
    return run.obs.get("event_name") or run.f.current_event_name()


def _runctx(
    buf: _Buf,
    d: Any,
    run: _Run,
    fm: dict[str, Any],
    n_bosses: int,
    deck: list[Any],
    sel: tuple[float, ...],
    room: str | None,
    char: int = 0,
) -> None:
    cat, cont = buf.new("RUNCTX")
    cat[XC["X_DTYPE"]] = d.dtype
    cat[XC["X_CHAR"]] = char
    if d.dtype in (DT["EVENT"], DT["NEOW"]):
        cat[XC["X_ID_MAIN"]] = _vid("event", _event_name(d, run))
    if d.is_combat:
        enc = _encounter_id(d)
        cat[XC["X_ID_AUX"]] = _vid("encounter", enc) if enc else 0
    if room is None:
        room = (run.f.current_room() or {}).get("room_type")
    cat[XC["X_ROOM"]] = CT.ROOM_ID.get(str(room).lower() if room else "none", CT.ROOM_ID["unknown"])
    act = run.act()
    hp, mhp = _f(run.f.current_hp), max(1.0, _f(run.f.max_hp))
    asc = run.ascension()
    cont[XF["R_ACT"]] = act / 3.0
    cont[XF["R_FLOOR"]] = run.floor() / 50.0
    cont[XF["R_ACT_FLOOR"]] = run.act_floor(fm) / 17.0
    cont[XF["R_ROWS_TO_BOSS"]] = max(0, _boss_row(fm) - _cur_row(fm)) / 17.0
    left = n_bosses - bosses_beaten(fm, bool(d.is_combat))
    cont[XF["R_BOSSES_LEFT"]] = bosses_left(act, left, asc) / 4.0
    cont[XF["R_HP"]] = hp / 100.0
    cont[XF["R_MAXHP"]] = mhp / 100.0
    cont[XF["R_HP_FRAC"]] = hp / mhp
    cont[XF["R_GOLD"]] = _f(run.f.gold) / 300.0
    cont[XF["R_DECK"]] = len(deck) / 40.0
    cont[XF["R_DECK_UPG"]] = sum(1 for _c, up in deck if up) / 20.0
    cont[XF["R_RELICS"]] = len(run.relics()) / 20.0
    cont[XF["R_POTIONS"]] = sum(1 for p in run.potions() if p) / 5.0
    cont[XF["R_POT_SLOTS"]] = _f(run.f.max_potion_slots()) / 5.0
    cont[XF["R_ASC"]] = asc / 10.0
    cont[XF["R_IN_COMBAT"]] = float(d.is_combat)
    cont[XF["R_SEL_MIN"]] = sel[0] / 5.0
    cont[XF["R_SEL_MAX"]] = sel[1] / 5.0
    cont[XF["R_SEL_PICKED"]] = sel[2] / 5.0
    cont[XF["R_SEL_CAN_SKIP"]] = sel[3]
    cont[XF["R_N_CLASSES"]] = len(d.members) / 64.0
    cont[XF["R_DOUBLE_BOSS"]] = float(n_bosses > 1)


def _summary(buf: _Buf, sec: str, members: dict[int, float], n_upg: int, n_ench: int) -> None:
    """生成一个池化汇总 Token：每个不同 ID 对应一条 pool 条目（权重 = 出现次数）。"""
    pos = len(buf)
    _cat, cont = buf.new(sec, CT.TF_POOLED)
    n = sum(members.values())
    cont[XF["U_N"]] = n / 40.0
    cont[XF["U_UPG"]] = n_upg / 20.0
    cont[XF["U_ENCH"]] = n_ench / 10.0
    cont[XF["U_DISTINCT"]] = len(members) / 40.0
    if 0 in members:
        members = {v: w for v, w in members.items() if v}
    buf.pool_tok.extend([pos] * len(members))
    buf.pool_vid.extend(members.keys())
    buf.pool_w.extend(members.values())


def _relic_counts(relics: list[Any]) -> dict[int, float]:
    rel: dict[int, float] = {}
    for r in relics:
        v = _vid("relic", r)
        rel[v] = rel.get(v, 0.0) + 1.0
    return rel


def _deck_summary(deck: list[Any], ench: list[Any]) -> tuple[dict[int, float], int, int]:
    c: dict[int, float] = {}
    n_upg = 0
    for cid, up in deck:
        v = _card_vid(cid)
        c[v] = c.get(v, 0.0) + 1.0
        if up:
            n_upg += 1
    n_ench = sum(1 for e in ench[: len(deck)] if e)
    return c, n_upg, n_ench


def _hashable(x: Any) -> Any:
    if isinstance(x, (list, tuple)):
        return tuple(_hashable(y) for y in x)
    if isinstance(x, dict):
        return tuple(sorted((k, _hashable(v)) for k, v in x.items()))
    return x


@lru_cache(maxsize=4096)
def _card_vid(cid: Any) -> int:
    return V.load().id("card", None if cid is None else str(cid))


def _pile_summary(
    counted: list[tuple[dict[str, Any], Any]], *singles: list[dict[str, Any]]
) -> tuple[dict[int, float], int, int]:
    """统计快照牌堆中各卡牌 ID 的数量：先汇总 `(card, count)` 对，再汇总单张牌
    （抽牌堆已知顶部与底部卡牌）。"""
    c: dict[int, float] = {}
    n_upg = n_ench = 0
    for card, n in counted:
        n = float(n)
        v = _card_vid(card.get("id"))
        c[v] = c.get(v, 0.0) + n
        if card.get("upgraded"):
            n_upg += int(n)
        if card.get("enchantment"):
            n_ench += int(n)
    for cards in singles:
        for card in cards:
            v = _card_vid(card.get("id"))
            c[v] = c.get(v, 0.0) + 1.0
            if card.get("upgraded"):
                n_upg += 1
            if card.get("enchantment"):
                n_ench += 1
    return c, n_upg, n_ench


# 对局静态只读数据，按 `(run, act, floor)` 缓存：地图、Boss 与 PRIV 房间计数
# 仅在进入新房间时才发生变化（X-T "tokenizer caching"）。按对局对象的身份索引
# （使用 `is` 校验）。
_STATIC: dict[int, tuple[Any, tuple[int, int], dict[str, Any]]] = {}
_STATIC_MAX = 512
# 单个 `Tokenizer` 为检测对局重开而跟踪的 run uid 数量上限，最久未使用的条目优先淘汰
# （连同其对局静态缓存），确保长期运行的 worker 内存有界。
_T_MAX = 4096


def _static_hit(run: _Run, key: tuple[int, int]) -> dict[str, Any] | None:
    hit = _STATIC.get(run.key)
    if hit is None or hit[1] != key:
        return None
    if hit[0] is run.anchor or (isinstance(run.anchor, tuple) and hit[0] == run.anchor):
        return hit[2]
    return None


def _static(run: _Run) -> dict[str, Any]:
    key = (run.act(), run.floor())
    st = _static_hit(run, key)
    if st is not None:
        return st
    fm = run.full_map()
    st = {"fm": fm, "bosses": _bosses(fm), "key": key}
    if len(_STATIC) >= _STATIC_MAX:
        _STATIC.clear()
    _STATIC[run.key] = (run.anchor, key, st)
    return st


def clear_cache(key: Any = None) -> None:
    """清空对局静态缓存与备忘录：清空全部，或仅清空指定对局（`_Run.key`）的条目。"""
    if key is None:
        _STATIC.clear()
        _MEMO.clear()
    else:
        _STATIC.pop(key, None)
        for k in [k for k in _MEMO if k[0] == key]:
            del _MEMO[k]


def run_char(run: _Run) -> int:
    """返回该行的 X_CHAR（`contracts.CHAR_ID`）；若不携带 "chars" 数据
    （SCHEMA.md 第 13 节）则返回 0：包括未声明该事件（`factory.fill_chars`）的
    进程中的 Ironclad 对局，或缺少 `character` 读取接口的对局视图（早于该字段的录制数据）。"""
    if run._char is None:
        c = run.obs.get("character")
        if c is None:
            c = run.read("character")
        if c is None or (str(c) == CT.BASE_CHARACTER and not _ironclad_chars()):
            run._char = 0
        else:
            run._char = CT.char_id(c)
    return run._char


def _ironclad_chars() -> bool:
    """当前进程中的 Ironclad 行是否携带 "chars" 事件。"""
    import os

    from . import factory

    return os.environ.get(factory.CHARS_ENV, "") == "1"


def _ally(buf: _Buf, species: str, o: dict[str, Any]) -> None:
    """生成一个 ALLY Token：宠物（`$.player.osty`、`$.player.wuppy`）及其生命值。"""
    cat, cont = buf.new("ALLY")
    cat[XC["X_ID_MAIN"]] = _vid("monster", species)
    hp, mhp = _f(o.get("hp")), max(1.0, _f(o.get("max_hp")))
    cont[CT.SCTX_C["E_HPF"]] = hp / mhp
    cont[CT.SCTX_C["E_HP"]] = hp / 200.0
    cont[CT.SCTX_C["E_MAXHP"]] = mhp / 200.0
    cont[CT.SCTX_C["E_ALIVE"]] = float(bool(o.get("alive")))


def _chars_tokens(buf: _Buf, player: dict[str, Any]) -> None:
    """战斗行中位于 BOSS Token 之后的 "chars" Token：宠物（`ALLY`：Osty，随后是
    "fool" 事件的 Wuppy，无论存活或阵亡）、充能球栏位（`ORB`，每槽位一个），
    以及 "fool" 事件的 ARROW 与 MELODY Token。"""
    o = player.get("osty")
    if o:
        _ally(buf, "Osty", o)
    w = player.get("wuppy")
    if w:
        _ally(buf, "Wuppy", w)
    orbs = player.get("orbs") or []
    slots = max(int(player.get("orb_slots") or 0), len(orbs))
    for i in range(min(slots, CT.MAX_ORB_TOKENS)):
        cat, cont = buf.new("ORB")
        cat[XC["X_POS"]] = _pos(i)
        if i < len(orbs):
            cat[XC["X_ID_MAIN"]] = _vid("orb", orbs[i].get("type"))
            cont[XF["C_ORB_PASSIVE"]] = _f(orbs[i].get("passive")) / 10.0
            cont[XF["C_ORB_EVOKE"]] = _f(orbs[i].get("evoke")) / 20.0
        else:
            cat[XC["X_ID_MAIN"]] = _vid("orb", "Empty")
    fool = player.get("fool")
    if fool:
        _fool_tokens(buf, fool)


def _fool_tokens(buf: _Buf, fool: dict[str, Any]) -> None:
    """从 `$.player.fool` 生成 "fool" 事件的 ARROW 与 MELODY Token（SCHEMA.md 第 13.6 节）：
    每个槽位一个 ARROW，待发射的 Shoot 槽位作为其后的额外就绪箭矢，最后生成 MELODY Token。"""
    cap = CT.FOOL_COUNT_CAP
    slots = [(int(a[0]), int(a[1])) for a in fool.get("arrows") or []]
    nxt = int(fool.get("next", -1))
    if fool.get("pending"):
        if nxt < 0:
            nxt = len(slots)
        slots.append((1, 0))
    for i, (status, quietus) in enumerate(slots[: CT.MAX_ARROW_TOKENS]):
        cat, _ = buf.new("ARROW")
        cat[XC["X_POS"]] = _pos(i)
        cat[XC["X_FOOL1"]] = status
        cat[XC["X_FOOL2"]] = 1 + quietus + 2 * int(i == nxt)
    wah, cho, ki, cards = [*(fool.get("melody") or []), 0, 0, 0, 0][:4]
    cat, _ = buf.new("MELODY")
    cat[XC["X_FOOL1"]] = min(int(wah), cap)
    cat[XC["X_FOOL2"]] = min(int(cho), cap)
    cat[XC["X_FOOL3"]] = min(int(ki), cap)
    cat[XC["X_POS"]] = _pos(int(cards))


def _impaled(player: dict[str, Any] | None) -> dict[int, int]:
    """解析 `$.player.fool.impaled`：敌人索引 -> 刺入该敌人的箭矢数量。"""
    fool = (player or {}).get("fool") or {}
    return {int(j): int(n) for j, n in fool.get("impaled") or []}


def _head(
    d: Any,
    run: _Run,
    snap: dict[str, Any] | None,
    room: str | None,
    player: dict[str, Any] | None = None,
) -> tuple[_Buf, list[Any], list[Any]]:
    """构建行头部 Token。在其他角色对局的战斗行中（`run_char(run) != 0`），
    `player` 为 `state_to_dict(bv)["player"]`，否则为 None。"""
    # 战斗行头部最多 8 个 Token（包含 "chars" 与 "fool" Token 时最多 29 个）；
    # OOC 行从 64 容量起步动态扩容。
    buf = _Buf(8 if d.is_combat else 64)
    stc = _static(run)
    fm = stc["fm"]
    bosses = stc["bosses"]
    deck = run.deck()
    ench = run.deck_ench() or []
    _runctx(buf, d, run, fm, len(bosses), deck, _sel_spec(d), room, run_char(run))
    if snap is not None:
        draw = _pile_summary(snap["draw_unknown"], snap["draw_top"], snap["draw_bottom"])
        _summary(buf, "SUM_DRAW", *draw)
        _summary(buf, "SUM_DISCARD", *_pile_summary(snap["discard"]))
        _summary(buf, "SUM_EXHAUST", *_pile_summary(snap["exhaust"]))
    else:
        for sec in ("SUM_DRAW", "SUM_DISCARD", "SUM_EXHAUST"):
            _summary(buf, sec, Counter(), 0, 0)
    deck_key = (list(deck), list(ench))
    _summary(buf, "SUM_DECK", *_memo("deck", deck_key, lambda: _deck_summary(deck, ench), run.key))
    relics = run.relics()
    rel = _memo("relics", list(relics), lambda: _relic_counts(relics), run.key)
    _summary(buf, "SUM_RELICS", rel, 0, 0)
    act = run.act()
    for k, b in enumerate(bosses[: CT.MAX_BOSS_TOKENS]):
        cat, cont = buf.new("BOSS")
        cat[XC["X_ID_MAIN"]] = _vid("encounter", b)
        cont[XF["B_ORDER"]] = float(k)
        cont[XF["B_ACT"]] = act / 3.0
    from . import factory

    if factory.fill_run_history():
        _run_history_tokens(buf, run)
    if factory.fill_route_relic():
        _route_context_tokens(buf, d, stc)
    if player is not None:
        _chars_tokens(buf, player)
    return buf, deck, ench


def _route_context_tokens(buf: _Buf, d: Any, stc: dict[str, Any]) -> None:
    """生成 "route-relic" 填充事件的头部路线摘要 Token（ROUTE_CTX 与非 MAP 下的 ROUTE_NEXT），
    与 Rust 侧 `sts2_e2e::tokens::route_context_tokens` 逐比特一致。"""
    cached = stc.get("route_ctx")
    if cached is None:
        fm = stc["fm"]
        nodes = _map_nodes(fm)
        boss_row = _boss_row(fm)
        rt = _route(nodes, boss_row)
        cur = fm.get("current_coord")
        if not cur:
            row0 = [k for k in nodes if k[1] == 0]
            if len(row0) == 1:
                cur = {"col": row0[0][0], "row": 0}
        cur_row = int(cur["row"]) if cur else -1
        if cur and (int(cur["col"]), cur_row) in nodes:
            raw_kids = [k for k in _kids(nodes[int(cur["col"]), cur_row]) if k in nodes]
        else:
            raw_kids = [k for k in nodes if k[1] == cur_row + 1]
        next_keys = sorted(set(raw_kids), key=lambda k: (k[0], k[1]))[: CT.MAX_ROUTE_NEXT]
        next_items = [
            (
                CT.ROOM_ID[_ROOM_OF_NODE.get(str(nodes[k].get("type")), "unknown")],
                k[0],
                rt[k],
            )
            for k in next_keys
            if k in rt
        ]
        rooms = {r for r, _col, _st in next_items}
        ctx_room = next(iter(rooms)) if len(rooms) == 1 else 0
        if next_items:
            ks = [st for _r, _col, st in next_items]
            agg: tuple[float, ...] = (
                min(k[0] for k in ks),
                max(k[1] for k in ks),
                min(k[2] for k in ks),
                max(k[3] for k in ks),
                max(k[4] for k in ks),
                max(k[5] for k in ks),
                min(k[6] for k in ks),
                float(max(0, boss_row - cur_row)),
            )
        else:
            agg = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(max(0, boss_row - cur_row)))
        cached = (ctx_room, len(next_items), agg, next_items)
        stc["route_ctx"] = cached
    ctx_room, n_next, agg, next_items = cached
    cat, cont = buf.new("ROUTE_CTX")
    cat[XC["X_ROOM"]] = ctx_room
    cat[XC["X_POS"]] = _pos(n_next)
    _route_cols(cont, agg)
    if d.dtype != DT["MAP"]:
        for room_id, col, st in next_items:
            ncat, ncont = buf.new("ROUTE_NEXT")
            ncat[XC["X_ROOM"]] = room_id
            ncat[XC["X_POS"]] = _pos(col)
            _route_cols(ncont, st)


def _run_history_tokens(buf: _Buf, run: _Run) -> None:
    """生成 "run-history" 填充事件的 3 个头部 Token（HIST_CTX、HIST_ENCOUNTERS、HIST_EVENTS），
    与 Rust 侧 `sts2_e2e::tokens::run_history_tokens` 逐比特一致。"""
    h = run.read("run_history") or {}
    norm = list(h.get("act_normal_encounters") or ())
    elites = list(h.get("act_elite_encounters") or ())
    events = list(h.get("visited_events") or ())

    cat, cont = buf.new("HIST_CTX")
    cat[XC["X_ID_MAIN"]] = _vid("encounter", elites[-1]) if elites else 0
    cat[XC["X_ID_AUX"]] = _vid("encounter", norm[-1]) if norm else 0
    cont[XF["H_MONSTERS"]] = float(h.get("monster_combats_this_act", 0)) / 10.0
    cont[XF["H_ELITES"]] = float(h.get("elite_combats_this_act", 0)) / 5.0
    cont[XF["H_EVENTS"]] = float(h.get("events_visited_this_act", 0)) / 10.0
    cont[XF["H_UNK_MONSTER"]] = float(h.get("unk_monster_prob", 0.0))
    cont[XF["H_UNK_SHOP"]] = float(h.get("unk_shop_prob", 0.0))
    cont[XF["H_UNK_TREASURE"]] = float(h.get("unk_treasure_prob", 0.0))

    enc_counts: dict[int, float] = {}
    for e in norm:
        vid = _vid("encounter", e)
        enc_counts[vid] = enc_counts.get(vid, 0.0) + 1.0
    for e in elites:
        vid = _vid("encounter", e)
        enc_counts[vid] = enc_counts.get(vid, 0.0) + 2.0
    p_enc = buf.n
    buf.new("HIST_ENCOUNTERS", CT.TF_POOLED)
    for vid, w in enc_counts.items():
        if vid:
            buf.pool_tok.append(p_enc)
            buf.pool_vid.append(vid)
            buf.pool_w.append(w)

    ev_counts: dict[int, float] = {}
    for e in events:
        vid = _vid("event", e)
        ev_counts[vid] = ev_counts.get(vid, 0.0) + 1.0
    p_ev = buf.n
    buf.new("HIST_EVENTS", CT.TF_POOLED)
    for vid, w in ev_counts.items():
        if vid:
            buf.pool_tok.append(p_ev)
            buf.pool_vid.append(vid)
            buf.pool_w.append(w)


# ── 战斗（combat） ───────────────────────────────────────────────────────

_HAND_SLOT = CT.SCTX_SLOTS.index("hand_slot")


def combat_picks(snap: dict[str, Any], acts: list[dict[str, Any]]) -> list[int]:
    """返回当前打开的选择界面中已被选中的选项索引列表（SCHEMA.md §2.4）。

    引擎在每次选择后会重新打开多选界面，并为每个尚未选中的选项提供一条
    `choose {selection: [i]}`，因此未被任何 choose 动作提供的选项即表示已选中；
    `env.combat_selection` 中的 `picked` 统计的是同一批选项。
    """
    ch = snap.get("choice")
    if ch is None:
        return []
    offered = {
        int(a["selection"][0]) for a in acts if a.get("action") == "choose" and a.get("selection")
    }
    return [i for i in range(len(ch["options"])) if i not in offered]


def _intent_cols(cont: np.ndarray, cat: np.ndarray, j: int, tele: Any, fc: Any) -> None:
    """填入敌人 `j` 的 WP-ENG-1 telegraph 与 forecast 列（仅 Policy 可见部分：
    forecast 中的 `move_id` 属于 PRIV）。"""
    if tele is not None and j < len(tele):
        ints = list(tele[j] or [])
        cont[XF["E_N_INTENTS"]] = len(ints) / 3.0
        for k, (c_kind, c_eff, c_times) in (
            (1, ("X_INTENT_T2", "E_T2_EFF", "E_T2_TIMES")),
            (2, ("X_INTENT_T3", "E_T3_EFF", "E_T3_TIMES")),
        ):
            if k < len(ints):
                i = ints[k]
                cat[XC[c_kind]] = CT.INTENT_IDS.get(_intent_kind(i), 0)
                cont[XF[c_eff]] = _f(i.get("effective_amount", i.get("amount"))) / 30.0
                cont[XF[c_times]] = _f(i.get("times")) / 5.0
    if fc is not None and j < len(fc):
        cert = 1.0
        for k, st in enumerate(list(fc[j] or [])[:3]):
            cert = _f(st.get("certainty"))
            ints = st.get("intents") or []
            head = ints[0] if ints else {}
            cat[XC[f"X_FC{k + 1}"]] = CT.INTENT_IDS.get(_intent_kind(head), 0) if head else 0
            atk = sum(TC._attack_total(i) for i in ints)
            cont[XF[f"E_F{k + 1}_CERT"]] = cert
            cont[XF[f"E_F{k + 1}_AMT"]] = _f(head.get("amount")) / 30.0
            cont[XF[f"E_F{k + 1}_TIMES"]] = _f(head.get("times")) / 5.0
            cont[XF[f"E_F{k + 1}_TOT"]] = atk / 50.0


def _dead(enemies: list[dict[str, Any]], j: int) -> bool:
    """判断快照中的敌人 `j` 是否已死亡：`peek_intents` 会保留已死敌人的 forecast，
    需结合快照中的 `is_dead` 标志进行屏蔽。"""
    return j < len(enemies) and bool(enemies[j].get("is_dead"))


def _intent_kind(i: dict[str, Any]) -> str:
    k = str(i.get("kind", "Unknown"))
    return "Attack" if k == "MultiAttack" else k


def _getter(obj: Any, *names: str) -> Any:
    for n in names:
        if obj is not None and hasattr(obj, n):
            return getattr(obj, n)
    return None


_POTION_KINDS = frozenset((AK["POTION"], AK["POTION_TARGET"]))
_EXTRA_KINDS = _POTION_KINDS | {AK["CHOOSE"]}


def _sctx_trailing(
    cat15: np.ndarray,
    sec: np.ndarray,
    n_act: int,
    d: Any,
    snap: dict[str, Any],
    d_bv: dict[str, Any] | None,
    picked: list[int],
    tele: Any,
    fc: Any,
    player: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """构建 S_ctx 区块的尾部扩展列：`[T, 17]` cat、`[T, 88]` cont。
    `player` 含义同 `_head`：非 None 时启用战术列中的 "chars" 项。"""
    t = len(sec)
    xc = np.zeros((t, N_CAT - NS_CAT), np.int16)
    xf = np.zeros((t, N_CONT - NS_CONT), np.float32)
    o = NS_CAT
    s = sec.astype(np.int64)
    # 内容 ID，按角色一次 gather（`id_tables`）：当 EPOWER Token 的 power 槽位为 PAD 时
    # （意图附带卡牌的情况），MAIN 回退为该卡牌 ID。
    col, base, joined = id_tables()
    ids = joined[base[s] + cat15[np.arange(t)[:, None], col[s]]]
    main = ids[:, 0]
    xc[:, XC["X_ID_MAIN"] - o] = np.where(main > 0, main, ids[:, 3])
    xc[:, XC["X_ID_MOD"] - o] = ids[:, 1]
    xc[:, XC["X_ID_REL"] - o] = ids[:, 2]
    # 动作 Token：动作类型、药水槽位与目标、CHOOSE 内容。
    a0 = t - n_act
    kinds = d.kinds
    xc[a0:, XC["X_KIND"] - o] = kinds
    acts = d.obs_actions
    ch = snap.get("choice")
    piles = (d_bv or {}).get("deck") or {}
    pc_cards: list[Any] | None = None
    for k in [k for k, kind in enumerate(kinds) if kind in _EXTRA_KINDS]:
        a = acts[k]
        if kinds[k] in _POTION_KINDS:
            # 该等价类实际饮用的药水槽位：env 会执行该类的代表成员，且两个不同槽位中
            # 相同的药水归为同一等价类（SCHEMA.md §5 按 id 与目标对药水分组），
            # 因此每个成员都填入其代表成员的槽位，保证同等价类成员 Token 完全一致。
            rep = acts[d.members[int(d.classes[k])][0]]
            xc[a0 + k, XC["X_POS"] - o] = _pos(int(rep["slot"]))
            ti = a.get("target_index")
            if ti is not None:
                e = _at(snap["enemies"], ti)
                xc[a0 + k, XC["X_ID_REL"] - o] = _vid("monster", e["kind"]) if e else 0
        elif ch is not None:  # CHOOSE
            s0 = int(a["selection"][0])
            opt = _at(ch["options"], s0)
            if opt is not None:
                if pc_cards is None:
                    pc = d.bv.pending_choice() if d.bv is not None else None
                    pc_cards = (pc or {}).get("cards") or []
                xc[a0 + k, XC["X_ID_MAIN"] - o] = _vid("card", opt["id"])
                xc[a0 + k, XC["X_ID_MOD"] - o] = _choice_ench(pc_cards, s0, piles)
    # 药水 Token：写入腰带槽位（快照会省略空槽位）。
    pm = np.flatnonzero(s[:a0] == SEC["POTION"])
    if len(pm):
        belt = ((d_bv or {}).get("player") or {}).get("potions") or []
        slots = [i for i, p in enumerate(belt) if p] or list(range(len(pm)))
        for j, ti in enumerate(pm):
            xc[ti, XC["X_POS"] - o] = _pos(slots[j] if j < len(slots) else j)
    # 已选项标记：标记当前多选界面中已被选中的手牌。
    if picked and ch is not None:
        hand_tok = np.flatnonzero(s[:a0] == SEC["HAND"])
        for i in picked:
            hi = _at(ch["options"], i)
            hi = hi.get("hand_index") if hi else None
            if hi is not None and int(hi) < len(hand_tok):
                xf[hand_tok[int(hi)], XF["K_PICKED"] - NS_CONT] = 1.0
    # 战术列与 WP-ENG-1 意图列，按敌人逐个填入（已死敌人在 getter 中仍保留 forecast，
    # 此处不予写入）。
    if player is None:
        md, kill, loss = TC.tactical(snap, acts)
        doomed: list[float] = []
        first: list[float] = []
    else:
        # "chars" 行：`snap` 为 `live_snapshot`（GH #1197，SCHEMA.md 13.5）。
        md, kill, loss = TC.tactical_live(snap, acts, player)
        doomed = TC.doomed(snap)
        first = TC.dies_before_acting(snap, player)
        _chars_trailing(xf, s, a0, snap, acts, player, _class_reps(d))
    em = np.flatnonzero(s[:a0] == SEC["ENEMY"])
    enemies = snap.get("enemies") or []
    impaled = _impaled(player)
    for j, ti in enumerate(em):
        if j in impaled:
            xc[ti, XC["X_FOOL1"] - NS_CAT] = min(impaled[j], CT.FOOL_COUNT_CAP)
        xf[ti, XF["E_MAXDMG"] - NS_CONT] = md[j] / 50.0 if j < len(md) else 0.0
        xf[ti, XF["E_KILLABLE"] - NS_CONT] = kill[j] if j < len(kill) else 0.0
        if j < len(doomed):
            xf[ti, XF["E_DOOMED"] - NS_CONT] = doomed[j]
        if j < len(first):
            xf[ti, XF["E_DIES_FIRST"] - NS_CONT] = first[j]
        if (tele is not None or fc is not None) and not _dead(enemies, j):
            cat_row = np.zeros(N_CAT, np.int16)
            cont_row = np.zeros(N_CONT, np.float32)
            _intent_cols(cont_row, cat_row, j, tele, fc)
            xc[ti] |= cat_row[NS_CAT:]
            xf[ti] += cont_row[NS_CONT:]
    xf[0, XF["S_HP_LOSS_END"] - NS_CONT] = loss / 50.0
    return xc, xf


def _star_cost(c: dict[str, Any], stars: float) -> float:
    """手牌 `c` 的 `C_STAR_COST`：当前 star 消耗（`star_cost_live`）/ 5；
    star-X 牌（-1）按其将消耗的全部 star 数计算；无 star 消耗时为 0。"""
    sc = c.get("star_cost_live")
    if sc is None:
        return 0.0
    return (stars if int(sc) == -1 else float(sc)) / 5.0


def _dmg_live(v: Any) -> float:
    """单条 `dmg_live` 条目（`[单段伤害, 段数]`）的总伤害 `dmg x hits`。"""
    return float(v[0]) * float(v[1])


def _class_reps(d: Any) -> list[int]:
    """返回每个成员所属等价类实际执行的代表成员（`d.members[class][0]`）。
    动作 Token 上的实时值一律取其代表成员的值，以确保同一等价类的成员保持
    Token 完全一致（与药水槽位在 `_sctx_trailing` 中的做法相同）：诚实合并键
    不会看到按实例区分的实时值（如牌堆中某张牌本回合获得的 Sly，或 Ironclad
    战斗中的本回合免费 star 消耗；其他角色会在 `env.combat_keys` 中按此拆分，
    GH #1407）。"""
    return [d.members[int(c)][0] for c in d.classes]


def _chars_trailing(
    xf: np.ndarray,
    s: np.ndarray,
    a0: int,
    snap: dict[str, Any],
    acts: list[dict[str, Any]],
    player: dict[str, Any],
    reps: list[int],
) -> None:
    """仅 "chars" 行才具备的尾部列（GH #1197，SCHEMA.md 13.2）：HAND / ACT_PLAY
    上的 star 消耗（取等价类代表成员的值，见 `_class_reps`）、STATE 上的回合计数器与
    Doom，以及遗物就绪状态（armed relics）。"""
    hand = snap["hand"]
    stars = _f(snap["player"].get("stars"))
    for i, ti in enumerate(np.flatnonzero(s[:a0] == SEC["HAND"])):
        if i < len(hand):
            xf[ti, XF["C_STAR_COST"] - NS_CONT] = _star_cost(hand[i], stars)
    for k in range(len(acts)):
        a = acts[reps[k]]
        if a.get("action") == "play" and s[a0 + k] == SEC["ACT_PLAY"]:
            i = int(a["card_index"])
            if 0 <= i < len(hand):
                xf[a0 + k, XF["C_STAR_COST"] - NS_CONT] = _star_cost(hand[i], stars)
    xf[0, XF["S_DISCARDS_TURN"] - NS_CONT] = _f(player.get("discards_this_turn")) / 10.0
    xf[0, XF["S_ATTACKS_TURN"] - NS_CONT] = _f(player.get("attacks_played_this_turn")) / 10.0
    xf[0, XF["S_PLAYER_DOOMED"] - NS_CONT] = TC.player_doomed(snap)
    relics = player.get("relics") or []
    for j, ti in enumerate(np.flatnonzero(s[:a0] == SEC["RELIC"])):
        if j < len(relics):
            xf[ti, XF["R_ARMED"] - NS_CONT] = float(bool(relics[j].get("armed")))


def _is_sly(card: dict[str, Any] | None) -> bool:
    """判断卡牌当前是否具有 Sly（固有关键词或本回合 Sly，见手牌的 `flags` 或牌堆牌的 `pile_flags`）。"""
    if not card:
        return False
    f = [*(card.get("flags") or []), *(card.get("pile_flags") or [])]
    return "sly" in f or "sly_turn" in f


def _chars_sctx(
    cont: np.ndarray,
    sec: np.ndarray,
    n_act: int,
    snap: dict[str, Any],
    acts: list[dict[str, Any]],
    reps: list[int],
    bv: Any,
    d_bv: dict[str, Any],
) -> None:
    """用实时计算结果覆盖 "chars" 行中 `cont`（`[T, 122]` float32）内 `combat_ctx`
    写入的 S_ctx 列（GH #1197，SCHEMA.md 13.5）：在 HAND 与 ACT_PLAY 上，由 `dmg_live`
    （`dmg x hits`，与 `combat_ctx` 缩放一致）写入 `DMG_PREV` 与 `T_DMG`，由 `blk_live`
    写入 `BLK_PREV`；在 ACT_CHOOSE 上写入 `SLY`。动作 Token 取其等价类代表成员的值
    （`_class_reps`）。`snap` 为 `live_snapshot`。`ppo.combat_ctx` 本身保持不动。"""
    s = sec.astype(np.int64)
    a0 = len(s) - n_act
    hand = snap["hand"]

    def card_cols(ti: int, c: dict[str, Any]) -> None:
        vals = [_dmg_live(v) for v in (c.get("dmg_live") or {}).values()]
        cont[ti, T.C_DMG_PREV] = (max(vals) if vals else 0.0) / 30.0
        cont[ti, T.C_BLK_PREV] = _f(c.get("blk_live")) / 20.0

    for i, ti in enumerate(np.flatnonzero(s[:a0] == SEC["HAND"])):
        if i < len(hand):
            card_cols(ti, hand[i])
    ch = snap.get("choice")
    pc_cards: list[Any] | None = None
    for k in range(len(acts)):
        ti = a0 + k
        a = acts[reps[k]]
        if s[ti] == SEC["ACT_PLAY"]:
            i = int(a["card_index"])
            if not 0 <= i < len(hand):
                continue
            card_cols(ti, hand[i])
            tix = a.get("target_index")
            if tix is not None and int(tix) < len(snap["enemies"]):
                v = (hand[i].get("dmg_live") or {}).get(str(int(tix)))
                cont[ti, T.C_T_DMG] = (_dmg_live(v) if v else 0.0) / 30.0
        elif s[ti] == SEC["ACT_CHOOSE"] and ch is not None:
            if pc_cards is None:
                pc = bv.pending_choice()
                pc_cards = (pc or {}).get("cards") or []
            opt = _at(pc_cards, int(a["selection"][0]))
            pile = (d_bv.get("deck") or {}).get(CT._PILES.get(str((opt or {}).get("pile")), ""))
            card = _at(pile, opt.get("index")) if opt and pile is not None else None
            cont[ti, T.C_SLY] = float(_is_sly(card))


def _choice_ench(pc_cards: list[Any], s: int, piles: dict[str, Any]) -> int:
    """获取待选项 `s`（对应牌堆中卡牌）的附魔 ID；`pc_cards` 为 `bv.pending_choice()["cards"]`。"""
    opt = _at(pc_cards, s)
    if not opt:
        return 0
    pile = piles.get(CT._PILES.get(str(opt.get("pile")), ""))
    card = _at(pile, opt.get("index")) if pile is not None else None
    return _vid("enchantment", _ench_name(card.get("enchantment"))) if card else 0


def _rare_apply(rare: Any, cat15: np.ndarray) -> np.ndarray:
    if rare is None:
        return cat15
    return rare.apply(cat15).astype(np.int16)


def encode_combat(d: Any, *, rare: Any = None, priv: bool = True, check: bool = True) -> Tok:
    """编码单次战斗决策的行（`d.is_combat`）。"""
    import sts2_rs

    bv, snap = d.bv, d.snap
    acts = d.obs_actions
    run = _Run(d)
    picked = combat_picks(snap, acts)
    d_bv = getattr(d, "d_bv", None)
    player = None
    if run_char(run):
        # 该行携带 "chars" 填充事件：仅在此处启用实时字段。
        if d_bv is None:
            d_bv = sts2_rs.state_to_dict(bv)
        player = d_bv.get("player") or {}
        snap = TC.live_snapshot(snap, bv, d_bv)
    buf, _deck, _ench = _head(d, run, snap, d.room, player)
    hcat, hcont, hsec, hflags = buf.arrays()
    # S04 为实时最大能量（本回合获得的 Pyre 立即计入）。
    rf = sts2_rs.rollout_features(bv, version=1, live_max_energy=True)
    tk = T.tokens(snap, acts, rf, "S_ctx")
    cat15 = tk["cat"]
    sec = tk["sec"]
    n_act = int(tk["n_act"])
    if player is not None:
        _chars_sctx(tk["cont"], sec, n_act, snap, acts, _class_reps(d), bv, d_bv)
    tele = fc = None
    g = _getter(bv, "telegraph")
    if g is not None:
        tele = g()
    g = _getter(bv, "peek_intents")
    if g is not None:
        fc = g(3)
    n_mem = len(acts)
    if n_act != n_mem:
        raise CT.SchemaError(f"S_ctx built {n_act} action tokens for {n_mem} members")
    xc, xf = _sctx_trailing(cat15, sec, n_act, d, snap, d_bv, picked, tele, fc, player)
    # 原地写入该行的数组：先写头部，再写 S_ctx 区块。
    t = len(sec)
    lo = len(hsec)
    n = lo + t
    cat = np.empty((n, N_CAT), np.int16)
    cat[:lo] = hcat
    # 此处赋值执行的转换与 `Encoder.encode` 中的 `astype` 调用完全一致
    # （`RareMap.apply` 的 int64 转为 int16；`T.f16` 的饱和 float16，此处所有 float16 列
    # 均采用该规则：异常大值饱和截断至 ±65504，绝不产生 inf）。
    cat[lo:, :NS_CAT] = cat15 if rare is None else rare.apply(cat15)
    cat[lo:, NS_CAT:] = xc
    cont = np.empty((n, N_CONT), np.float16)
    np.clip(hcont, -T.F16_MAX, T.F16_MAX, out=cont[:lo], casting="unsafe")
    np.clip(tk["cont"], -T.F16_MAX, T.F16_MAX, out=cont[lo:, :NS_CONT], casting="unsafe")
    np.clip(xf, -T.F16_MAX, T.F16_MAX, out=cont[lo:, NS_CONT:], casting="unsafe")
    secs = np.empty(n, np.int8)
    secs[:lo] = hsec
    secs[lo:] = sec
    flags = np.empty(n, np.uint8)
    flags[:lo] = hflags
    flags[lo:] = CT.TF_TEACHER
    reps = np.asarray([m[0] for m in d.members], np.int64)
    a0 = n - n_mem
    flags[a0:] |= CT.TF_OPTION | CT.TF_HIDDEN
    flags[a0 + reps] = CT.TF_TEACHER | CT.TF_OPTION | CT.TF_REP
    mem_class = _u16(d.classes)
    mem_tok = _u16(a0 + np.arange(n_mem))
    cls_tok = mem_tok[reps]
    tok = Tok(
        is_combat=True,
        dtype=int(d.dtype),
        cat=cat,
        cont=cont,
        sec=secs,
        tok_flags=flags,
        mem_tok=mem_tok,
        mem_class=mem_class,
        cls_tok=cls_tok,
        cls_kind=np.asarray([d.kinds[r] for r in reps], np.uint8),
        sctx_lo=lo,
        n_sctx=t,
        **_pool_arrays(buf),
    )
    if check:
        check_members_identical(tok, d.members)
    if priv:
        _priv(tok, d, rare)
    return tok


_KEEP_CAT = np.ones(N_CAT, bool)
_KEEP_CAT[_HAND_SLOT] = False


def check_members_identical(tok: Tok, members: list[list[int]]) -> None:
    """校验同一战斗等价类的成员除 `hand_slot` 外其余 Token 特征完全一致。"""
    if len(members) == len(tok.mem_tok):
        return
    mt = tok.mem_tok.astype(np.int64)
    ref = tok.cls_tok.astype(np.int64)[tok.mem_class.astype(np.int64)]
    dup = mt != ref
    a, b = mt[dup], ref[dup]
    if (tok.cat[a][:, _KEEP_CAT] != tok.cat[b][:, _KEEP_CAT]).any() or (
        tok.cont[a].view(np.uint16) != tok.cont[b].view(np.uint16)
    ).any():
        bad = [m for m in members if len(m) > 1]
        raise CT.SchemaError(f"members of one class tokenize differently: {bad}")


def _pool_arrays(buf: _Buf) -> dict[str, np.ndarray]:
    if not buf.pool_tok:
        return {}
    return {
        "pool_tok": np.asarray(buf.pool_tok, np.uint16),
        "pool_vid": np.asarray(buf.pool_vid, np.uint16),
        "pool_w": T.f16(np.asarray(buf.pool_w, np.float64)),
    }


# ── 战斗外（OOC） ────────────────────────────────────────────────────────


@lru_cache(maxsize=4)
def _card_types_canonical(version: str) -> dict[str, str]:
    """以 `ppo.vocab.canonical` 为键索引的 `combat_ctx.tokens.card_types(version)`
    （共 595 个键，在 v0.111.0 上无冲突）。"""
    from ppo.vocab import canonical

    return {canonical(k): v for k, v in T.card_types(version).items()}


def _card_type(cid: str) -> str:
    """在任意 ID 拼写格式下返回卡牌的 `card_type` 槽位名（未知时返回 "?"）：
    S_ctx 的查找表以注册表 ID（`STRIKE_IRONCLAD`）为键，而
    `master_deck_detailed()` 与供给选项则使用 PascalCase 命名卡牌
    （`StrikeIronclad`）。"""
    t = T._card_type(cid)
    if t != "?":
        return t
    import sts2_client

    from ppo.vocab import canonical

    return _card_types_canonical(sts2_client.GAME_VERSION).get(canonical(cid), "?")


def _card_cats(cat: np.ndarray, cid: Any, upgraded: Any, ench: Any) -> None:
    cat[T.S["upgraded"]] = _tslot("upgraded", "1" if upgraded else "0")
    cat[T.S["card_type"]] = _tslot("card_type", _card_type(str(cid)) if cid else "")
    cat[XC["X_ID_MAIN"]] = _vid("card", cid)
    cat[XC["X_ID_MOD"]] = _vid("enchantment", _ench_name(ench))


def _ench_amount(e: Any) -> float:
    if isinstance(e, (list, tuple)) and len(e) > 1:
        return _f(e[1])
    if isinstance(e, dict):
        return _f(e.get("amount"))
    return 0.0


def _deck_tokens(buf: _Buf, deck: list[Any], ench: list[Any], picked: Any = ()) -> None:
    """每种不同的 `(card, upgraded, enchantment)` 组合生成一个 DECK Token；
    进行中的选 N 张牌组选择界面里已被选中的牌（`picked`，主牌组索引位置，
    对应 "deck-select" 事件）会单独成组，并设置 K_PICKED。"""
    chosen = {int(i) for i in picked or ()}
    groups: dict[Any, int] = {}
    order: list[Any] = []
    for i, (cid, up) in enumerate(deck):
        e = ench[i] if i < len(ench) else None
        key = (str(cid), bool(up), _hashable(e), i in chosen)
        if key not in groups:
            groups[key] = 0
            order.append((key, e))
        groups[key] += 1
    for key, e in order:
        cat, cont = buf.new("DECK")
        _card_cats(cat, key[0], key[1], e)
        cont[CT.SCTX_C["ENCH_AMT"]] = _ench_amount(e) / 5.0
        cont[CT.SCTX_C["COUNT"]] = groups[key] / 5.0
        if key[3]:
            cont[XF["K_PICKED"]] = 1.0


def _map_nodes(fm: dict[str, Any]) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    for r in fm.get("rows") or []:
        for n in r:
            out[int(n["col"]), int(n["row"])] = n
    return out


def _kids(n: dict[str, Any]) -> list[tuple[int, int]]:
    return [(int(c["col"]), int(c["row"])) for c in n.get("children") or []]


def _route(
    nodes: dict[tuple[int, int], dict[str, Any]], boss_row: int
) -> dict[tuple[int, int], tuple[float, ...]]:
    """计算每个节点出发到达 Boss 的所有路径（含该节点自身）的统计摘要：
    最少/最多精英数、最少/最多休息处数、最多商店数、最多问号房数、
    到达首个休息处前的最少战斗数、距离 Boss 行的剩余行数。"""
    memo: dict[tuple[int, int], tuple[float, ...]] = {}
    for key in sorted(nodes, key=lambda k: -k[1]):
        n = nodes[key]
        typ = str(n.get("type"))
        e, r = float(typ == "Elite"), float(typ == "RestSite")
        sh, un = float(typ == "Shop"), float(typ in ("Unknown", "Event"))
        fight = float(typ in ("Monster", "Elite"))
        ks = [memo[k] for k in _kids(n) if k in memo]
        if ks:
            emin = e + min(k[0] for k in ks)
            emax = e + max(k[1] for k in ks)
            rmin = r + min(k[2] for k in ks)
            rmax = r + max(k[3] for k in ks)
            shm = sh + max(k[4] for k in ks)
            unm = un + max(k[5] for k in ks)
            f2r = 0.0 if r else fight + min(k[6] for k in ks)
        else:
            emin = emax = e
            rmin = rmax = r
            shm, unm = sh, un
            f2r = 0.0 if r else fight
        memo[key] = (emin, emax, rmin, rmax, shm, unm, f2r, float(boss_row - key[1]))
    return memo


def _paths_through(
    nodes: dict[tuple[int, int], dict[str, Any]], start: list[tuple[int, int]]
) -> dict[tuple[int, int], int]:
    """从当前节点出发途经每个节点的路径总数（前向计数）。"""
    cnt: dict[tuple[int, int], int] = {}
    for k in start:
        if k in nodes:
            cnt[k] = cnt.get(k, 0) + 1
    for key in sorted(nodes, key=lambda k: k[1]):
        c = cnt.get(key, 0)
        if not c:
            continue
        for k in _kids(nodes[key]):
            if k in nodes:
                cnt[k] = cnt.get(k, 0) + c
    return cnt


def _map_body(
    buf: _Buf, fm: dict[str, Any], moves: list[dict[str, Any]]
) -> dict[int, tuple[float, ...]]:
    """生成 MAPNODE Token（可达锥形区域，按最近行优先，最多 40 个）并返回
    每个可移动列的路线统计摘要。"""
    nodes = _map_nodes(fm)
    boss_row = _boss_row(fm)
    route = _route(nodes, boss_row)
    cur = fm.get("current_coord")
    if not cur:
        # 每一幕的第一步移动（GH #1616）：尚未停留在任何节点上，候选移动为起始节点的
        # 子节点（`next_map_children_cols`），因此视玩家位于第 0 行的唯一节点即起始节点。
        row0 = [k for k in nodes if k[1] == 0]
        if len(row0) == 1:
            cur = {"col": row0[0][0], "row": 0}
    cur_row = int(cur["row"]) if cur else -1
    if cur and (int(cur["col"]), cur_row) in nodes:
        start = _kids(nodes[int(cur["col"]), cur_row])
    else:
        start = [k for k in nodes if k[1] == cur_row + 1]
    paths = _paths_through(nodes, start)
    nxt = {int(a["col"]) for a in moves if a.get("action") == "move"}
    cone = sorted(paths, key=lambda k: (k[1], k[0]))[: CT.MAX_MAPNODES]
    for k in cone:
        n = nodes[k]
        cat, cont = buf.new("MAPNODE")
        cat[XC["X_ROOM"]] = CT.ROOM_ID[_ROOM_OF_NODE.get(str(n.get("type")), "unknown")]
        cat[XC["X_POS"]] = _pos(k[0])
        cont[XF["N_ROW_OFF"]] = (k[1] - cur_row) / 17.0
        cont[XF["N_COL"]] = k[0] / 6.0
        cont[XF["N_NEXT"]] = float(k[1] == cur_row + 1 and k[0] in nxt)
        cont[XF["N_PATHS"]] = math.log1p(paths[k]) / 5.0
    out = {}
    for col in nxt:
        st = route.get((col, cur_row + 1))
        if st is not None:
            out[col] = st
    return out


def _route_cols(cont: np.ndarray, st: tuple[float, ...]) -> None:
    for name, v in zip(
        (
            "M_ELITE_MIN",
            "M_ELITE_MAX",
            "M_REST_MIN",
            "M_REST_MAX",
            "M_SHOP_MAX",
            "M_UNKNOWN_MAX",
            "M_FIGHTS_TO_REST",
        ),
        st[:7],
        strict=True,
    ):
        cont[XF[name]] = v / 5.0
    cont[XF["M_ROWS_LEFT"]] = st[7] / 17.0


def _neow_relic(label: Any) -> int:
    """提取事件选项标签或 ID 中指代的遗物（Neow），若无则返回 0。"""
    v = V.load()
    for s in label:
        if s and v.has("relic", str(s)):
            return v.id("relic", str(s))
    return 0


def _option(
    buf: _Buf,
    d: Any,
    run: _Run,
    i: int,
    a: dict[str, Any],
    kind: int,
    deck_copies: Counter,
    route: dict[int, tuple[float, ...]],
    fm: dict[str, Any],
) -> None:
    """生成第 `i` 个选项（即其等价类的代表成员）的 Token。"""
    obs = run.obs
    name = CT.kind_name(kind)
    flags = CT.TF_OPTION | CT.TF_REP

    def card_opt(cid: Any, up: Any, ench: Any) -> tuple[np.ndarray, np.ndarray]:
        cat, cont = buf.new("OPT_CARD", flags)
        _card_cats(cat, cid, up, ench)
        cont[CT.SCTX_C["ENCH_AMT"]] = _ench_amount(ench) / 5.0
        cont[XF["K_DECK_COPIES"]] = deck_copies.get(str(cid), 0) / 5.0
        return cat, cont

    def deck_opt(deck_i: Any) -> tuple[np.ndarray, np.ndarray]:
        ent = _at(obs.get("deck") or run.deck(), deck_i)
        e = _at(obs.get("deck_enchantments") or [], deck_i)
        cid, up = (ent[0], ent[1]) if ent is not None else (None, False)
        return card_opt(cid, up, e)

    if name in ("PICK_CARD_REWARD", "PICK_CARD_BUNDLE"):
        idx = a["idx"]
        if name == "PICK_CARD_BUNDLE":
            pack = _at(obs.get("card_reward_bundles") or [], idx) or []
            cat, cont = card_opt(pack[0] if pack else None, False, None)
            cont[CT.SCTX_C["COUNT"]] = len(pack) / 5.0
        else:
            cat, cont = card_opt(
                _at(obs.get("card_reward_option_ids"), idx),
                _at(obs.get("card_reward_option_upgraded"), idx),
                _at(obs.get("card_reward_option_enchantments"), idx),
            )
    elif name == "SMITH_CARD":
        idx = a["idx"]
        ent = _at(obs.get("smith_options"), idx)
        cid, up = (ent[0], ent[1]) if isinstance(ent, (list, tuple)) else (ent, False)
        cat, cont = card_opt(cid, up, _at(obs.get("smith_option_enchantments"), idx))
    elif name == "REMOVE_DECK_CARD":
        idx = a["idx"]
        ent = _at(obs.get("card_removal_options"), idx)
        cid, up = (ent[0], ent[1]) if isinstance(ent, (list, tuple)) else (ent, False)
        cat, cont = card_opt(cid, up, _at(obs.get("card_removal_option_enchantments"), idx))
    elif name == "GRANT_DECK_CARD":
        idx = a["idx"]
        ent = _at(obs.get("card_grant_options"), idx)
        cid, up = (ent[0], ent[1]) if isinstance(ent, (list, tuple)) else (ent, False)
        cat, cont = card_opt(cid, up, _at(obs.get("card_grant_option_enchantments"), idx))
    elif name in ("UPGRADE_DECK_CARD", "TRANSFORM_DECK_CARD", "ENCHANT_DECK_CARD"):
        key = {
            "UPGRADE_DECK_CARD": "upgrade_select_deck_indices",
            "TRANSFORM_DECK_CARD": "transform_select_deck_indices",
            "ENCHANT_DECK_CARD": "enchant_select_deck_indices",
        }[name]
        cat, cont = deck_opt(_at(obs.get(key), a["idx"]))
    elif name == "SHOP_REMOVE_CARD":
        cat, cont = deck_opt(a["deck_idx"])
        cont[XF["O_PRICE"]] = _f((obs.get("shop") or {}).get("removal_cost")) / 300.0
    elif name in ("SHOP_BUY_CARD", "SHOP_BUY_RELIC", "SHOP_BUY_POTION"):
        shelf = {"SHOP_BUY_CARD": "cards", "SHOP_BUY_RELIC": "relics"}.get(name, "potions")
        items = {int(x["idx"]): x for x in (obs.get("shop") or {}).get(shelf) or []}
        e = items.get(int(a["idx"]), {})
        if name == "SHOP_BUY_CARD":
            cat, cont = card_opt(e.get("id"), e.get("upgraded"), e.get("enchantment"))
        else:
            reg = "relic" if name == "SHOP_BUY_RELIC" else "potion"
            cat, cont = buf.new("OPT_RELIC" if reg == "relic" else "OPT_POTION", flags)
            cat[XC["X_ID_MAIN"]] = _vid(reg, e.get("id"))
        cont[XF["O_PRICE"]] = _f(e.get("price")) / 300.0
    elif name in ("PICK_RELIC_REWARD", "PICK_BOSS_RELIC"):
        lst = obs.get("relic_reward_ids" if name == "PICK_RELIC_REWARD" else "boss_relic_options")
        cat, cont = buf.new("OPT_RELIC", flags)
        cat[XC["X_ID_MAIN"]] = _vid("relic", _at(lst, a.get("idx", 0)))
    elif name == "POTION_SWAP_DISCARD":
        cat, cont = buf.new("OPT_POTION", flags)
        cat[XC["X_ID_MAIN"]] = _vid("potion", _at(run.potions(), a["discard_slot"]))
    elif name in ("USE_POTION_OOC", "DISCARD_POTION"):
        # "ooc-potion" 填充事件（SCHEMA.md 第 14 节）：药水腰带上的药水。
        cat, cont = buf.new("RES_OPT_POTION_USE", flags)
        cat[XC["X_ID_MAIN"]] = _vid("potion", _at(run.potions(), a["potion_slot"]))
    elif CT.FILL_KIND_SECTION.get(kind) == CT.REWARD_SCREEN_SECTION:
        # "#1069" 填充事件（SCHEMA.md 第 17 节）：该选项领取或放弃的奖励，
        # 按奖励按钮上展示的内容编码。
        cat, cont = buf.new("RES_OPT_REWARD", flags)
        reg = _REWARD_REGISTRY.get(str(a.get("reward")))
        if reg is not None:
            cat[XC["X_ID_MAIN"]] = _vid(reg, a.get("id"))
        if a.get("reward") == "gold":
            cont[XF["O_PRICE"]] = _f(a.get("amount")) / 300.0
    elif name == "MOVE":
        cat, cont = buf.new("OPT_MOVE", flags)
        col = int(a["col"])
        nodes = _map_nodes(fm)
        cur_row = _cur_row(fm)
        n = nodes.get((col, cur_row + 1), {})
        cat[XC["X_ROOM"]] = CT.ROOM_ID[_ROOM_OF_NODE.get(str(n.get("type")), "unknown")]
        st = route.get(col)
        if st is not None:
            _route_cols(cont, st)
        cat[XC["X_KIND"]] = kind
        cat[XC["X_POS"]] = _pos(col)
        return
    elif name == "EVENT_CHOICE":
        idx = int(a["idx"])
        infos = obs.get("event_options")
        if infos is None:
            infos = run.f.event_option_infos()
        opt = _at(infos, idx) or {}
        cat, cont = buf.new("OPT_EVENT", flags)
        cat[XC["X_ID_MAIN"]] = _vid("event", _event_name(d, run))
        cat[XC["X_ID_MOD"]] = _neow_relic((opt.get("label"), opt.get("option_id")))
        # 诚实预览（SCHEMA.md §2.7）：获得遗物的选项其数值增益置为 0。
        for col, v in CT.event_delta_columns(opt).items():
            cont[XF[col]] = v
    elif name == "REST_OPTION":
        cat, cont = buf.new("OPT_REST", flags)
        opt = _at(_rest_options(run), a.get("idx", 0))
        rid = opt[0] if isinstance(opt, (list, tuple)) else opt
        cat[XC["X_ID_MAIN"]] = _vid("rest", rid) if rid else 0
    else:
        cat, cont = buf.new("OPT_FIXED", flags)
    cat[XC["X_KIND"]] = kind
    cat[XC["X_POS"]] = _pos(i)


def _rest_options(run: _Run) -> list[Any]:
    """读取 `rm.rest_site_options()`（绝不使用 `REST_OPTION_LABELS`：遗物提供的
    第三个休息选项会被错误贴标）。"""
    if "rest_site_options" in run.obs:
        return list(run.obs["rest_site_options"])
    return list(run.f.rest_site_options())


# 奖励界面选项对应的内容注册表，按 `available_actions()` 的 `reward` 字段映射。
_REWARD_REGISTRY: dict[str, str] = {"potion": "potion", "relic": "relic", "special_card": "card"}


def _offer(buf: _Buf, d: Any, run: _Run) -> None:
    """非动作选项的待供给内容：药水替换将获得的药水、附魔选择将施加的附魔、宝箱中的遗物。"""
    if d.dtype == DT["TREASURE_CHOICE"]:
        # "#1069" 填充事件（SCHEMA.md 第 17 节）：宝箱中装有的遗物。
        relic = next((a.get("id") for a in d.obs_actions if a.get("reward") == "chest_relic"), None)
        if relic:
            cat, _cont = buf.new("OFFER")
            cat[XC["X_KIND"]] = AK["COLLECT_TREASURE"]
            cat[XC["X_ID_MAIN"]] = _vid("relic", relic)
    elif d.dtype == DT["POTION_SWAP"]:
        pot = run.obs.get("pending_potion_swap")
        if pot is None:
            pot = run.f.pending_potion_swap
        if pot:
            cat, _cont = buf.new("OFFER")
            cat[XC["X_KIND"]] = AK["POTION_SWAP_DISCARD"]
            cat[XC["X_ID_MAIN"]] = _vid("potion", pot)
    elif d.dtype == DT["CARD_ENCHANT"]:
        e = run.obs.get("pending_enchantment")
        if e is None:
            e = run.read("pending_enchantment")
        if e:
            cat, _cont = buf.new("OFFER")
            cat[XC["X_KIND"]] = AK["ENCHANT_DECK_CARD"]
            cat[XC["X_ID_MAIN"]] = _vid("enchantment", _ench_name(e))


def encode_ooc(d: Any, *, priv: bool = True) -> Tok:
    """编码单次战斗外（OOC）决策的行。"""
    run = _Run(d)
    buf, deck, ench = _head(d, run, None, None)
    _deck_tokens(buf, deck, ench, run.obs.get("deck_select_picked_deck"))
    from . import factory

    rel_states = (run.read("relic_states") or []) if factory.fill_route_relic() else ()
    for j, r in enumerate(run.relics()):
        cat, cont = buf.new("RELIC")
        cat[XC["X_ID_MAIN"]] = _vid("relic", r)
        if j < len(rel_states):
            rs = rel_states[j]
            ctr = rs.get("counter")
            if ctr is not None:
                cont[CT.SCTX_C["R_CTR"]] = float(ctr) / 10.0
                cont[CT.SCTX_C["R_HAS"]] = 1.0
            if rs.get("is_wax"):
                cont[CT.SCTX_C["R_WAX"]] = 1.0
            if rs.get("is_melted"):
                cont[CT.SCTX_C["R_MELT"]] = 1.0
    for j, p in enumerate(run.potions()):
        if p:
            cat, _cont = buf.new("POTION")
            cat[XC["X_ID_MAIN"]] = _vid("potion", p)
            cat[XC["X_POS"]] = _pos(j)
    _offer(buf, d, run)
    fm = _static(run)["fm"]
    route = _map_body(buf, fm, d.obs_actions) if d.dtype == DT["MAP"] else {}
    copies: Counter = Counter(str(c) for c, _u in deck)
    reps = [m[0] for m in d.members]
    cls_tok = []
    for c, r in enumerate(reps):
        cls_tok.append(len(buf))
        _option(buf, d, run, c, d.obs_actions[r], d.kinds[r], copies, route, fm)
    cat, cont, sec, flags = buf.arrays()
    cls_tok_a = _u16(cls_tok)
    mem_class = _u16(d.classes)
    tok = Tok(
        is_combat=False,
        dtype=int(d.dtype),
        cat=cat,
        cont=T.f16(cont),
        sec=sec,
        tok_flags=flags,
        mem_tok=cls_tok_a[mem_class.astype(np.int64)],
        mem_class=mem_class,
        cls_tok=cls_tok_a,
        cls_kind=np.asarray([d.kinds[r] for r in reps], np.uint8),
        **_pool_arrays(buf),
    )
    if priv:
        _priv(tok, d, None)
    return tok


# ── PRIV（仅限 Value） ───────────────────────────────────────────────────


def _priv_arrays(d: Any, rare: Any) -> dict[str, np.ndarray]:
    """生成 PRIV_DRAW、PRIV_ENEMY 与 PRIV_RUN（最多 16 个）：按 `ROW_FIELDS` 命名返回
    该行的 PRIV 数组。通过 `d.priv()`（即 `PrivSource`）读取。"""
    p = d.priv() if hasattr(d, "priv") else None
    cs = p.true_state() if p is not None else getattr(d, "cs", None)
    pc: list[np.ndarray] = []
    pf: list[np.ndarray] = []
    ps: list[int] = []
    pool: list[tuple[int, int, float]] = []
    if cs is not None:
        _priv_draw(cs, rare, pc, pf, ps, _memo_key(d))
        _priv_enemy(cs, d.snap, pc, pf, ps)
    if p is not None:
        _priv_run(_Run(d), p, pc, pf, ps, pool)
    if len(ps) > CT.MAX_PRIV:
        raise CT.SchemaError(f"{len(ps)} PRIV tokens > {CT.MAX_PRIV}")
    # `np.concatenate` 会创建副本：PRIV_RUN 部分按楼层缓存。
    out = {}
    if ps:
        out["pcat"] = np.concatenate(pc).astype(np.int16, copy=False)
        out["pcont"] = np.concatenate(pf).astype(np.float16, copy=False)
        out["psec"] = np.asarray(ps, np.int8)
    else:
        out["pcat"] = np.zeros((0, N_CAT), np.int16)
        out["pcont"] = np.zeros((0, N_CONT), np.float16)
        out["psec"] = np.zeros(0, np.int8)
    if pool:  # 每个池化 PRIV Token 对应一条 (pos, vids, weights)
        out["ppool_tok"] = np.concatenate([np.full(len(v), pos, np.uint16) for pos, v, _ in pool])
        out["ppool_vid"] = np.concatenate([v for _, v, _ in pool])
        out["ppool_w"] = np.concatenate([w for _, _, w in pool])
    else:
        out["ppool_tok"] = np.zeros(0, np.uint16)
        out["ppool_vid"] = np.zeros(0, np.uint16)
        out["ppool_w"] = np.zeros(0, np.float16)
    return out


def _priv(tok: Tok, d: Any, rare: Any) -> None:
    for k, v in _priv_arrays(d, rare).items():
        setattr(tok, k, v)


def _priv_draw(cs: Any, rare: Any, pc: list, pf: list, ps: list, run: Any = None) -> None:
    """真实抽牌堆顶 10 张牌：沿用 #1081 的 priv 布局（`COUNT` = 排序位次）。`run` 为备忘录键。"""
    import sts2_rs

    g = _getter(cs, "true_draw_top")
    if g is not None:
        draw = list(g(CT.PRIV_DRAW_K))
    else:
        draw = sts2_rs.state_to_dict(cs)["deck"].get("draw_pile", [])[: CT.PRIV_DRAW_K]
    if not draw:
        return
    # 行数据依赖于 `rare`（持有引用并用 `is` 比较）以及当前构建版本的内容查找表（`luts`）。
    import sts2_client

    key = (rare, sts2_client.GAME_VERSION, draw)
    hit = _MEMO.get((run, "priv_draw"))
    if hit is not None and hit[0][0] is rare and hit[0][1] == key[1]:
        if hit[0][2] == draw:
            cat, cont = hit[1]
        else:
            cat, cont = _priv_draw_after(hit[0][2], *hit[1], draw, rare)
            _memo_put(run, "priv_draw", (key, (cat, cont)))
    else:
        cat, cont = _priv_draw_rows(draw, rare)
        _memo_put(run, "priv_draw", (key, (cat, cont)))
    pc.append(cat)
    pf.append(cont)
    ps.extend([SEC["PRIV_DRAW"]] * len(cat))


# PRIV_DRAW 行的位次列，按 `card_feats` 写入（float32 `rank / 5`）并由 `T.f16` 转换后的结果。
_DRAW_RANK = T.f16(np.asarray([(r + 1) / 5.0 for r in range(CT.PRIV_DRAW_K)], np.float32))


def _priv_draw_after(
    prev: list[dict[str, Any]],
    pcat: np.ndarray,
    pcont: np.ndarray,
    draw: list[dict[str, Any]],
    rare: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """基于上一次调用的 `prev` 增量构造 `draw` 的行：抽走 k 张牌后，旧窗口中从 k 开始的卡牌
    即新窗口中从 0 开始的卡牌，每张向前移动 k 个位次（同一张牌的行仅位次列不同），
    只需对新进入窗口的下方卡牌调用 `card_feats`。"""
    n = len(prev)
    for k in range(1, n):
        m = n - k
        if len(draw) >= m and draw[:m] == prev[k:]:
            cat = np.empty((len(draw), N_CAT), np.int16)
            cont = np.empty((len(draw), N_CONT), np.float16)
            cat[:m] = pcat[k:]
            cont[:m] = pcont[k:]
            cont[:m, T.C_COUNT] = _DRAW_RANK[:m]
            if len(draw) > m:
                cat[m:], cont[m:] = _priv_draw_rows(draw[m:], rare, start=m)
            return cat, cont
    return _priv_draw_rows(draw, rare)


def _priv_draw_rows(
    draw: list[dict[str, Any]], rare: Any, start: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """生成 `draw` 对应的 PRIV_DRAW 行，卡牌位次从 `start + 1` 起算。"""
    from ppo.combat_ctx.snapshot import _card

    b = T._Builder(T.vocab())
    for r, c in enumerate(draw):
        cat, cont = b.new("DRAW_TOP")
        T.card_feats(b, cat, cont, _card(c), float(start + r + 1))
    raw = b.cat_rows()
    k = len(raw)
    L = luts()
    cat = np.zeros((k, N_CAT), np.int16)
    cat[:, :NS_CAT] = _rare_apply(rare, raw)
    cat[:, XC["X_ID_MAIN"]] = L["card"][raw[:, T.S["card"]]]
    cat[:, XC["X_ID_MOD"]] = L["enchantment"][raw[:, T.S["enchantment"]]]
    cont = np.zeros((k, N_CONT), np.float16)
    cont[:, :NS_CONT] = T.f16(b.cont_rows())
    return cat, cont


def _priv_enemy(cs: Any, snap: dict[str, Any] | None, pc: list, pf: list, ps: list) -> None:
    """为每个存活敌人编码真实的后续三次行动（WP-ENG-1 `peek_intents(3)`）。"""
    g = _getter(cs, "peek_intents")
    if g is None:
        return
    fc = g(3)
    enemies = (snap or {}).get("enemies") or []
    for j, steps in enumerate(list(fc)[: CT.PRIV_ENEMY_K]):
        if not steps or _dead(enemies, j):
            continue
        row = _ABSENT_CAT.copy()
        row[T.S["enemy_slot"]] = _tslot("enemy_slot", str(j))
        kind = enemies[j]["kind"] if j < len(enemies) else None
        for col, st in zip(("X_ID_MAIN", "X_ID_MOD", "X_ID_REL"), steps, strict=False):
            mid = st.get("move_id")
            row[XC[col]] = _vid("move", f"{kind}.{mid}") if mid and kind else 0
        row[XC["X_ID_AUX"]] = _vid("monster", kind) if kind else 0
        pc.append(row[None])
        pf.append(np.zeros((1, N_CONT), np.float16))
        ps.append(SEC["PRIV_ENEMY"])


_ROOM_COUNT_TYPES = (
    ("P_ROOMS_SHOP", "Shop"),
    ("P_ROOMS_REST", "RestSite"),
    ("P_ROOMS_TREASURE", "Treasure"),
)


def _priv_run(run: _Run, p: Any, pc: list, pf: list, ps: list, pool: list) -> None:
    """本幕房间队列与后续幕的 Boss（`PrivSource.act_rooms`、`future`），
    随对局静态只读数据一同缓存。"""
    key = (run.act(), run.floor())
    st = _static_hit(run, key)
    pr = st.get("priv_run") if st is not None else None
    if pr is None:
        pr = _priv_run_static(p, run.act(), st["fm"] if st is not None else run.full_map())
        if st is not None:
            st["priv_run"] = pr
    row, f, vids, ws = pr
    pos = len(ps)
    pc.append(row)
    pf.append(f)
    ps.append(SEC["PRIV_RUN"])
    if len(vids):
        pool.append((pos, vids, ws))


def _rooms_record(x: Any, what: str) -> Mapping[str, Any]:
    """校验单幕的 `generated_rooms()` 记录（`contracts.PrivSource`）。若非 Mapping 则抛错：
    此前 env 的 `PrivSource` 曾误返回 `list(record)`（即键名列表），导致 PRIV_RUN 静默
    读出 0 个房间且无 Boss。"""
    if not isinstance(x, Mapping):
        raise CT.SchemaError(f"PrivSource.{what} is {type(x).__name__}, not a rooms record")
    return x


def _priv_run_static(
    p: Any, act: int, fm: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g = _rooms_record(p.act_rooms(), "act_rooms()")
    later = [_rooms_record(x, "future()[i]") for x in (p.future() or [])]
    row = _ABSENT_CAT.copy()
    f = np.zeros(N_CONT, np.float32)
    f[XF["P_ROOMS_MONSTER"]] = len(g.get("normal") or []) / 10.0
    f[XF["P_ROOMS_ELITE"]] = len(g.get("elite") or []) / 10.0
    f[XF["P_ROOMS_EVENT"]] = len(g.get("events_shuffled") or []) / 10.0
    # 商店、休息处与宝箱没有生成队列：直接统计本幕前方剩余节点数。
    cur = _cur_row(fm)
    ahead = Counter(x.get("type") for r in fm.get("rows") or [] for x in r if int(x["row"]) > cur)
    for col, typ in _ROOM_COUNT_TYPES:
        f[XF[col]] = ahead.get(typ, 0) / 10.0
    if later:
        row[XC["X_ID_MAIN"]] = _vid("encounter", later[0].get("boss"))
        if act < 3 and len(later) == 3 - act:
            row[XC["X_ID_REL"]] = _vid("encounter", later[-1].get("boss"))
            row[XC["X_ID_MOD"]] = _vid("encounter", later[-1].get("second_boss"))
    enc: Counter = Counter(
        _vid("encounter", e) for e in (g.get("normal") or []) + (g.get("elite") or [])
    )
    ent = [(vid, float(w)) for vid, w in enc.items() if vid]
    vids = np.asarray([v for v, _w in ent], np.uint16)
    ws = T.f16(np.asarray([w for _v, w in ent], np.float64))
    return row[None], T.f16(f)[None], vids, ws


class RunPriv:
    """面向录制对局（`decision_from_state`）的 `contracts.PrivSource` 实现：
    `act_rooms()` 返回本幕的 `generated_rooms()` 记录，`future()` 返回后续幕的记录，
    供 PRIV_RUN 读取后续 Boss（不读取后续幕地图）。"""

    __slots__ = ("_cs", "_rm")

    def __init__(self, cs: Any, rm: Any) -> None:
        self._cs = cs
        self._rm = rm

    def true_state(self) -> Any:
        return self._cs

    def act_rooms(self) -> Any:
        rooms = self._rm.generated_rooms()
        a = int(self._rm.act_index) - 1
        return rooms[a] if 0 <= a < len(rooms) else {}

    def future(self) -> Any:
        return list(self._rm.generated_rooms()[int(self._rm.act_index) :])


# ── 入口函数 ─────────────────────────────────────────────────────────────


def encode(d: Any, *, rare: Any = None, priv: bool = True) -> Tok:
    """生成单次决策的行数组，适用于类 `env.E2EDecision` 对象（包含 `rm`、`policy()`、
    `priv()`、战斗视图及 `sel`；`RecordedDecision` 即为此类对象）。`rare` 为战斗
    teacher 的 `RareMap`（为 None 时，S_ctx 内容槽位保留全量词表行索引）。
    `contracts.EnvDecision` 需经由维护战斗 IntentLog 的 `Tokenizer` 处理。"""
    if isinstance(d, CT.EnvDecision):
        raise TypeError("encode a contracts.EnvDecision with a tokens.Tokenizer")
    if d.is_combat:
        return encode_combat(d, rare=rare, priv=priv)
    return encode_ooc(d, priv=priv)


@dataclass(eq=False)
class _EnvView:
    """将 `contracts.EnvDecision` 适配为决策读取视图：包含 `honest_obs(d.obs)` 以及
    Tokenizer 的战斗视图（`bv`、`d_bv`、`snap`、`room`）。"""

    is_combat: bool
    dtype: int
    kinds: list[int]
    obs_actions: list[dict[str, Any]]
    classes: list[int]
    members: list[list[int]]
    sel: Any
    event_name: str | None
    run_obs: dict[str, Any] | None
    run_key: tuple[str, int]
    src: Any
    psrc: Any
    bv: Any = None
    d_bv: dict[str, Any] | None = None
    snap: dict[str, Any] | None = None
    room: str | None = None

    def policy(self) -> Any:
        return self.src

    def priv(self) -> Any:
        return self.psrc


def _members(member_class: list[int], n_classes: int) -> list[list[int]]:
    out: list[list[int]] = [[] for _ in range(n_classes)]
    for i, c in enumerate(member_class):
        out[c].append(i)
    return out


def fight_room(run: Any) -> str:
    """从 run facade 读取当前战斗房间类型（`monster`、`elite`、`boss`），
    与 env 的 `fight_room` 读取逻辑一致。"""
    room = (run.current_room() or {}).get("room_type")
    return room if room in ("monster", "elite", "boss") else "monster"


class Tokenizer:
    """WP3b 的 `contracts.Tokenizer`（SCHEMA.md §8.2），由 env 与 actor 驱动。

    每场战斗开始时调用 `reset_fight()`，每个战斗步（含强制步）在执行动作前调用
    `observe(policy)`，以维护该场战斗的 `IntentLog`（对应 #1081 的 `Encoder.observe`）。
    `encode(d)` 返回单行的 Policy 数组，`encode_priv(d)` 返回其 PRIV 数组，键名均遵循
    `ROW_FIELDS`；`encode` 绝不读取 `d.priv`。`rare` 为战斗 teacher 的 `RareMap`。

    仅通过 `contracts.honest_obs(d.obs)` 读取 `d.obs`，并通过 `d.policy.run()`
    （`contracts.POLICY_CALLS`）读取对局状态。
    """

    def __init__(self, rare: Any = None, *, check: bool = True) -> None:
        from ppo.combat_ctx.intent_log import IntentLog

        self.rare = rare
        self.check = check
        self._ilog_cls = IntentLog
        self._ilog = IntentLog()
        self._view: tuple[Any, dict[str, Any], dict[str, Any], str] | None = None
        self._t: dict[int, int] = {}
        self._last: tuple[Any, _EnvView, Tok | None] | None = None

    def reset_fight(self) -> None:
        self._ilog = self._ilog_cls()
        self._view = None

    def observe(self, policy: Any) -> None:
        import sts2_rs

        from ppo.combat_ctx.snapshot import snapshot_from_parts

        bv = policy.belief()
        d_bv = sts2_rs.state_to_dict(bv)
        room = fight_room(policy.run())
        snap = snapshot_from_parts(
            bv.corpse_intents(d_bv) or d_bv,  # GH #1835，与 env.snapshot_of 一致
            bv.card_damage_preview(),
            bv.card_block_preview(),
            bv.pending_choice(),
            room,
        )
        self._view = (bv, d_bv, self._ilog.observe(snap), room)

    def _env_view(self, d: Any) -> _EnvView:
        if self._last is not None and self._last[0] is d:
            return self._last[1]
        uid = int(d.run_uid)
        if int(d.t) < self._t.pop(uid, -1):
            # 该 uid 对应的对局重新开始：清除其对局静态缓存。
            clear_cache(("uid", uid))
        self._t[uid] = int(d.t)  # 重新插入：使字典按最久未使用（LRU）顺序排列
        if len(self._t) > _T_MAX:
            old = next(iter(self._t))
            del self._t[old]
            clear_cache(("uid", old))
        obs = CT.honest_obs(d.obs) if d.obs is not None else None
        view: tuple[Any, ...] = (None, None, None, None)
        if d.is_combat:
            bv = d.policy.belief()
            if self._view is None or self._view[0] is not bv:
                # 当前状态尚未调用 observe（调用方跳过了 env 钩子）：
                # 立即补调 observe；IntentLog 需要记录每一步。
                self.observe(d.policy)
            view = self._view  # type: ignore[assignment]
        classes = np.asarray(d.member_class).tolist()
        v = _EnvView(
            is_combat=bool(d.is_combat),
            dtype=int(d.dtype),
            kinds=np.asarray(d.kinds).tolist(),
            obs_actions=list(d.actions),
            classes=classes,
            members=_members(classes, len(d.rep)),
            sel=d.sel,
            event_name=d.event_name,
            run_obs=obs,
            run_key=("uid", uid),
            src=d.policy,
            psrc=d.priv,
            bv=view[0],
            d_bv=view[1],
            snap=view[2],
            room=view[3],
        )
        self._last = (d, v, None)
        return v

    def tok(self, d: Any) -> Tok:
        """生成该决策不含 PRIV 的 `Tok`（并缓存以供随后的 `encode_priv` 复用）。"""
        v = self._env_view(d)
        if self._last is not None and self._last[0] is d and self._last[2] is not None:
            return self._last[2]
        if v.is_combat:
            t = encode_combat(v, rare=self.rare, priv=False, check=self.check)
        else:
            t = encode_ooc(v, priv=False)
        self._last = (d, v, t)
        return t

    def encode(self, d: Any) -> dict[str, Any]:
        t = self.tok(d)
        return {
            "cat": t.cat,
            "cont": t.cont,
            "sec": t.sec,
            "tok_flags": t.tok_flags,
            "mem_tok": t.mem_tok,
            "mem_class": t.mem_class,
            "cls_tok": t.cls_tok,
            "cls_kind": t.cls_kind,
            "pool_tok": t.pool_tok,
            "pool_vid": t.pool_vid,
            "pool_w": t.pool_w,
            "sctx_lo": t.sctx_lo,
            "n_sctx": t.n_sctx,
        }

    def encode_priv(self, d: Any) -> dict[str, Any]:
        if d.priv is None:
            return _priv_arrays(_NoPriv(), self.rare)
        return _priv_arrays(self._env_view(d), self.rare)


class _NoPriv:
    snap = None


class SelectionTracker:
    """记录自授予界面打开以来 env 已执行的卡牌授予选择次数（CARD_GRANT 上的 `Selection.picked`），
    用于录制对局：请按顺序传入同一对局的每次决策。

    需要选择 k 张的卡牌授予会表现为 k 次决策，每次候选项列表都会因已选卡牌而缩小；
    Sea Glass 的可选网格同理。"""

    def __init__(self) -> None:
        self._key: Any = None
        self._n = 0
        self._last = 0

    def picked(self, run: Any, dtype: int) -> int:
        """`run` 为 run facade（需支持 `card_grant_options`、`act_index`、`total_floor`）。"""
        if dtype != DT["CARD_GRANT"]:
            self._key, self._n = None, 0
            return 0
        opts = len(run.card_grant_options())
        key = (int(run.act_index), int(run.total_floor()))
        if key == self._key and opts < self._last:
            self._n += self._last - opts
        elif key != self._key:
            self._n = 0
        self._key, self._last = key, opts
        return self._n


def _grant_selection(run: Any, kinds: list[int], picked: int) -> Any:
    return CT.Selection(
        min=int(run.pending_card_grant_min or 0),
        max=sum(1 for k in kinds if k == AK["GRANT_DECK_CARD"]),
        picked=picked,
        can_skip=AK["GRANT_CONFIRM"] in kinds,
    )


@dataclass(eq=False)
class RecordedDecision:
    """将录制状态（`ppo.e2e.recorder.State`）封装为类 `E2EDecision` 对象：
    包含 Tokenizer 需要读取的全部字段，并按 env 相同逻辑完成分类与去重
    （`env.merged_classes`、`env.classify_ooc` + `env.ooc_keys`）。"""

    rm: Any
    kind: str
    dtype: int
    kinds: list[int]
    actions: list[dict[str, Any]]
    obs_actions: list[dict[str, Any]]
    classes: list[int]
    members: list[list[int]]
    keys: list[str] = field(default_factory=list)
    sel: Any = CT.NO_SELECTION
    event_name: str | None = None
    cs: Any = None
    bv: Any = None
    d_bv: dict[str, Any] | None = None
    snap: dict[str, Any] | None = None
    room: str | None = None
    run_obs: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None

    @property
    def is_combat(self) -> bool:
        return self.kind == "combat"

    @property
    def n_classes(self) -> int:
        return len(self.members)

    def policy(self) -> Any:
        from .env import PolicySource

        return PolicySource(self.bv, self.obs_actions, self.rm)

    def priv(self) -> Any:
        return RunPriv(self.cs, self.rm)

    def env_decision(self, *, run_uid: int, t: int) -> Any:
        """将当前决策转换为 schema 定义的 `contracts.EnvDecision`（SCHEMA.md §8.1）。"""
        combat = self.is_combat
        return CT.make_decision(
            run_uid=run_uid,
            t=t,
            dtype=self.dtype,
            actions=self.obs_actions,
            kinds=self.kinds,
            keys=self.keys,
            policy=self.policy(),
            priv=self.priv(),
            sel=self.sel,
            event_name=self.event_name,
            obs=None if combat else self.run_obs,
            metrics=None if combat else (self.metrics or {}),
            fight_turn=int((self.snap or {}).get("round") or 1) if combat else 0,
        )


def decision_from_state(
    st: Any, tracker: SelectionTracker | None = None
) -> RecordedDecision | None:
    """从录制状态构造对应的决策对象；若仅有一个合并等价类则返回 None。
    `tracker` 用于统计卡牌授予的已选次数（需按顺序传入对局的每个状态）。"""
    import sts2_rs

    from ppo.env import classify_surface, metrics_snapshot, observe

    from . import env as E

    if st.cs is not None:
        cc = E.merged_classes(st.cs, room=st.room or "monster")
        sel = CT.NO_SELECTION
        if cc.dtype in CT.SELECTION_DTYPES:
            sel = E.combat_selection(st.bv.pending_choice(), cc.kinds)
        d = RecordedDecision(
            rm=st.rm,
            kind="combat",
            dtype=cc.dtype,
            kinds=cc.kinds,
            actions=st.cs.legal_actions(),
            obs_actions=cc.obs_actions,
            classes=cc.classes,
            members=cc.members,
            keys=list(cc.keys),
            sel=sel,
            cs=st.cs,
            bv=st.bv,
            d_bv=sts2_rs.state_to_dict(st.bv),
            snap=st.snap,
            room=st.room,
        )
        if tracker is not None:
            tracker.picked(None, cc.dtype)
    else:
        acts = st.actions
        obs = observe(st.rm, st.phase, classify_surface(st.phase, acts))
        dtype, kinds = E.classify_ooc(acts, st.rm, obs)
        keys = E.ooc_keys(acts, kinds, obs)
        cls, members = E.classes_from_keys(keys)
        sel = CT.NO_SELECTION
        if dtype == DT["CARD_GRANT"]:
            n = tracker.picked(st.rm, dtype) if tracker is not None else 0
            sel = _grant_selection(st.rm, kinds, n)
        elif tracker is not None:
            tracker.picked(st.rm, dtype)
        d = RecordedDecision(
            rm=st.rm,
            kind="ooc",
            dtype=dtype,
            kinds=kinds,
            actions=acts,
            obs_actions=acts,
            classes=cls,
            members=members,
            keys=list(keys),
            sel=sel,
            event_name=st.rm.current_event_name() if dtype in (DT["EVENT"], DT["NEOW"]) else None,
            run_obs=obs,
            metrics=metrics_snapshot(st.rm),
        )
    return d if len(d.members) > 1 else None
