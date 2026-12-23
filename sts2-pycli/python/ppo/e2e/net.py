"""`E2ENet`：端到端 student 网络（plan §5；精度设计见 §6）。

单个实体 Transformer 负责 Ironclad 整局游戏中的所有决策，涵盖战斗内与战斗外（OOC）。
其输入是由 `ppo.e2e.contracts` 冻结的 actor-to-learner 行批次（`ROW_FIELDS`）：每行包含
一组带有类别列 `cat`、连续列 `cont`、分区 `sec` 与标志位 `tok_flags` 的 token，以及合并后
的选项类别、摘要池（summary pools）和特权（PRIV）token。`to_batch` 会将这些行填充为
`TokenBatch`。

对于每个 token，student 读取以下各项之和：

* 末尾 `X_ID_MAIN`、`X_ID_MOD`、`X_ID_REL` 与 `X_ID_AUX` 列中的内容 ID，每列都在
  同一个共享 ID 表（4,096 x 256，第 0 行 = NONE，恒为零且永不训练）中查表，并乘以
  按列划分的增益向量（gain vector）。增益用于区分不同角色：同一个 token 中若出现同
  一注册表的两个 ID（例如 PRIV_RUN 中的三个 boss），直接相加会产生顺序歧义。honest
  路径的 `X_ID_AUX` 增益初始化为零，因为该列在 honest 路径中处于预留状态（即 RUNCTX
  的 encounter id，WP-ENG-1），除非本次启动已填充 WP-ENG-1（见下文 `filled`）；PRIV
  token 拥有各自的增益并全部初始化为 1，因为 PRIV_ENEMY 从一开始就填充了 `X_ID_AUX`。
* 对于池化摘要 token（pooled summary token），取其池内所有条目的 ID embedding（以及
  对应 content-prior 行）的加权均值，并乘以增益向量。
* 每个小类别列对应一个 embedding：`contracts.SCTX_STUDENT_SLOTS` 中的 S_ctx 槽位以及
  末尾的非 ID 列（`X_DTYPE`、`X_KIND`、`X_ROOM`、`X_POS` 与预留列）。缺失值（S_ctx 的
  PAD，末尾列的 0）不贡献任何值。student 从不读取 S_ctx 的内容槽位：它们存放的是战斗
  teacher 经过 RareMap 映射后的行（X-C）。
* 分区（section）embedding。
* 由 `cont` 加上 48 个 content-prior 列（`contracts.PRIOR_COLUMNS`，按 `X_ID_MAIN` 从
  冻结的 `[4096, 48]` buffer 中索引取出）组成的轻量数值 stem：先做 symlog，再经
  Linear -> SiLU -> Linear。前置不做跨列归一化，因此全零列不产生任何贡献。

预留输入初始时保持惰性（plan §4 "zero-init reserved slots"、SCHEMA.md section 2.12，
恒等规则 / identity rule）：每个预留连续列与每个 prior 列的第一层 stem 权重均为零；
预留类别列、预留分区、预留与备用 action kind 和 decision type 的 embedding 行、honest
路径的 `X_ID_AUX` 增益，以及 SCHEMA.md 指定的注册表块（`ZERO_ID_REGISTRIES`：encounters、
moves）对应的 ID 表行也都初始化为零。后续填充预留输入（通过 `contracts.FILL_EVENTS`
事件或 `E2ENet.set_prior`）在训练更新这些权重之前不会改变任何网络输出。若本次启动的
数据行已经携带某个 fill event，则不属于“后续填充”：`E2ENet(filled=...)`（对应 learner
的 `--filled`）会像 live 输入一样初始化该事件的输入，因此使用 `--filled '["WP-ENG-1"]'`
启动时，telegraph 与 forecast 的 stem 权重和 embedding 行、honest 路径的 `X_ID_AUX`
增益（置为 1）以及 encounter 与 move 的 ID 行都会按正常方式初始化。

带有 `TF_HIDDEN` 标志的 token（合并后的战斗选项类别中的非代表成员）会被丢弃：student
永远看不到它们，只有战斗 teacher 会读取。RUNCTX 是每行的第 0 个 token，充当状态 token。

主干（trunk）由 `n_layers` 个 pre-norm block 组成（RMSNorm；4 x 64 注意力头，经带
key-padding mask 的 `scaled_dot_product_attention`；SwiGLU 704；无偏置），且不使用
位置编码：token 集合是无序的。

输出头（Heads）：

* Policy：一个战斗 MLP 和一个 OOC MLP，输入 `[h_option; h_STATE; e_kind]`（类别代表
  token 与 RUNCTX token 的 trunk 输出，加上该选项 action kind 的 embedding，即 `cls_kind`，
  共 128 行；SCHEMA.md section 4）-> 256 -> 1，为每个合并选项类别输出一个 logit，经
  mask 后使用 fp32 输出投影与 log-softmax。decision type 决定选用哪个头（`is_combat`），
  并通过 `h_STATE`（RUNCTX 上的 `X_DTYPE`）传入。
* Value：在 `[trunk residual stream; PRIV tokens]` 上再叠加一个 block，然后在 RUNCTX
  位置读取 `V_combat` 和 `V_run` 两个头；两头均零初始化并在 fp32 下完成投影。

PRIV token 仅进入 value 模块，policy 路径绝不会接收它们：`E2ENet.policy` 只读取批次中
的 honest 字段，因此修改 PRIV 不会改变任何 logit（网络层面的 T14，plan §3.4）。

阀门开关（`NetConfig.valve`，plan §5）：开启后，value 模块通过 stop-gradient 读取 trunk，
同时 PRIV token embedding 也会被 detach，从而 value loss 不再训练 trunk、ID 表或各 stem。
它是一个配置标志而非 buffer：仅在 checkpoint 处变更，使用 Python bool 可保持编译图静态。

精度策略（plan §6）：权重始终保持 fp32；`bf16=True` 时，trunk、numeric stem 和各输出头
的隐藏层在 bf16 autocast 下运行，而 embedding 查表与池化、policy 输出投影、log-softmax、
value norm 和 value 投影则在 fp32 下运行。`NetConfig.fp32_heads` 还会让 policy heads 的
隐藏层也在 fp32 下运行（X-B 的回退方案，plan §9）。

token、option、PRIV 和 pool 的数量会填充到固定分桶（`LEN_BUCKETS`、`OPT_BUCKETS`、
`PRIV_BUCKETS`、`POOL_BUCKETS`），以使 `torch.compile` 仅需面对少量静态形状。`to_batch`
本身不用于编译。

推理服务可以跳过填充（#1097 S1-pad，learner 的 `--packed-serve`）：`to_packed` 将各行
的可见 token 紧挨排列成 `PackedBatch`，`E2ENet.forward_packed` 仅在这些真实 token 上
运行逐 token 层，按行通过 `Varlen` 计算注意力（CUDA 上 bf16 使用 flash varlen；fp32
使用填充版 `scaled_dot_product_attention`），仅在真实选项上运行输出头，且 value block
仅在 RUNCTX 上计算 query 和 MLP。在浮点舍入误差范围内输出一致；采用 eager 模式，仅限
推理。训练更新仍保留填充路径。
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import os
import pathlib
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache, lru_cache
from typing import Any, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from . import contracts as C

#: Checkpoint 格式标签（`save_checkpoint`）。
FORMAT = "ppo.e2e.net/2"
#: Token 数量分桶（contracts 范围：32-256）。
LEN_BUCKETS: tuple[int, ...] = tuple(C.TOKEN_BUCKETS)
#: 合并选项数量分桶；contracts 断言最多 64 个选项。
OPT_BUCKETS: tuple[int, ...] = (8, 16, 32, 64)
MAX_OPTIONS = C.MAX_OPTIONS
#: PRIV token 数量分桶；contracts 允许最多 16 个 PRIV token。
PRIV_BUCKETS: tuple[int, ...] = (C.MAX_PRIV,)
#: 每行池化 token 数量分桶：honest 行携带 5 个 summary token。
POOL_BUCKETS: tuple[int, ...] = (C.N_SUMMARY_TOKENS, 8, 16)
#: 每行池化 PRIV token 数量分桶（当没有 PRIV token 拥有池时为 0）。
PPOOL_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16)

#: 行批次的不规则（ragged）轴及其对应的每行计数字段。
AXES: dict[str, str] = {
    "tok": "n_tok",
    "mem": "n_mem",
    "cls": "n_classes",
    "priv": "n_priv",
    "pool": "n_pool",
    "ppool": "n_ppool",
}
_ID_NAMES = ("X_ID_MAIN", "X_ID_MOD", "X_ID_REL", "X_ID_AUX")
#: ID 表中初始行置零的注册表块（SCHEMA.md section 2.12）。
#: 注意：BOSS（`X_ID_MAIN`）与 PRIV_RUN 在启动时就会读取 encounter id，因此
#: 它们起初不携带信息，从零开始训练。
ZERO_ID_REGISTRIES: tuple[str, ...] = ("encounter", "move")
#: 使每个零初始化块变为 live 的 fill event：WP-ENG-1 的 encounter id（RUNCTX
#: `X_ID_AUX`）与 `peek_intents` 的 move id（PRIV_ENEMY）。若启动数据行已携带
#: 该事件（`E2ENet(filled=...)`），则按 live 行初始化对应块。
ZERO_ID_FILL: Mapping[str, str] = {"encounter": "WP-ENG-1", "move": "WP-ENG-1"}


# ── 输入布局（来自 contracts） ─────────────────────────────────────────────


@dataclass(frozen=True)
class Layout:
    """描述 student 读取哪些 `contracts` 列以及读取方式。

    `small_*` 描述小类别列：它们在 `cat` 中的列索引、表大小、缺失值以及是否处于
    live 状态（否则为预留列，零初始化）。拼接后的小类别表共享一个全零的第 0 行，
    随后每列各占一块，起始位置由 `small_offsets` 给出。

    `filled` 表示此布局视为 live 的 fill event（`contracts.FILL_EVENTS`）：若某个输入
    的状态为 `reserved:<event>` 且该事件在 `filled` 中，则按 live 处理（`layout(filled)`）；
    `prior_live` 对 content-prior 列（"content-prior"）含义相同。仅新建网络初始化时读取这些标志。
    """

    n_cat: int
    n_cont: int
    n_prior: int
    vocab_rows: int
    n_section: int
    n_dtype: int
    n_kind: int
    live_kinds: tuple[int, ...]
    live_dtypes: tuple[int, ...]
    cat_absent: tuple[int, ...]
    id_cols: tuple[int, ...]
    id_live: tuple[bool, ...]
    main_col: int
    small_cols: tuple[int, ...]
    small_sizes: tuple[int, ...]
    small_absent: tuple[int, ...]
    small_live: tuple[bool, ...]
    zero_cont: tuple[int, ...]
    reserved_sections: tuple[int, ...]
    filled: tuple[str, ...] = ()
    prior_live: bool = False

    @property
    def small_offsets(self) -> tuple[int, ...]:
        return tuple(1 + int(x) for x in np.cumsum((0, *self.small_sizes[:-1])))

    @property
    def small_rows(self) -> int:
        return 1 + sum(self.small_sizes)

    @property
    def stem_in(self) -> int:
        return self.n_cont + self.n_prior

    @property
    def zero_stem_cols(self) -> tuple[int, ...]:
        """初始权重置零的 stem 输入列：预留的 `cont` 列，以及未填充时的
        prior 列（"content-prior" fill event）。"""
        prior = () if self.prior_live else tuple(range(self.n_cont, self.n_cont + self.n_prior))
        return self.zero_cont + prior


def fill_key(filled: Iterable[str] = ()) -> tuple[str, ...]:
    """将 `filled` 规范化为排序后的 fill event 元组；若包含 `contracts.FILL_EVENTS`
    之外的事件则抛出 `contracts.SchemaError`。"""
    key = tuple(sorted({str(e) for e in filled}))
    bad = sorted(set(key) - set(C.FILL_EVENTS))
    if bad:
        raise C.SchemaError(f"unknown fill events {bad}")
    return key


def _live(status: str, filled: tuple[str, ...]) -> bool:
    """初始化时是否为 live：本身即为 live，或属于启动数据行已携带的 fill event 的预留项。"""
    return status == "live" or (
        status.startswith("reserved:") and status[len("reserved:") :] in filled
    )


def _fill_slots(kind: str, filled: tuple[str, ...]) -> frozenset[int]:
    """已声明的 fill event 所占用的 `kind`（"sections"、"cat"、"cont"）备用槽位
    （见 `contracts.FILL_SLOTS`："chars" 在此处指明其槽位，因为冻结表将其保留为 `reserved:spare`）。"""
    return frozenset(i for ev in filled for i in C.FILL_SLOTS.get(ev, {}).get(kind, ()))


def layout(filled: Iterable[str] = ()) -> Layout:
    """返回当前代码检出版本对应的 `contracts` `Layout`；指定 `filled` 时，返回
    启动数据行已携带这些 fill event 时的布局（`E2ENet(filled=...)`）。"""
    return _layout(fill_key(filled))


@lru_cache(maxsize=8)
def _layout(filled: tuple[str, ...]) -> Layout:
    slot = {s: i for i, s in enumerate(C.SCTX_SLOTS)}
    small: list[tuple[int, int, int, bool]] = [
        (slot[s], C.SCTX_TABLE_SIZES[s], C.SCTX_PAD[slot[s]], True) for s in C.SCTX_STUDENT_SLOTS
    ]
    for c in C.X_CAT:
        if c.name in _ID_NAMES:
            continue
        if c.size >= C.VOCAB_ROWS:
            raise AssertionError(f"{c.name}: a {c.size}-row column is not a small column")
        col = C.XC[c.name]
        small.append((col, c.size, 0, _live(c.status, filled) or col in _fill_slots("cat", filled)))
    x_cat = {c.name: c for c in C.X_CAT}
    return Layout(
        n_cat=C.N_CAT,
        n_cont=C.N_CONT,
        n_prior=C.N_PRIOR,
        vocab_rows=C.VOCAB_ROWS,
        n_section=C.N_SECTION,
        n_dtype=C.N_DTYPE,
        n_kind=C.N_ACTION_KIND,
        # fill event 也可指明其启用的备用 action kind 与预留 decision type
        # （`FILL_SLOTS`，"#1069"：奖励界面的相关类型）。
        live_kinds=tuple(
            sorted(
                k.id
                for k in C.ACTION_KINDS
                if k.id and (_live(k.status, filled) or k.id in _fill_slots("kinds", filled))
            )
        ),
        live_dtypes=tuple(
            sorted(
                d.id
                for d in C.DECISION_TYPES
                if d.id and (_live(d.status, filled) or d.id in _fill_slots("dtypes", filled))
            )
        ),
        cat_absent=tuple(int(x) for x in C.SCTX_PAD) + (0,) * len(C.X_CAT),
        id_cols=tuple(C.XC[n] for n in _ID_NAMES),
        id_live=tuple(_live(x_cat[n].status, filled) for n in _ID_NAMES),
        main_col=C.XC["X_ID_MAIN"],
        small_cols=tuple(s[0] for s in small),
        small_sizes=tuple(s[1] for s in small),
        small_absent=tuple(s[2] for s in small),
        small_live=tuple(s[3] for s in small),
        zero_cont=tuple(
            C.XF[c.name]
            for c in C.X_CONT
            if not _live(c.status, filled) and C.XF[c.name] not in _fill_slots("cont", filled)
        ),
        # 分区表中置零的行：预留分区，以及本次启动未声明的 fill event 对应的分区（"chars"：ALLY 与 ORB）。
        reserved_sections=tuple(
            sorted(
                (
                    C.RESERVED_SECTIONS
                    | {s for slots in C.FILL_SLOTS.values() for s in slots.get("sections", ())}
                )
                - _fill_slots("sections", filled)
            )
        ),
        filled=filled,
        prior_live="content-prior" in filled,
    )


def zero_id_rows(filled: Iterable[str] = ()) -> tuple[int, ...]:
    """初始置零的 ID 表行：当前检出版本内容 ID 表（`ppo.e2e.vocab`）中的
    `ZERO_ID_REGISTRIES` 块，剔除其对应 fill event（`ZERO_ID_FILL`）已在 `filled` 中的块。"""
    return _zero_id_rows(fill_key(filled))


@lru_cache(maxsize=8)
def _zero_id_rows(filled: tuple[str, ...]) -> tuple[int, ...]:
    from . import vocab as V

    v = V.load()
    return tuple(i for r in ZERO_ID_REGISTRIES if ZERO_ID_FILL[r] not in filled for i in v.block(r))


def current_vocab_sha256() -> str:
    """当前检出版本内容 ID 表的 sha256（即 `vocab_sha256` 标记）。"""
    from . import vocab as V

    return V.load().sha256


# ── 配置 ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class NetConfig:
    """`E2ENet` 的尺寸配置。默认值为 plan §5 的 6 x 256 网络；`n_layers=4`
    为 B-T0 基准变体。表尺寸与列集合由 `contracts`（`layout()`）决定；
    checkpoint 会记录 schema sha256。"""

    dim: int = 256
    n_layers: int = 6
    n_heads: int = 4
    ffn: int = 704
    num_hidden: int = 512
    head_hidden: int = 256
    value_layers: int = 1
    emb_std: float = 0.4
    valve: bool = False
    #: 也使用 fp32 运行 policy heads 的隐藏层（X-B 的回退方案，plan §9）。
    fp32_heads: bool = False
    #: 注意力 Q/K 逐头 RMSNorm（稳定长程 PPO 注意力 logits）。
    qk_norm: bool = False
    #: 注意力 G1 逐维 Sigmoid 门控（SDPA 输出后乘 `sigmoid(h @ W_g)`，消除 Attention Sink）。
    attn_gate: bool = False
    #: 追加到每条决策序列末尾的可学习空白思考卡（Think Tokens）数量；0 表示关闭。
    n_think: int = 0
    #: 循环深度潜空间思考三段式主干：Prelude -> Core(循环) -> Coda + x0 输入锚定。
    #: 当 `n_core > 0` 时启用，否则沿用原版 `n_layers` 层线性主干。
    n_prelude: int = 0
    n_core: int = 0
    n_coda: int = 0
    train_loops_min: int = 1
    train_loops_max: int = 4
    eval_loops: int = 4

    def __post_init__(self) -> None:
        if self.dim % self.n_heads:
            raise ValueError(f"dim {self.dim} is not a multiple of n_heads {self.n_heads}")
        if self.n_think < 0:
            raise ValueError(f"n_think must be >= 0, got {self.n_think}")
        if self.n_core > 0:
            if self.n_prelude < 0 or self.n_coda < 0:
                raise ValueError("n_prelude and n_coda must be >= 0")
            if self.train_loops_min < 1 or self.train_loops_max < self.train_loops_min:
                raise ValueError(
                    f"invalid train_loops [{self.train_loops_min}, {self.train_loops_max}]"
                )
            if self.eval_loops < 1:
                raise ValueError(f"eval_loops must be >= 1, got {self.eval_loops}")

    def to_dict(self) -> dict[str, Any]:
        """仅包含纯基础类型，便于 `torch.load(weights_only=True)` 读回。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> NetConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"unknown NetConfig fields {unknown}")
        return cls(**dict(d))


# ── 行批次（numpy） ───────────────────────────────────────────────────────


def _offsets(n: np.ndarray) -> np.ndarray:
    o = np.zeros(len(n) + 1, np.int64)
    np.cumsum(np.asarray(n, np.int64), out=o[1:])
    return o


def _ranges(starts: np.ndarray, lens: np.ndarray) -> np.ndarray:
    """将各区间 `[starts[i], starts[i] + lens[i])` 拼接后的扁平索引数组。"""
    lens = np.asarray(lens, np.int64)
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    cum = np.cumsum(lens) - lens
    return np.repeat(np.asarray(starts, np.int64) - cum, lens) + np.arange(total)


def select_rows(
    rb: Mapping[str, np.ndarray], idx: Sequence[int] | np.ndarray
) -> dict[str, np.ndarray]:
    """从行批次中抽取索引 `idx` 对应的行，构成一个新的行批次（副本）。

    行内索引（`mem_tok`、`cls_tok`、`pool_tok`、`ppool_tok`、`sctx_lo`）均相对于
    各自所在行，因此可直接保持不变。
    """
    idx = np.asarray(idx, np.int64)
    take = {}
    for axis, o in C.row_offsets(rb).items():
        take[axis] = _ranges(o[idx], o[idx + 1] - o[idx])
    return {
        f.name: (rb[f.name][idx] if f.axis == "row" else rb[f.name][take[f.axis]])
        for f in C.ROW_FIELDS
    }


def concat_rows(batches: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """将多个行批次首尾拼接（不规则布局按字段逐一拼接）。"""
    if not batches:
        return C.empty_row_batch()
    return {f.name: np.concatenate([b[f.name] for b in batches]) for f in C.ROW_FIELDS}


# ── 填充批次（torch） ─────────────────────────────────────────────────────


@dataclass
class TokenBatch:
    """经过填充的决策批次（位于同一设备上的 torch 张量）。

    Honest 字段（policy 仅读取这些字段）：`cat` `[B, T, N_CAT]` int64、`cont`
    `[B, T, N_CONT]` fp32、`sec` `[B, T]`、`pad` `[B, T]`（True 表示填充位）；
    池化字段 `pool_t` `[B, J]`（第 j 个池化 token 的位置）、`pool_ok` `[B, J]`
    与 `pool_cnt` `[B, J, VOCAB_ROWS]` fp32（按词表 ID 聚合的条目权重）；
    选项类别字段 `cls_pos` `[B, A]`（各类别代表 token 的位置）、`cls_kind` `[B, A]`
    （其 action kind）与 `opt_mask` `[B, A]`；以及 `dtype` `[B]` 和 `is_combat` `[B]`。
    每行的第 0 个 token 是 RUNCTX。仅用于 value 的字段：`pcat`、`pcont`、`psec`、
    `ppad` `[B, P, ...]` 以及 PRIV 池 `ppool_t`、`ppool_ok`、`ppool_cnt`。
    `n_real` 是真实行数；其后的行用于批次填充，各含一个 token 与一个选项，以保证不产生 NaN。
    """

    cat: torch.Tensor
    cont: torch.Tensor
    sec: torch.Tensor
    pad: torch.Tensor
    pool_t: torch.Tensor
    pool_ok: torch.Tensor
    pool_cnt: torch.Tensor
    cls_pos: torch.Tensor
    cls_kind: torch.Tensor
    opt_mask: torch.Tensor
    dtype: torch.Tensor
    is_combat: torch.Tensor
    pcat: torch.Tensor
    pcont: torch.Tensor
    psec: torch.Tensor
    ppad: torch.Tensor
    ppool_t: torch.Tensor
    ppool_ok: torch.Tensor
    ppool_cnt: torch.Tensor
    n_real: int

    def to(self, device: str | torch.device) -> TokenBatch:
        kw = {
            f.name: getattr(self, f.name).to(device, non_blocking=True)
            for f in dataclasses.fields(self)
            if f.name != "n_real"
        }
        return TokenBatch(**kw, n_real=self.n_real)

    @property
    def shape(self) -> tuple[int, int, int, int, int, int]:
        """`(B, T, A, P, J, Jp)`：`torch.compile` 所见的静态形状。"""
        return (
            int(self.cat.shape[0]),
            int(self.cat.shape[1]),
            int(self.cls_pos.shape[1]),
            int(self.pcat.shape[1]),
            int(self.pool_t.shape[1]),
            int(self.ppool_t.shape[1]),
        )


def bucket(n: int, buckets: Sequence[int] | None) -> int:
    """返回大于等于 `n` 的最小分桶大小；若超过最大分桶（或未提供分桶），则返回 `n` 本身。
    若 `n` 超过某分桶轴的上限，由其他位置负责抛出异常。"""
    if buckets:
        for b in buckets:
            if n <= b:
                return int(b)
    return int(n)


def _pool_slots(
    owner: np.ndarray, row_of: np.ndarray, n_rows: int, buckets: Sequence[int] | None
) -> tuple[np.ndarray, np.ndarray, int]:
    """分配池化槽位：返回 `(每条目的槽位, 每个池化 token 的 (row, j, owner), J)`。
    同一行内的池化 token 按 token 顺序依次分配槽位 0..。"""
    if len(owner) == 0:
        return np.zeros(0, np.int64), np.zeros((0, 3), np.int64), bucket(0, buckets)
    u, inv = np.unique(owner, return_inverse=True)
    urow = row_of[u]
    rank = np.arange(len(u)) - np.searchsorted(urow, urow, side="left")
    j = bucket(int(rank.max()) + 1, buckets)
    slot = urow[inv] * j + rank[inv]
    return slot, np.stack([urow, rank, u], 1), j


@lru_cache(maxsize=8)
def _compact_tables(dev: str) -> tuple[torch.Tensor, ...]:
    """位于设备 `dev` 上的 `contracts` 紧凑布局辅助表：各分区的 live 宽度与列索引
    （先 cat 后 cont），以及类别缺失值行。"""
    d = torch.device(dev)
    arrs = (
        np.asarray(C.COMPACT_AXES["ccat"][2], np.int64),
        C.LIVE_CAT_TABLE,
        np.asarray(C.COMPACT_AXES["ccont"][2], np.int64),
        C.LIVE_CONT_TABLE,
    )
    absent = np.asarray(layout().cat_absent, np.int16)
    return (
        *(torch.from_numpy(np.ascontiguousarray(x)).to(d) for x in arrs),
        torch.from_numpy(absent).to(d),
    )


@lru_cache(maxsize=1)
def _compact_widths_np() -> tuple[np.ndarray, np.ndarray]:
    """主机端各分区的 live 宽度表（cat / cont），用于 CPU 端预检避免 CUDA 隐式同步。"""
    return (
        np.asarray(C.COMPACT_AXES["ccat"][2], np.int64),
        np.asarray(C.COMPACT_AXES["ccont"][2], np.int64),
    )


def _dense_on(
    vals: torch.Tensor,
    sec: torch.Tensor,
    width: torch.Tensor,
    live: torch.Tensor,
    out: torch.Tensor,
    *,
    check_len: bool = True,
) -> torch.Tensor:
    """在设备上将紧凑数组 `vals`（逐 token 按序存放每个 token 的 live 列）
    散射（scatter）到稠密 `[T, columns]` 张量 `out` 中。"""
    w = width[sec]
    if check_len:
        tok = torch.repeat_interleave(w)
        if tok.shape[0] != vals.shape[0]:
            raise ValueError("compact arrays do not match the sections' live widths")
    else:
        # 调用方已在 CPU 端校验 `w.sum() == vals.shape[0]`；传 `output_size` 可彻底避免
        # CUDA `repeat_interleave` 内部的隐式 D2H `cudaStreamSynchronize`。
        tok = torch.repeat_interleave(w, output_size=int(vals.shape[0]))
    j = torch.arange(tok.shape[0], device=sec.device) - (torch.cumsum(w, 0) - w)[tok]
    out.view(-1)[tok * out.shape[1] + live[sec[tok], j]] = vals
    return out


class _PinnedStage:
    """Thread-safe ring of grow-only pinned host byte buffers guarded by per-slot
    CUDA events to avoid per-round/per-chunk `pin_memory()` (`cudaHostAlloc` +
    global lock) without ever overwriting an in-flight H2D DMA."""

    def __init__(self, slots: int = 24) -> None:
        self._bufs: list[torch.Tensor | None] = [None] * slots
        self._events: list[torch.cuda.Event | None] = [None] * slots
        self._pos = 0
        self._lock = threading.Lock()

    def upload(self, x: np.ndarray, dev: torch.device) -> torch.Tensor:
        arr = np.ascontiguousarray(x)
        h = torch.from_numpy(arr)
        nbytes = h.numel() * h.element_size()
        if nbytes == 0:
            return h.to(dev, non_blocking=True)
        with self._lock:
            idx = self._pos
            self._pos = (idx + 1) % len(self._bufs)
            ev = self._events[idx]
            if ev is not None:
                ev.synchronize()
            buf = self._bufs[idx]
            if buf is None or buf.numel() < nbytes:
                cap = max(nbytes, 65536)
                cap = ((cap + 4095) // 4096) * 4096
                buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
                self._bufs[idx] = buf
            view = buf[:nbytes].view(h.dtype).view(h.shape)
            view.copy_(h)
            out = view.to(dev, non_blocking=True)
            if ev is None:
                ev = torch.cuda.Event()
                self._events[idx] = ev
            ev.record()
            return out


_PINNED_STAGES: dict[tuple[str, bool], _PinnedStage] = {}
_PINNED_STAGES_LOCK = threading.Lock()


def pin_upload(
    x: np.ndarray, dev: torch.device, *, pinned: bool = True, reuse_stage: bool = True
) -> torch.Tensor:
    if not pinned:
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev, non_blocking=True)
    if not reuse_stage:
        return torch.from_numpy(np.ascontiguousarray(x)).pin_memory().to(dev, non_blocking=True)
    key = (str(dev), threading.current_thread() is threading.main_thread())
    st = _PINNED_STAGES.get(key)
    if st is None:
        with _PINNED_STAGES_LOCK:
            st = _PINNED_STAGES.get(key)
            if st is None:
                st = _PinnedStage()
                _PINNED_STAGES[key] = st
    return st.upload(x, dev)


_pin_upload = pin_upload


def dense_tokens(
    rb: Mapping[str, Any],
    device: str | torch.device,
    *,
    pin: bool = False,
    policy_only: bool = False,
) -> Mapping[str, Any]:
    """将紧凑行批次（`contracts.COMPACT_ROW_FIELDS`）的 `cat`、`cont`、`pcat` 和 `pcont`
    转换为设备 `device` 上的稠密张量：先上传紧凑数组（传输量仅为稠密版的十分之一），再在
    设备上展开，结果与 `contracts.dense_rows` 相同。稠密批次会原样返回。`to_batch` 和
    `to_packed` 会调用此函数，并对这类设备张量跳过主机端 ID 越界检查。
    `policy_only=True` 时完全跳过 PRIV token 的拼接、上传与散射。"""
    if not C.is_compact(rb):
        return rb
    L = layout()
    dev = torch.device(device)
    pinned = pin and dev.type == "cuda"

    def up(x: np.ndarray) -> torch.Tensor:
        return pin_upload(x, dev, pinned=pinned, reuse_stage=True)

    w_cat, live_cat, w_cont, live_cont, absent = _compact_tables(str(dev))
    w_cat_np, w_cont_np = _compact_widths_np()
    out = dict(rb)
    if policy_only:
        sec_np = np.asarray(rb["sec"], np.int64)
        n_tok = len(sec_np)
        n_cat_all = len(rb["ccat"])
        n_cont_all = len(rb["ccont"])
        if int(w_cat_np[sec_np].sum()) != n_cat_all or int(w_cont_np[sec_np].sum()) != n_cont_all:
            raise ValueError("compact arrays do not match the sections' live widths")
        secs = up(rb["sec"])
        vals = up(
            np.concatenate(
                [
                    np.asarray(rb["ccat"], np.int16),
                    np.ascontiguousarray(rb["ccont"], np.float16).view(np.int16),
                ]
            )
        )
        s = secs.to(torch.int64)
        cat = _dense_on(
            vals[:n_cat_all],
            s,
            w_cat,
            live_cat,
            absent.expand(n_tok, L.n_cat).clone(),
            check_len=False,
        )
        cont = _dense_on(
            vals[n_cat_all:].view(torch.float16),
            s,
            w_cont,
            live_cont,
            torch.zeros((n_tok, L.n_cont), dtype=torch.float16, device=dev),
            check_len=False,
        )
        out["cat"], out["cont"], out["sec"] = cat, cont, secs
        out["pcat"] = torch.zeros((0, L.n_cat), dtype=torch.int16, device=dev)
        out["pcont"] = torch.zeros((0, L.n_cont), dtype=torch.float16, device=dev)
        out["psec"] = torch.zeros(0, dtype=secs.dtype, device=dev)
        return out
    # 仅做两次上传（一次上传 sections，一次将四个紧凑数组合并为一个 16-bit 块上传），
    # 并对普通 token 与 PRIV token 合并后每个矩阵只做一次 scatter：单轮推理服务的主机开销
    # 主要来自细碎设备调用的次数，而非字节数。
    n_tok, n_cat, n_pcat = len(rb["sec"]), len(rb["ccat"]), len(rb["pccat"])
    n_cat_all = n_cat + n_pcat
    n_cont_all = len(rb["ccont"]) + len(rb["pccont"])
    sec_cat_np = np.concatenate([rb["sec"], rb["psec"]])
    sec_i64 = np.asarray(sec_cat_np, np.int64)
    if int(w_cat_np[sec_i64].sum()) != n_cat_all or int(w_cont_np[sec_i64].sum()) != n_cont_all:
        raise ValueError("compact arrays do not match the sections' live widths")
    secs = up(sec_cat_np)
    vals = up(
        np.concatenate(
            [
                np.asarray(rb["ccat"], np.int16),
                np.asarray(rb["pccat"], np.int16),
                np.ascontiguousarray(rb["ccont"], np.float16).view(np.int16),
                np.ascontiguousarray(rb["pccont"], np.float16).view(np.int16),
            ]
        )
    )
    s = secs.to(torch.int64)
    n = int(s.shape[0])
    cat = _dense_on(
        vals[:n_cat_all],
        s,
        w_cat,
        live_cat,
        absent.expand(n, L.n_cat).clone(),
        check_len=False,
    )
    cont = _dense_on(
        vals[n_cat_all:].view(torch.float16),
        s,
        w_cont,
        live_cont,
        torch.zeros((n, L.n_cont), dtype=torch.float16, device=dev),
        check_len=False,
    )
    out["cat"], out["pcat"] = cat[:n_tok], cat[n_tok:]
    out["cont"], out["pcont"] = cont[:n_tok], cont[n_tok:]
    out["sec"], out["psec"] = secs[:n_tok], secs[n_tok:]
    return out


@lru_cache(maxsize=1)
def _read_cols() -> tuple[np.ndarray, np.ndarray]:
    """网络会查表读取的 `cat` 列索引以及各自对应的表大小。"""
    L = layout()
    cols = np.asarray(L.id_cols + L.small_cols, np.int64)
    hi = np.asarray((L.vocab_rows,) * len(L.id_cols) + L.small_sizes, np.int64)
    return cols, hi


def _check_lookups(cat: Any, sec: Any, what: str) -> None:
    """检查主机端数组 `cat` 与 `sec` 中网络要查表的每个 ID 是否都在对应表范围内，
    否则抛出异常（越界 ID 会读到其他列的行，或在 CUDA 上触发 device-side assert）。
    设备张量会跳过此检查。"""
    L = layout()
    if isinstance(cat, np.ndarray) and len(cat):
        cols, hi = _read_cols()
        v = cat[:, cols]
        out = (v.min(0) < 0) | (v.max(0) >= hi)
        if out.any():
            bad = [int(c) for c in cols[out]]
            raise ValueError(f"to_batch: {what} ids outside their tables in columns {bad}")
    if isinstance(sec, np.ndarray) and len(sec) and not (0 <= sec.min() <= sec.max() < L.n_section):
        raise ValueError(f"to_batch: {what} section outside 0..{L.n_section - 1}")


@dataclass
class _Ix:
    """`_index` 计算出的行批次主机端索引数组（numpy）。"""

    b0: int
    flags: np.ndarray  # 每个 token 的 tok_flags
    vis: np.ndarray  # [n_tok total] student 可见掩码
    cv: np.ndarray  # cumsum(vis)：可见 token g 的紧排索引为 cv[g] - 1
    row_of_tok: np.ndarray
    newpos: np.ndarray  # 每个 token 在其所在行可见 token 中的新位置
    n_vis: np.ndarray  # [B] 每行的可见 token 数量
    nc: np.ndarray  # [B] 每行的合并选项类别数量
    row_of_cls: np.ndarray
    col_of_cls: np.ndarray
    g_cls: np.ndarray  # 每个类别代表 token 的全局 token 索引
    ck: np.ndarray  # 每个类别的 action kind
    g_pt: np.ndarray  # 每个池条目所属池化 token 的全局 token 索引
    npv: np.ndarray  # [B] 每行的 PRIV token 数量
    pv_off: np.ndarray
    row_of_pv: np.ndarray
    col_of_pv: np.ndarray
    g_ppt: np.ndarray  # 每个 PRIV 池条目所属池化 token 的全局 PRIV 索引


def _index(rb: Mapping[str, np.ndarray], *, policy_only: bool = False) -> _Ix:
    """`to_batch` 与 `to_packed` 共用的主机端索引计算，附带轻量结构检查（见 `to_batch`）。"""
    L = layout()
    nt = np.asarray(rb["n_tok"], np.int64)
    b0 = len(nt)
    if b0 == 0:
        raise ValueError("to_batch: no rows")
    flags = np.asarray(rb["tok_flags"])
    vis = C.student_mask(rb)
    t_off = _offsets(nt)
    row_of_tok = np.repeat(np.arange(b0), nt)
    cv = np.cumsum(vis)
    before = np.concatenate([[0], cv])[t_off[:-1]]  # 每行之前的可见 token 总数
    newpos = cv - 1 - before[row_of_tok]
    n_vis = np.concatenate([[0], cv])[t_off[1:]] - before
    if not vis[t_off[:-1]].all():
        raise ValueError("to_batch: token 0 (RUNCTX) of a row is hidden")

    nc = np.asarray(rb["n_classes"], np.int64)
    if int(nc.min()) < 1 or int(nc.max()) > MAX_OPTIONS:
        raise ValueError(f"to_batch: n_classes outside 1..{MAX_OPTIONS}")
    row_of_cls = np.repeat(np.arange(b0), nc)
    col_of_cls = np.arange(len(row_of_cls)) - np.repeat(_offsets(nc)[:-1], nc)
    g_cls = t_off[row_of_cls] + np.asarray(rb["cls_tok"], np.int64)
    if (np.asarray(rb["cls_tok"], np.int64) >= nt[row_of_cls]).any():
        raise ValueError("to_batch: a class token lies outside its row")
    if not vis[g_cls].all():
        raise ValueError("to_batch: a class representative is hidden")
    ck = np.asarray(rb["cls_kind"], np.int64)
    if len(ck) and int(ck.max()) >= L.n_kind:
        raise ValueError(f"to_batch: cls_kind outside 0..{L.n_kind - 1}")
    _check_lookups(rb["cat"], rb["sec"], "token")
    if not policy_only:
        _check_lookups(rb["pcat"], rb["psec"], "PRIV token")

    npool = np.asarray(rb["n_pool"], np.int64)
    row_of_pe = np.repeat(np.arange(b0), npool)
    ptok = np.asarray(rb["pool_tok"], np.int64)
    if (ptok >= nt[row_of_pe]).any():
        raise ValueError("to_batch: a pool entry's token lies outside its row")
    g_pt = t_off[row_of_pe] + ptok
    if len(g_pt) and not (vis[g_pt] & ((flags[g_pt] & C.TF_POOLED) != 0)).all():
        raise ValueError("to_batch: a pool entry's token is hidden or not TF_POOLED")
    vid_names = ("pool_vid",) if policy_only else ("pool_vid", "ppool_vid")
    for name in vid_names:
        vid = np.asarray(rb[name], np.int64)
        if len(vid) and (int(vid.min()) < 1 or int(vid.max()) >= L.vocab_rows):
            raise ValueError(f"to_batch: {name} outside 1..{L.vocab_rows - 1} (0 is NONE)")

    if policy_only:
        empty = np.zeros(0, np.int64)
        npv = np.zeros(b0, np.int64)
        pv_off = np.zeros(b0 + 1, np.int64)
        row_of_pv = col_of_pv = g_ppt = empty
    else:
        npv = np.asarray(rb["n_priv"], np.int64)
        if int(npv.max(initial=0)) > C.MAX_PRIV:
            raise ValueError(f"to_batch: more than {C.MAX_PRIV} PRIV tokens")
        pv_off = _offsets(npv)
        row_of_pv = np.repeat(np.arange(b0), npv)
        col_of_pv = np.arange(len(row_of_pv)) - pv_off[row_of_pv]
        nppool = np.asarray(rb["n_ppool"], np.int64)
        row_of_ppe = np.repeat(np.arange(b0), nppool)
        pptok = np.asarray(rb["ppool_tok"], np.int64)
        if (pptok >= npv[row_of_ppe]).any():
            raise ValueError("to_batch: a PRIV pool entry's token lies outside its row")
        g_ppt = pv_off[row_of_ppe] + pptok
    return _Ix(
        b0=b0,
        flags=flags,
        vis=vis,
        cv=cv,
        row_of_tok=row_of_tok,
        newpos=newpos,
        n_vis=n_vis,
        nc=nc,
        row_of_cls=row_of_cls,
        col_of_cls=col_of_cls,
        g_cls=g_cls,
        ck=ck,
        g_pt=g_pt,
        npv=npv,
        pv_off=pv_off,
        row_of_pv=row_of_pv,
        col_of_pv=col_of_pv,
        g_ppt=g_ppt,
    )


def to_batch(
    rb: Mapping[str, np.ndarray],
    device: str | torch.device = "cpu",
    *,
    len_buckets: Sequence[int] | None = LEN_BUCKETS,
    opt_buckets: Sequence[int] | None = OPT_BUCKETS,
    priv_buckets: Sequence[int] | None = PRIV_BUCKETS,
    pool_buckets: Sequence[int] | None = POOL_BUCKETS,
    ppool_buckets: Sequence[int] | None = PPOOL_BUCKETS,
    n_rows: int | None = None,
    check: bool = False,
    pin: bool = False,
) -> TokenBatch:
    """将行批次（`contracts.ROW_FIELDS`，numpy）转换为填充后的 `TokenBatch`。

    索引计算在主机端用 numpy 完成；扁平 token 数组仅上传一次，并在 `device` 上
    将 student 可见 token 散射到填充张量中（每次写入目标位置唯一，因此结果确定）。
    `cat`、`cont`、`sec`、`pcat`、`pcont` 与 `psec` 可以已是 `device` 上的 torch
    张量（例如在设备端解码行的服务端）；其余字段必须为 numpy。隐藏 token 会被丢弃，
    选项类别与池化 token 的索引也会随之重映射。每个轴按各自的分桶填充（`None` 表示
    取当前批次最大值）。若指定 `n_rows`，则用惰性行填充至该行数。`check=True` 会先
    运行 `contracts.validate_row_batch`（逐行 Python 循环）。`pin=True` 会在 CUDA
    设备上将主机数组暂存至锁页内存（pinned memory），避免上传等待已排队的 kernel
    （超过几 MB 的分页拷贝会产生同步等待；两种方式数值完全一致）。轻量结构检查始终
    会执行：token、选项类别和池索引位于所属行内，RUNCTX 和类别代表 token 均可见，
    池化 token 已打标，且网络需查表的所有主机端 ID 均位于对应表范围内。
    """
    if check:
        C.validate_row_batch(rb)
    L = layout()
    dev = torch.device(device)
    rb = dense_tokens(rb, dev, pin=pin)
    ix = _index(rb)
    b0, vis, newpos = ix.b0, ix.vis, ix.newpos
    row_of_tok, row_of_cls, col_of_cls = ix.row_of_tok, ix.row_of_cls, ix.col_of_cls
    b = max(b0, int(n_rows or 0))
    t = bucket(int(ix.n_vis.max()), len_buckets)
    a = bucket(int(ix.nc.max()), opt_buckets)
    cls_pos = np.zeros((b, a), np.int64)
    cls_kind = np.zeros((b, a), np.int64)
    opt_mask = np.zeros((b, a), bool)
    cls_pos[row_of_cls, col_of_cls] = newpos[ix.g_cls]
    cls_kind[row_of_cls, col_of_cls] = ix.ck
    opt_mask[row_of_cls, col_of_cls] = True
    opt_mask[b0:, 0] = True

    slot, pooled, j = _pool_slots(ix.g_pt, row_of_tok, b, pool_buckets)
    npv = ix.npv
    p = bucket(max(int(npv.max(initial=0)), 1), priv_buckets)
    row_of_pv, col_of_pv = ix.row_of_pv, ix.col_of_pv
    pslot, ppooled, jp = _pool_slots(ix.g_ppt, row_of_pv, b, ppool_buckets)

    pinned = pin and dev.type == "cuda"

    def up(x: np.ndarray | torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            y = x.to(dev, non_blocking=True)
        else:
            h = torch.from_numpy(np.ascontiguousarray(x))
            y = (h.pin_memory() if pinned else h).to(dev, non_blocking=True)
        return y if dtype is None else y.to(dtype)

    long = torch.int64
    absent = torch.tensor(L.cat_absent, dtype=long).to(dev, non_blocking=True)  # 避免流同步

    # Honest token：整块上传，在设备端筛选可见 token。
    dst = up(row_of_tok[vis] * t + newpos[vis])
    src = slice(None) if bool(vis.all()) else up(np.flatnonzero(vis))
    cat = absent.expand(b * t, L.n_cat).clone()
    cat[dst] = up(rb["cat"])[src].to(long)
    cont = torch.zeros((b * t, L.n_cont), dtype=torch.float32, device=dev)
    cont[dst] = up(rb["cont"])[src].float()
    sec = torch.zeros(b * t, dtype=long, device=dev)
    sec[dst] = up(rb["sec"])[src].to(long)
    pad = torch.ones(b * t, dtype=torch.bool, device=dev)
    pad[dst] = False
    pad = pad.view(b, t)
    pad[b0:, 0] = False

    pool_t = np.zeros((b, j), np.int64)
    pool_ok = np.zeros((b, j), bool)
    pool_t[pooled[:, 0], pooled[:, 1]] = newpos[pooled[:, 2]]
    pool_ok[pooled[:, 0], pooled[:, 1]] = True
    pool_cnt = torch.zeros((b * j, L.vocab_rows), dtype=torch.float32, device=dev)
    if len(slot):
        pool_cnt.index_put_(
            (up(slot), up(np.asarray(rb["pool_vid"]), long)),
            up(np.asarray(rb["pool_w"]), torch.float32),
            accumulate=True,
        )

    # PRIV token。
    pdst = up(row_of_pv * p + col_of_pv)
    pcat = absent.expand(b * p, L.n_cat).clone()
    pcont = torch.zeros((b * p, L.n_cont), dtype=torch.float32, device=dev)
    psec = torch.zeros(b * p, dtype=long, device=dev)
    ppad = torch.ones(b * p, dtype=torch.bool, device=dev)
    if len(row_of_pv):
        pcat[pdst] = up(rb["pcat"], long)
        pcont[pdst] = up(rb["pcont"], torch.float32)
        psec[pdst] = up(rb["psec"], long)
        ppad[pdst] = False
    ppool_t = np.zeros((b, jp), np.int64)
    ppool_ok = np.zeros((b, jp), bool)
    if len(ppooled):
        ppool_t[ppooled[:, 0], ppooled[:, 1]] = col_of_pv[ppooled[:, 2]]
        ppool_ok[ppooled[:, 0], ppooled[:, 1]] = True
    ppool_cnt = torch.zeros((b * jp, L.vocab_rows), dtype=torch.float32, device=dev)
    if len(pslot):
        ppool_cnt.index_put_(
            (up(pslot), up(np.asarray(rb["ppool_vid"]), long)),
            up(np.asarray(rb["ppool_w"]), torch.float32),
            accumulate=True,
        )

    dtype = np.zeros(b, np.int64)
    dtype[:b0] = np.asarray(rb["dtype"], np.int64)
    is_combat = np.zeros(b, bool)
    is_combat[:b0] = np.asarray(rb["is_combat"], bool)
    return TokenBatch(
        cat=cat.view(b, t, L.n_cat),
        cont=cont.view(b, t, L.n_cont),
        sec=sec.view(b, t),
        pad=pad,
        pool_t=up(pool_t),
        pool_ok=up(pool_ok),
        pool_cnt=pool_cnt.view(b, j, L.vocab_rows),
        cls_pos=up(cls_pos),
        cls_kind=up(cls_kind),
        opt_mask=up(opt_mask),
        dtype=up(dtype),
        is_combat=up(is_combat),
        pcat=pcat.view(b, p, L.n_cat),
        pcont=pcont.view(b, p, L.n_cont),
        psec=psec.view(b, p),
        ppad=ppad.view(b, p),
        ppool_t=up(ppool_t),
        ppool_ok=up(ppool_ok),
        ppool_cnt=ppool_cnt.view(b, jp, L.vocab_rows),
        n_real=b0,
    )


# ── 紧排批次（torch；推理服务路径） ────────────────────────────────────────


@dataclass
class PackedBatch:
    """供 `E2ENet.forward_packed`（推理服务）使用的无填充决策批次。

    所有行的 student 可见 token 紧挨排列：`cat` `[N, N_CAT]` int64、`cont`
    `[N, N_CONT]` fp32、`sec` `[N]`；第 `i` 行对应区间 `cu[i]:cu[i + 1]`
    （`cu` 为 int32 `[B + 1]`，最长行长度为 `max_len`），其 RUNCTX 为 token `cu[i]`。
    稀疏池化条目：`pool_tok` `[E]`（目标紧排 token 索引）、`pool_vid` `[E]`（词表 ID）
    与 `pool_wn` `[E]` fp32（按所属池化 token 权重和 `clamp(min=1.0)` 归一化后的条目权重）。
    选项类别按行优先排列：`cls_tok`（代表 token 的紧排索引）、`cls_kind`、`cls_row`
    以及 `cls_dst`（`row * A + column`，对应 `[B, A]` logits 中的位置），其中 `A`
    同 `to_batch` 一样取自 `OPT_BUCKETS`。另有 `dtype`、`is_combat` `[B]`。

    仅用于 value 的字段：紧挨排列的 PRIV token `pcat`、`pcont`、`psec` `[Np, ...]`
    及其稀疏池 `ppool_tok`、`ppool_vid`、`ppool_wn`；value 模块中每行的序列先放 honest token，
    再接 PRIV token，对应 `[N + Np]` 矩阵中的 `h_dst` 与 `p_dst`，偏移为 `vcu`（最长行
    长度为 `vmax_len`）。任何 policy 输入都不会读取 PRIV 字段。
    """

    cat: torch.Tensor
    cont: torch.Tensor
    sec: torch.Tensor
    cu: torch.Tensor
    max_len: int
    pool_tok: torch.Tensor
    pool_vid: torch.Tensor
    pool_wn: torch.Tensor
    cls_tok: torch.Tensor
    cls_kind: torch.Tensor
    cls_row: torch.Tensor
    cls_dst: torch.Tensor
    n_opt: int  # A：logits 的宽度
    dtype: torch.Tensor
    is_combat: torch.Tensor
    pcat: torch.Tensor
    pcont: torch.Tensor
    psec: torch.Tensor
    ppool_tok: torch.Tensor
    ppool_vid: torch.Tensor
    ppool_wn: torch.Tensor
    vcu: torch.Tensor
    vmax_len: int
    h_dst: torch.Tensor
    p_dst: torch.Tensor
    n_real: int
    cu_q: torch.Tensor | None = None
    max_q: int = 0
    pool_u: torch.Tensor | None = None
    pool_inv: torch.Tensor | None = None
    ppool_u: torch.Tensor | None = None
    ppool_inv: torch.Tensor | None = None


def _pooled(
    g: np.ndarray, vid: Any, w: Any, n_vocab: int, up: Callable[..., torch.Tensor], dev: Any
) -> tuple[np.ndarray, torch.Tensor]:
    """根据池条目所属的（全局）token `g` 构造池化 token：返回
    `(按序排列的所属 token, 对应的 [J, n_vocab] 条目权重)`。"""
    u, inv = np.unique(g, return_inverse=True)
    cnt = torch.zeros((len(u), n_vocab), dtype=torch.float32, device=dev)
    if len(g):
        cnt.index_put_(
            (up(inv.astype(np.int64)), up(np.asarray(vid), torch.int64)),
            up(np.asarray(w), torch.float32),
            accumulate=True,
        )
    return u, cnt


def _norm_pool_w(g: np.ndarray, w: Any) -> np.ndarray:
    """在主机端将稀疏池化条目权重按所属 token 权重和 `clamp(min=1.0)` 归一化。"""
    if len(g) == 0:
        return np.zeros(0, np.float32)
    pw = np.asarray(w, np.float64)
    g_i = np.asarray(g, np.int64)
    if int(g_i.min()) >= 0 and int(g_i.max()) < max(65536, len(g_i) * 4):
        denom = np.maximum(np.bincount(g_i, weights=pw), 1.0)
        return (pw / denom[g_i]).astype(np.float32)
    _, inv = np.unique(g_i, return_inverse=True)
    denom = np.maximum(np.bincount(inv, weights=pw), 1.0)
    return (pw / denom[inv]).astype(np.float32)


def to_packed(
    rb: Mapping[str, np.ndarray],
    device: str | torch.device = "cpu",
    *,
    opt_buckets: Sequence[int] | None = OPT_BUCKETS,
    pin: bool = False,
    policy_only: bool = False,
) -> PackedBatch:
    """将行批次（`contracts.ROW_FIELDS`，numpy）转换为 `PackedBatch`：与 `to_batch`
    具有相同的行、结构检查和选项宽度，但对 token、PRIV 和 pool 不做填充。
    `cat`、`cont`、`sec`、`pcat`、`pcont` 与 `psec` 可以是 `device` 上的 torch 张量；
    `pin` 含义与 `to_batch` 相同；`policy_only=True` 时跳过全部 PRIV 拷贝与分配。"""
    L = layout()
    dev = torch.device(device)
    rb = dense_tokens(rb, dev, pin=pin, policy_only=policy_only)
    ix = _index(rb, policy_only=policy_only)
    b, vis, cv = ix.b0, ix.vis, ix.cv
    a = bucket(int(ix.nc.max()), opt_buckets)
    pinned = pin and dev.type == "cuda"

    def up(x: np.ndarray | torch.Tensor, dtype: torch.dtype | None = None) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            y = x.to(dev, non_blocking=True)
        else:
            y = pin_upload(x, dev, pinned=pinned, reuse_stage=True)
        return y if dtype is None else y.to(dtype)

    long = torch.int64
    n_vis, npv = ix.n_vis, ix.npv
    cu = _offsets(n_vis)
    n_q = ix.nc + 1
    cu_q_np = _offsets(n_q)
    max_q = int(n_q.max()) if len(n_q) else 0
    pool_wn_np = _norm_pool_w(ix.g_pt, rb["pool_w"])
    pool_dst_np = cv[ix.g_pt] - 1 if len(ix.g_pt) else np.zeros(0, np.int64)
    if len(pool_dst_np):
        pool_u_np, pool_inv_np = np.unique(pool_dst_np, return_inverse=True)
    else:
        pool_u_np = np.zeros(0, np.int64)
        pool_inv_np = np.zeros(0, np.int64)
    if policy_only:
        parts = {
            "pool_tok": pool_dst_np,
            "pool_vid": rb["pool_vid"],
            "pool_u": pool_u_np,
            "pool_inv": pool_inv_np,
            "cu": cu,
            "cu_q": cu_q_np,
            "cls_tok": cv[ix.g_cls] - 1,
            "cls_kind": ix.ck,
            "cls_row": ix.row_of_cls,
            "cls_dst": ix.row_of_cls * a + ix.col_of_cls,
            "dtype": np.asarray(rb["dtype"], np.int64),
            "is_combat": np.asarray(rb["is_combat"], np.int64),
        }
        sizes = [len(v) for v in parts.values()]
        blk = up(np.concatenate([np.asarray(v, np.int64) for v in parts.values()]))
        got = dict(zip(parts, torch.split(blk, sizes), strict=True))
        pool_wn = (
            up(pool_wn_np) if len(pool_wn_np) else torch.zeros(0, dtype=torch.float32, device=dev)
        )
        empty_i64 = torch.zeros(0, dtype=long, device=dev)
        empty_f32 = torch.zeros(0, dtype=torch.float32, device=dev)
        src = slice(None) if bool(vis.all()) else up(np.flatnonzero(vis))
        return PackedBatch(
            cat=up(rb["cat"])[src].to(long),
            cont=up(rb["cont"])[src].float(),
            sec=up(rb["sec"])[src].to(long),
            cu=got["cu"].to(torch.int32),
            max_len=int(n_vis.max()),
            pool_tok=got["pool_tok"],
            pool_vid=got["pool_vid"],
            pool_wn=pool_wn,
            cls_tok=got["cls_tok"],
            cls_kind=got["cls_kind"],
            cls_row=got["cls_row"],
            cls_dst=got["cls_dst"],
            n_opt=a,
            dtype=got["dtype"],
            is_combat=got["is_combat"].bool(),
            pcat=torch.zeros((0, L.n_cat), dtype=long, device=dev),
            pcont=torch.zeros((0, L.n_cont), dtype=torch.float32, device=dev),
            psec=empty_i64,
            ppool_tok=empty_i64,
            ppool_vid=empty_i64,
            ppool_wn=empty_f32,
            vcu=torch.zeros(0, dtype=torch.int32, device=dev),
            vmax_len=0,
            h_dst=empty_i64,
            p_dst=empty_i64,
            n_real=b,
            cu_q=got["cu_q"].to(torch.int32),
            max_q=max_q,
            pool_u=got["pool_u"],
            pool_inv=got["pool_inv"],
        )

    vcu = _offsets(n_vis + npv)
    ppool_wn_np = _norm_pool_w(ix.g_ppt, rb["ppool_w"])
    if len(ix.g_ppt):
        ppool_u_np, ppool_inv_np = np.unique(ix.g_ppt, return_inverse=True)
    else:
        ppool_u_np = np.zeros(0, np.int64)
        ppool_inv_np = np.zeros(0, np.int64)
    vis_row = ix.row_of_tok[vis]
    # 将所有小索引数组合并为一个 int64 块一次性上传（稀疏池化条目替代原稠密 [J, 4096] 矩阵）。
    parts = {
        "pool_tok": pool_dst_np,
        "pool_vid": rb["pool_vid"],
        "pool_u": pool_u_np,
        "pool_inv": pool_inv_np,
        "ppool_tok": ix.g_ppt,
        "ppool_vid": rb["ppool_vid"],
        "ppool_u": ppool_u_np,
        "ppool_inv": ppool_inv_np,
        "cu": cu,
        "cu_q": cu_q_np,
        "vcu": vcu,
        "cls_tok": cv[ix.g_cls] - 1,
        "cls_kind": ix.ck,
        "cls_row": ix.row_of_cls,
        "cls_dst": ix.row_of_cls * a + ix.col_of_cls,
        "dtype": np.asarray(rb["dtype"], np.int64),
        "is_combat": np.asarray(rb["is_combat"], np.int64),
        "h_dst": vcu[vis_row] + ix.newpos[vis],
        "p_dst": vcu[ix.row_of_pv] + n_vis[ix.row_of_pv] + ix.col_of_pv,
    }
    sizes = [len(v) for v in parts.values()]
    blk = up(np.concatenate([np.asarray(v, np.int64) for v in parts.values()]))
    got = dict(zip(parts, torch.split(blk, sizes), strict=True))
    n_pool = len(pool_wn_np)
    wn_all = up(np.concatenate([pool_wn_np, ppool_wn_np]))
    pool_wn, ppool_wn = wn_all[:n_pool], wn_all[n_pool:]

    src = slice(None) if bool(vis.all()) else up(np.flatnonzero(vis))
    has_priv = bool(len(ix.row_of_pv))
    return PackedBatch(
        cat=up(rb["cat"])[src].to(long),
        cont=up(rb["cont"])[src].float(),
        sec=up(rb["sec"])[src].to(long),
        cu=got["cu"].to(torch.int32),
        max_len=int(n_vis.max()),
        pool_tok=got["pool_tok"],
        pool_vid=got["pool_vid"],
        pool_wn=pool_wn,
        cls_tok=got["cls_tok"],
        cls_kind=got["cls_kind"],
        cls_row=got["cls_row"],
        cls_dst=got["cls_dst"],
        n_opt=a,
        dtype=got["dtype"],
        is_combat=got["is_combat"].bool(),
        pcat=up(rb["pcat"], long)
        if has_priv
        else torch.zeros((0, L.n_cat), dtype=long, device=dev),
        pcont=up(rb["pcont"], torch.float32)
        if has_priv
        else torch.zeros((0, L.n_cont), dtype=torch.float32, device=dev),
        psec=up(rb["psec"], long) if has_priv else torch.zeros(0, dtype=long, device=dev),
        ppool_tok=got["ppool_tok"],
        ppool_vid=got["ppool_vid"],
        ppool_wn=ppool_wn,
        vcu=got["vcu"].to(torch.int32),
        vmax_len=int((n_vis + npv).max()),
        h_dst=got["h_dst"],
        p_dst=got["p_dst"],
        n_real=b,
        cu_q=got["cu_q"].to(torch.int32),
        max_q=max_q,
        pool_u=got["pool_u"],
        pool_inv=got["pool_inv"],
        ppool_u=got["ppool_u"],
        ppool_inv=got["ppool_inv"],
    )


_CUDA_CAP: dict[int, tuple[int, int]] = {}


def _cuda_capability(index: int) -> tuple[int, int]:
    cap = _CUDA_CAP.get(index)
    if cap is None:
        cap = torch.cuda.get_device_capability(index)
        _CUDA_CAP[index] = cap
    return cap


def flash_attn_ok(device: torch.device) -> bool:
    """判断 `varlen_attn`（FlashAttention）是否可在 `device` 上运行：要求为计算能力
    8.0 及以上（Ampere 及之后架构）的 CUDA GPU。更老的显卡（如 Pascal TITAN Xp、
    Turing RTX 20xx）会抛出 "FlashAttention only supports Ampere GPUs or newer"，
    因此 `"auto"` 注意力模式在这些设备上会走填充版 SDPA 路径。"""
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _cuda_capability(index) >= (8, 0)


class Varlen:
    """在紧排的多行序列上计算注意力（`cu_q`、`cu_k`：query 与 key 的 int32 行偏移；
    `max_q`、`max_k`：各自的最长行长度）。

    `mode="varlen"` 调用 `torch.nn.attention.varlen.varlen_attn`（FlashAttention：
    仅限 Ampere 及以上 CUDA GPU 且仅支持 bf16/fp16）；`"pad"` 将 q、k、v 散射为
    填充批次并带 key mask 调用 `scaled_dot_product_attention`，再把输出收集回来
    （支持任意设备与 dtype，也是 fp32 路径）；`"auto"` 在输入与 GPU 均满足条件
    （`flash_attn_ok`）时自动选择 varlen。两种模式均不触发主机同步。
    """

    def __init__(
        self,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        max_q: int,
        max_k: int,
        n_q: int,
        n_k: int,
        mode: str = "auto",
    ) -> None:
        if mode not in ("auto", "varlen", "pad"):
            raise ValueError(f"attention mode {mode!r}")
        self.cu_q, self.cu_k, self.max_q, self.max_k = cu_q, cu_k, int(max_q), int(max_k)
        self.n_q, self.n_k, self.mode = int(n_q), int(n_k), mode
        self._rc: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        self._cu_lists: tuple[list[int], list[int]] | None = None

    def _row_col(self, which: str) -> tuple[torch.Tensor, torch.Tensor]:
        if which not in self._rc:
            cu, n = (self.cu_q, self.n_q) if which == "q" else (self.cu_k, self.n_k)
            cu = cu.long()
            b = cu.shape[0] - 1
            row = torch.repeat_interleave(
                torch.arange(b, device=cu.device), cu.diff(), output_size=n
            )
            self._rc[which] = (row, torch.arange(n, device=cu.device) - cu[row])
        return self._rc[which]

    def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """`q` `[n_q, H, d]`、`k` 与 `v` `[n_k, H, d]` -> `[n_q, H, d]`。"""
        mode = self.mode
        if mode == "auto":
            ok = q.dtype in (torch.bfloat16, torch.float16) and flash_attn_ok(q.device)
            mode = "varlen" if ok else "pad"
        if mode == "varlen":
            from torch.nn.attention.varlen import varlen_attn

            return varlen_attn(q, k, v, self.cu_q, self.cu_k, self.max_q, self.max_k)
        if not q.is_cuda and not torch.compiler.is_compiling():
            if self._cu_lists is None:
                self._cu_lists = (self.cu_q.tolist(), self.cu_k.tolist())
            cu_q_l, cu_k_l = self._cu_lists
            out = q.new_empty(q.shape)
            for i in range(len(cu_q_l) - 1):
                qs, qe = cu_q_l[i], cu_q_l[i + 1]
                ks, ke = cu_k_l[i], cu_k_l[i + 1]
                if qe == qs:
                    continue
                qi = q[qs:qe].transpose(0, 1).unsqueeze(0)
                ki = k[ks:ke].transpose(0, 1).unsqueeze(0)
                vi = v[ks:ke].transpose(0, 1).unsqueeze(0)
                ai = F.scaled_dot_product_attention(qi, ki, vi)
                out[qs:qe] = ai.squeeze(0).transpose(0, 1)
            return out
        b = self.cu_q.shape[0] - 1
        rq, cq = self._row_col("q")
        rk, ck = self._row_col("k")
        qp = q.new_zeros((b, self.max_q, *q.shape[1:]))
        kp = k.new_zeros((b, self.max_k, *k.shape[1:]))
        vp = v.new_zeros((b, self.max_k, *v.shape[1:]))
        qp[rq, cq], kp[rk, ck], vp[rk, ck] = q, k, v
        n_k = self.cu_k.long().diff()
        keep = torch.arange(self.max_k, device=q.device)[None, :] < n_k[:, None]
        ap = F.scaled_dot_product_attention(
            qp.transpose(1, 2),
            kp.transpose(1, 2),
            vp.transpose(1, 2),
            attn_mask=keep[:, None, None, :],
        )
        return ap.transpose(1, 2)[rq, cq]


# ── 合成行数据（测试与基准测试用） ────────────────────────────────────────

# #1081 原生顺序下的 S_ctx 主体分区（SCHEMA.md section 2.1）。
_COMBAT_BODY = ("HAND", "DRAW_UNK", "DISCARD", "EXHAUST", "DRAW_TOP", "DRAW_BOT", "PLAY")
_COMBAT_BODY += ("RELIC", "POTION", "PPOWER", "ENEMY", "EPOWER", "EHIST")


def _token(rng: np.random.Generator, sec: str, **fixed: int) -> tuple[np.ndarray, np.ndarray]:
    """生成一个分区为 `sec` 的 token，随机填充其 live（非预留）列。"""
    L = layout()
    s = C.SEC[sec]
    live_cat, live_cont = C.SECTION_LIVE[s]
    cat = np.asarray(L.cat_absent, np.int16).copy()
    cont = np.zeros(C.N_CONT, np.float16)
    sizes = [C.SCTX_TABLE_SIZES[x] for x in C.SCTX_SLOTS] + [c.size for c in C.X_CAT]
    status = ["live"] * C.SCTX_N_CAT + [c.status for c in C.X_CAT]
    for col in live_cat:
        if status[col] != "live" or rng.random() < 0.15:
            continue
        hi = sizes[col] - 1 if col < C.SCTX_N_CAT else sizes[col]
        cat[col] = rng.integers(0 if col < C.SCTX_N_CAT else 1, hi)
    reserved = set(layout().zero_cont)
    for col in live_cont:
        if col in reserved:
            continue
        cont[col] = rng.standard_normal() * rng.choice([0.0, 0.3, 3.0, 30.0])
    for name, v in fixed.items():
        cat[C.XC[name]] = v
    return cat, cont


def _live_kinds(dt: int) -> list[int]:
    """返回指定 decision type 提供的 live action kind 列表（`DECISION_TYPES`）。"""
    return [k for k in C.DECISION_TYPES[dt].kinds if k in C.LIVE_ACTION_KINDS]


def _option_section(kind: int) -> str:
    """返回选项 token 的分区：优先取其 kind 对应的分区（`KIND_SECTION`），否则为 OPT_FIXED。"""
    return C.SECTIONS[C.KIND_SECTION.get(kind, C.SEC["OPT_FIXED"])]


def synthetic_row(
    rng: np.random.Generator,
    *,
    combat: bool,
    t: int = 0,
    priv: tuple[int, int] = (0, 16),
    body: tuple[int, int] = (8, 60),
    teacher: bool = False,
    ppool: bool = False,
) -> dict[str, np.ndarray]:
    """生成一个可通过 `validate_row_batch` 与 `check_compact_lossless` 校验的随机
    单行决策批次，严格遵循 SCHEMA.md section 2.1 的 token 顺序：RUNCTX、5 个池化
    摘要 token 与 1-2 个 BOSS token，随后（战斗场景）是由 STATE、主体 token 与每成员
    一个动作 token 组成的 S_ctx 块，并经 `contracts.merge_classes` 合并且隐藏非代表
    成员；或（OOC 场景）是主体 token 与每类别一个选项 token。decision type、其
    action kind 以及选项分区均来自 `contracts`（`DECISION_TYPES`、`KIND_SECTION`）。
    预留列保持缺失。"""
    toks: list[tuple[str, int, np.ndarray, np.ndarray]] = []

    def add(sec: str, flags: int = 0, **fixed: int) -> int:
        cat, cont = _token(rng, sec, **fixed)
        toks.append((sec, flags, cat, cont))
        return len(toks) - 1

    if combat:
        dname = "COMBAT_TURN" if rng.random() < 0.85 else "COMBAT_CHOICE"
    else:
        ooc = sorted(C.DECISION_TYPES[d].name for d in C.LIVE_DTYPES - C.COMBAT_DTYPES)
        dname = str(rng.choice(ooc))
    dt = C.DT[dname]
    runctx = add("RUNCTX", X_DTYPE=dt)
    if dname not in ("EVENT", "NEOW"):
        toks[runctx][2][C.XC["X_ID_MAIN"]] = 0  # 事件 ID：仅 EVENT 与 NEOW 行填充
    pool_tok: list[int] = []
    pool_vid: list[int] = []
    pool_w: list[float] = []
    for s in C.SUMMARY_SECTIONS:
        k = add(C.SECTIONS[s], C.TF_POOLED)
        n = int(rng.integers(0, 16))
        vids = rng.choice(np.arange(1, C.VOCAB_ROWS), n, replace=False)
        pool_tok += [k] * n
        pool_vid += [int(v) for v in vids]
        pool_w += [float(w) for w in rng.integers(1, 5, n)]
    for _ in range(int(rng.integers(1, C.MAX_BOSS_TOKENS + 1))):
        add("BOSS")
    n_body = int(rng.integers(body[0], body[1] + 1))
    sctx_lo = n_sctx = 0
    kinds_dt = _live_kinds(dt)
    if combat:
        n_cls = int(rng.integers(2, 13))
        keys = [str(i % n_cls) for i in range(n_cls)]
        keys += [str(int(rng.integers(0, n_cls))) for _ in range(int(rng.integers(0, 2 * n_cls)))]
        keys = [keys[i] for i in rng.permutation(len(keys))]
        mem_class, reps = C.merge_classes(keys)
        kinds = [int(rng.choice(kinds_dt)) for _ in range(len(reps))]
        sctx_lo = add("STATE", C.TF_TEACHER)
        for sec in sorted(rng.choice(_COMBAT_BODY, n_body), key=_COMBAT_BODY.index):
            add(str(sec), C.TF_TEACHER)
        rep_set = {int(r) for r in reps}
        mem_tok = []
        for m, c in enumerate(mem_class):
            kind = kinds[int(c)]
            flags = C.TF_TEACHER | C.TF_OPTION | (C.TF_REP if m in rep_set else C.TF_HIDDEN)
            mem_tok.append(add(_option_section(kind), flags, X_KIND=kind))
        n_sctx = len(toks) - sctx_lo
        mem_tok_a = np.asarray(mem_tok, np.uint16)
        cls_tok = mem_tok_a[reps]
        cls_kind = np.asarray(kinds, np.uint8)
    else:
        ooc_body = ("DECK", "RELIC", "POTION", "OFFER") + (("MAPNODE",) if dname == "MAP" else ())
        secs = sorted(rng.choice(ooc_body, n_body), key=ooc_body.index)
        n_map = 0
        for sec in secs:
            n_map += sec == "MAPNODE"
            if n_map <= C.MAX_MAPNODES or sec != "MAPNODE":
                add(str(sec))
        n_cls = int(rng.integers(2, 13))
        picks = [int(rng.choice(kinds_dt)) for _ in range(n_cls)]
        if len(kinds_dt) > 1 and len(set(picks)) == 1:  # 若存在多种 kind，至少保证出现第二种
            picks[-1] = kinds_dt[1] if picks[0] == kinds_dt[0] else kinds_dt[0]
        cls_tok = np.asarray(
            [add(_option_section(k), C.TF_OPTION | C.TF_REP, X_KIND=k) for k in picks], np.uint16
        )
        cls_kind = np.asarray(picks, np.uint8)
        extra = [int(rng.integers(0, n_cls)) for _ in range(int(rng.integers(0, n_cls)))]
        mem_class = np.asarray(sorted(list(range(n_cls)) + extra), np.uint16)
        mem_tok_a = cls_tok[mem_class]
    n_cls = len(cls_tok)
    n_priv = int(rng.integers(priv[0], priv[1] + 1))
    psecs = ["PRIV_RUN"] + ["PRIV_DRAW"] * min(n_priv - 1, C.PRIV_DRAW_K) if n_priv else []
    psecs += ["PRIV_ENEMY"] * (n_priv - len(psecs))
    ptoks = [_token(rng, s) for s in psecs]
    ppool_tok: list[int] = []
    ppool_vid: list[int] = []
    if ppool and n_priv:
        n = int(rng.integers(1, 6))
        ppool_tok = [0] * n
        ppool_vid = [int(v) for v in rng.choice(np.arange(1, C.VOCAB_ROWS), n, replace=False)]
    tsrc = (1 if combat else 2) if teacher else 0
    tprob = rng.dirichlet(np.ones(n_cls)).astype(np.float32) if teacher else None
    row: dict[str, Any] = {
        "run_uid": np.asarray([int(rng.integers(1, 2**62))], np.int64),
        "t": np.asarray([t], np.int32),
        "is_combat": np.asarray([combat]),
        "dtype": np.asarray([dt], np.uint8),
        "reward": np.asarray([0.0], np.float32),
        "done": np.asarray([False]),
        "bootstrap": np.asarray([False]),
        "actor": np.asarray([0], np.uint8),
        "logp_behav": np.asarray([-np.log(n_cls)], np.float32),
        "n_classes": np.asarray([n_cls], np.uint16),
        "action": np.asarray([int(rng.integers(0, n_cls))], np.uint16),
        "iter": np.asarray([0], np.int32),
        "v_behav": np.asarray([0.0], np.float32),
        "cell": np.asarray([C.CELL_NONE], np.uint8),
        "n_tok": np.asarray([len(toks)], np.int32),
        "n_mem": np.asarray([len(mem_tok_a)], np.uint16),
        "n_priv": np.asarray([n_priv], np.int32),
        "n_pool": np.asarray([len(pool_tok)], np.int32),
        "n_ppool": np.asarray([len(ppool_tok)], np.int32),
        "sctx_lo": np.asarray([sctx_lo], np.uint16),
        "n_sctx": np.asarray([n_sctx], np.uint16),
        "t_src": np.asarray([tsrc], np.uint8),
        "cat": np.stack([x[2] for x in toks]).astype(np.int16),
        "cont": np.stack([x[3] for x in toks]).astype(np.float16),
        "sec": np.asarray([C.SEC[x[0]] for x in toks], np.int8),
        "tok_flags": np.asarray([x[1] for x in toks], np.uint8),
        "mem_tok": np.asarray(mem_tok_a, np.uint16),
        "mem_class": np.asarray(mem_class, np.uint16),
        "cls_tok": np.asarray(cls_tok, np.uint16),
        "cls_kind": cls_kind,
        "tprob": tprob if tprob is not None else np.full(n_cls, np.nan, np.float32),
        "pcat": np.stack([x[0] for x in ptoks]).astype(np.int16)
        if ptoks
        else np.zeros((0, C.N_CAT), np.int16),
        "pcont": np.stack([x[1] for x in ptoks]).astype(np.float16)
        if ptoks
        else np.zeros((0, C.N_CONT), np.float16),
        "psec": np.asarray([C.SEC[s] for s in psecs], np.int8),
        "pool_tok": np.asarray(pool_tok, np.uint16),
        "pool_vid": np.asarray(pool_vid, np.uint16),
        "pool_w": np.asarray(pool_w, np.float16),
        "ppool_tok": np.asarray(ppool_tok, np.uint16),
        "ppool_vid": np.asarray(ppool_vid, np.uint16),
        "ppool_w": np.ones(len(ppool_tok), np.float16),
    }
    return row


def synthetic_row_batch(
    n: int, seed: int = 0, *, combat_share: float = 0.7, **kw: Any
) -> dict[str, np.ndarray]:
    """将 `n` 个随机决策（`synthetic_row`）拼接为一个行批次。"""
    rng = np.random.default_rng(seed)
    return concat_rows(
        [synthetic_row(rng, combat=bool(rng.random() < combat_share), t=i, **kw) for i in range(n)]
    )


# ── 网络模块 ──────────────────────────────────────────────────────────────


def symlog(x: torch.Tensor) -> torch.Tensor:
    """`sign(x) * log1p(|x|)`：零保持为零，大数值按对数压缩。"""
    return torch.sign(x) * torch.log1p(torch.abs(x))


class NumStem(nn.Module):
    """逐 token 执行 symlog -> Linear -> SiLU -> Linear，不做跨列归一化。"""

    def __init__(self, n_num: int, hidden: int, dim: int, zero_cols: Sequence[int] = ()) -> None:
        super().__init__()
        self.inp = nn.Linear(n_num, hidden)
        self.out = nn.Linear(hidden, dim)
        self.zero_columns(zero_cols)

    @torch.no_grad()
    def zero_columns(self, cols: Sequence[int]) -> None:
        """将 `cols` 对应的第一层权重置零。对于 tokenizer 一直留零的列，此操作不改变
        任何输出，并在该列后续被填充时保证网络从已有函数平滑起步。"""
        if len(cols):
            self.inp.weight[:, list(cols)] = 0.0

    def forward(self, num: torch.Tensor) -> torch.Tensor:
        return self.out(F.silu(self.inp(symlog(num.float()))))


class Block(nn.Module):
    """Pre-norm Transformer block：RMSNorm、Attention（可选 QK-Norm 与 G1 逐维门控）、RMSNorm、SwiGLU；无偏置。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        ffn: int,
        *,
        qk_norm: bool = False,
        attn_gate: bool = False,
    ) -> None:
        super().__init__()
        self.heads = heads
        hd = dim // heads
        self.n1 = nn.RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = nn.RMSNorm(hd) if qk_norm else None
        self.k_norm = nn.RMSNorm(hd) if qk_norm else None
        self.gate = nn.Linear(dim, dim, bias=False) if attn_gate else None
        self.out = nn.Linear(dim, dim, bias=False)
        self.n2 = nn.RMSNorm(dim)
        self.w1 = nn.Linear(dim, ffn, bias=False)
        self.v = nn.Linear(dim, ffn, bias=False)
        self.w2 = nn.Linear(ffn, dim, bias=False)
        self._serve_qg_w: torch.Tensor | None = None
        self._serve_wv_w: torch.Tensor | None = None

    @torch.no_grad()
    def refresh_serve_cache(self) -> None:
        """Pre-concatenate `qkv+gate` and `w1+v` weights in-place for eval serving."""
        if self.gate is not None:
            qg = torch.cat([self.qkv.weight.detach(), self.gate.weight.detach()], dim=0)
            if (
                self._serve_qg_w is not None
                and self._serve_qg_w.shape == qg.shape
                and self._serve_qg_w.device == qg.device
                and self._serve_qg_w.dtype == qg.dtype
            ):
                self._serve_qg_w.copy_(qg)
            else:
                self._serve_qg_w = qg
        else:
            self._serve_qg_w = None
        wv = torch.cat([self.w1.weight.detach(), self.v.weight.detach()], dim=0)
        if (
            self._serve_wv_w is not None
            and self._serve_wv_w.shape == wv.shape
            and self._serve_wv_w.device == wv.device
            and self._serve_wv_w.dtype == wv.dtype
        ):
            self._serve_wv_w.copy_(wv)
        else:
            self._serve_wv_w = wv

    def train(self, mode: bool = True) -> Block:
        if mode:
            self._serve_qg_w = None
            self._serve_wv_w = None
        return super().train(mode)

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.q_norm is not None:
            q = self.q_norm(q).to(q.dtype)
        if self.k_norm is not None:
            k = self.k_norm(k).to(k.dtype)
        return q, k

    def forward(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """`x` `[B, T, D]`；`keep` `[B, 1, 1, T]`，True 表示可被注意的 key。"""
        b, t, d = x.shape
        h1 = self.n1(x)
        q, k, v = self.qkv(h1).view(b, t, 3, self.heads, d // self.heads).unbind(2)
        q, k = self._apply_qk_norm(q, k)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=keep
        )
        a = a.transpose(1, 2).reshape(b, t, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h1))
        x = x + self.out(a)
        h = self.n2(x)
        return x + self.w2(F.silu(self.w1(h)) * self.v(h))

    def forward_packed(self, x: torch.Tensor, attn: Varlen) -> torch.Tensor:
        """在紧排 token `x` `[N, D]` 上执行 `forward`（行划分由 `attn` 给出）。"""
        n, d = x.shape
        h1 = self.n1(x)
        if self.gate is not None:
            qg_w = (
                self._serve_qg_w
                if (not self.training and self._serve_qg_w is not None)
                else torch.cat([self.qkv.weight, self.gate.weight], dim=0)
            )
            qg = F.linear(h1, qg_w)
            qkv, g = qg.split((3 * d, d), dim=-1)
        else:
            qkv = self.qkv(h1)
            g = None
        q, k, v = qkv.view(n, 3, self.heads, d // self.heads).unbind(1)
        q, k = self._apply_qk_norm(q, k)
        a = attn(q, k, v).reshape(n, d)
        if g is not None:
            a = a * torch.sigmoid(g)
        x = x + self.out(a)
        h = self.n2(x)
        wv_w = (
            self._serve_wv_w
            if (not self.training and self._serve_wv_w is not None)
            else torch.cat([self.w1.weight, self.v.weight], dim=0)
        )
        u, v_ff = F.linear(h, wv_w).chunk(2, dim=-1)
        return x + self.w2(F.silu(u) * v_ff)

    def forward_first(self, x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """仅计算 `forward` 在 token 0 处的输出 `[B, D]`：所有 token 都作为 key，
        仅 token 0 作为 query，且 MLP 也仅在 token 0 上运行。在浮点舍入误差内与
        `forward(x, keep)[:, 0]` 相同。"""
        b, t, d = x.shape
        hd = d // self.heads
        h1 = self.n1(x)
        w = self.qkv.weight
        kv = F.linear(h1, w[d:]).view(b, t, 2, self.heads, hd).unbind(2)
        q = F.linear(h1[:, :1], w[:d]).view(b, 1, self.heads, hd)
        q, k = self._apply_qk_norm(q, kv[0])
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), kv[1].transpose(1, 2), attn_mask=keep
        )
        a = a.reshape(b, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h1[:, 0]))
        y = x[:, 0] + self.out(a)
        return self._mlp_query(y)

    def forward_query(self, x: torch.Tensor, at: torch.Tensor, attn: Varlen) -> torch.Tensor:
        """仅计算 `forward_packed` 在指定位置 `at` 上的输出 `[len(at), D]`：
        所有 token 都作为 key，仅这些位置作为 query（`attn` 每行一个 query），
        且 MLP 仅在这些位置上运行。"""
        n, d = x.shape
        hd = d // self.heads
        h1 = self.n1(x)
        h1_at = h1[at]
        w = self.qkv.weight
        kv = F.linear(h1, w[d:]).view(n, 2, self.heads, hd).unbind(1)
        q = F.linear(h1_at, w[:d]).view(-1, self.heads, hd)
        q, k = self._apply_qk_norm(q, kv[0])
        a = attn(q, k, kv[1]).reshape(-1, d)
        if self.gate is not None:
            a = a * torch.sigmoid(self.gate(h1_at))
        y = x[at] + self.out(a)
        return self._mlp_query(y)

    def _mlp_query(self, y: torch.Tensor) -> torch.Tensor:
        """仅在 query token `y` 上执行 MLP 后半段。在 fp16 autocast 下改用 fp32 运行：
        已训练网络中 value head 在 RUNCTX 处的 MLP 输出会超过 fp16 上限 65504
        （在 1.150B 全角色网络上达到 8.1e4，见 GH #1535），而 trunk 仍保持在几百量级。
        每行仅有一个 token，因此 fp32 开销极小。"""
        dev = y.device.type
        if torch.is_autocast_enabled(dev) and torch.get_autocast_dtype(dev) == torch.float16:
            with torch.autocast(dev, enabled=False):
                y = y.float()
                h = self.n2(y)
                return y + self.w2(F.silu(self.w1(h)) * self.v(h))
        h = self.n2(y)
        if not self.training and self._serve_wv_w is not None:
            u, v_ff = F.linear(h, self._serve_wv_w).chunk(2, dim=-1)
            return y + self.w2(F.silu(u) * v_ff)
        return y + self.w2(F.silu(self.w1(h)) * self.v(h))


class PolicyHead(nn.Module):
    """`[h_option; h_STATE; e_kind] -> hidden -> 1`，拆分为三次矩阵乘法实现。

    `Linear([a; s; k])` 等价于 `a @ Wa + s @ Ws + k @ Wk`；state 部分每行只需
    计算一次，而非每个选项重复计算。`e_kind` 按选项给出（对应选项的 action kind）。
    输出投影在 fp32 下运行。
    """

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.opt = nn.Linear(dim, hidden)
        self.state = nn.Linear(dim, hidden, bias=False)
        self.kind = nn.Linear(dim, hidden, bias=False)
        self.out = nn.Linear(hidden, 1)
        nn.init.uniform_(self.out.weight, -0.01, 0.01)
        nn.init.zeros_(self.out.bias)

    def forward(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, e_kind: torch.Tensor
    ) -> torch.Tensor:
        z = F.silu(self.opt(h_opt) + self.kind(e_kind) + self.state(h_state)[:, None, :])
        with torch.autocast(z.device.type, enabled=False):
            return F.linear(z.float(), self.out.weight, self.out.bias).squeeze(-1)

    def forward_packed(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, e_kind: torch.Tensor, row: torch.Tensor
    ) -> torch.Tensor:
        """在紧排选项上执行 `forward`：`h_opt`、`e_kind` `[n, D]`，`h_state` `[B, D]`，
        `row` `[n]` 为每个选项所属的行号。返回 `[n]`。"""
        z = F.silu(self.opt(h_opt) + self.kind(e_kind) + self.state(h_state)[row])
        with torch.autocast(z.device.type, enabled=False):
            return F.linear(z.float(), self.out.weight, self.out.bias).squeeze(-1)


class ValueModule(nn.Module):
    """在 `[trunk residual stream; PRIV tokens]` 上叠加一个 block，然后在 RUNCTX
    （token 0）处读取 `V_combat` 与 `V_run`。两头均零初始化，且 norm 与投影在 fp32 下运行。"""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            Block(
                cfg.dim,
                cfg.n_heads,
                cfg.ffn,
                qk_norm=cfg.qk_norm,
                attn_gate=cfg.attn_gate,
            )
            for _ in range(cfg.value_layers)
        )
        self.norm = nn.RMSNorm(cfg.dim)
        self.v_combat = nn.Linear(cfg.dim, 1)
        self.v_run = nn.Linear(cfg.dim, 1)
        for head in (self.v_combat, self.v_run):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        x: torch.Tensor,
        pad: torch.Tensor,
        e_priv: torch.Tensor,
        ppad: torch.Tensor,
        *,
        return_hs: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        z = torch.cat([x, e_priv.to(x.dtype)], 1)
        keep = ~torch.cat([pad, ppad], 1)[:, None, None, :]
        for blk in self.blocks[:-1]:
            z = blk(z, keep)
        # 仅读取 RUNCTX，因此最后一个 block 只在 token 0 上计算 query 和 MLP。
        z0 = self.blocks[-1].forward_first(z, keep) if len(self.blocks) else z[:, 0]
        with torch.autocast(z0.device.type, enabled=False):
            hs = self.norm(z0.float())
            vc = F.linear(hs, self.v_combat.weight, self.v_combat.bias).squeeze(-1)
            vr = F.linear(hs, self.v_run.weight, self.v_run.bias).squeeze(-1)
        if return_hs:
            return vc, vr, hs
        return vc, vr

    def forward_packed(
        self,
        x: torch.Tensor,
        e_priv: torch.Tensor,
        pb: PackedBatch,
        mode: str = "auto",
        *,
        return_hs: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """在 `PackedBatch` 上执行 `forward`：每行先拼接其 honest residual stream
        （`x` `[N, D]`），再接其 PRIV token（`e_priv` `[Np, D]`），保持紧排。仅读取
        RUNCTX，因此最后一个 block 只在该位置计算 query 和 MLP。"""
        z = x.new_empty((x.shape[0] + e_priv.shape[0], x.shape[1]))
        z[pb.h_dst] = x
        z[pb.p_dst] = e_priv.to(x.dtype)
        b = pb.n_real
        nz = int(z.shape[0])
        at = pb.vcu[:-1].long()
        full = Varlen(pb.vcu, pb.vcu, pb.vmax_len, pb.vmax_len, nz, nz, mode)
        for blk in self.blocks[:-1]:
            z = blk.forward_packed(z, full)
        if len(self.blocks):
            one = torch.arange(b + 1, dtype=torch.int32, device=z.device)
            z0 = self.blocks[-1].forward_query(
                z, at, Varlen(one, pb.vcu, 1, pb.vmax_len, b, nz, mode)
            )
        else:
            z0 = z[at]
        with torch.autocast(z0.device.type, enabled=False):
            hs = self.norm(z0.float())
            vc = F.linear(hs, self.v_combat.weight, self.v_combat.bias).squeeze(-1)
            vr = F.linear(hs, self.v_run.weight, self.v_run.bias).squeeze(-1)
        if return_hs:
            return vc, vr, hs
        return vc, vr


class _SmallBagGemmBwd(torch.autograd.Function):
    """前向使用逐比特精确的 `F.embedding_bag`，反向使用计数矩阵 GEMM（`C^T @ grad_out`）：
    即使在 `torch.compile(dynamic=True)` 训练路径下也能避开 `embedding_bag` 反向的
    CUDA radix sort + segmented reduction，同时前向严格满足 X-B 精度要求且不额外保存 `C`。"""

    @staticmethod
    def forward(
        ctx: Any,
        idx: torch.Tensor,
        weight: torch.Tensor,
        disjoint_nonzero: bool = False,
        bf16_bwd: bool = False,
    ) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.n_rows = weight.shape[0]
        ctx.w_dtype = weight.dtype
        ctx.disjoint_nonzero = bool(disjoint_nonzero)
        ctx.bf16_bwd = bool(bf16_bwd)
        return F.embedding_bag(idx, weight, mode="sum", padding_idx=0)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[None, torch.Tensor, None, None]:
        (idx,) = ctx.saved_tensors
        # 仅在调用方保证非零索引列间互不相交（如 `E2ENet._lookups` 的 `small_cols`）且处于
        # BF16 autocast 时启用 bf16 非原子 `scatter_`；通用/fp32/fp16 路径保持精确累加。
        b_dtype = torch.bfloat16 if (ctx.bf16_bwd and idx.is_cuda) else ctx.w_dtype
        c = torch.zeros(idx.shape[0], ctx.n_rows, device=idx.device, dtype=b_dtype)
        if ctx.disjoint_nonzero:
            c.scatter_(1, idx, 1.0)
        else:
            c.scatter_add_(1, idx, torch.ones_like(idx, dtype=b_dtype))
        c[:, 0] = 0  # padding_idx=0：缺失列不参与训练
        return None, (c.t() @ grad_out.to(b_dtype)).to(ctx.w_dtype), None, None


def small_bag(
    idx: torch.Tensor,
    weight: torch.Tensor,
    *,
    disjoint_nonzero: bool = False,
    bf16_bwd: bool = False,
) -> torch.Tensor:
    """对 `idx` `[N, K]` 计算 `F.embedding_bag(idx, weight, mode="sum", padding_idx=0)` `[N, D]`。

    在 CUDA 需反传路径下通过 `_SmallBagGemmBwd` 保持前向与 `F.embedding_bag` 逐比特一致、
    反向改用计数矩阵 GEMM（`C^T @ grad`），避免 `embedding_bag` 反向排序与分段归约
    （GH #1550），同时在 `compile_serve` / 推理无梯度路径下零漂移。"""
    if not idx.is_cuda or not (torch.is_grad_enabled() and weight.requires_grad):
        return F.embedding_bag(idx, weight, mode="sum", padding_idx=0)
    return _SmallBagGemmBwd.apply(idx, weight, disjoint_nonzero, bf16_bwd)


class NetOut(NamedTuple):
    """`E2ENet.forward` 的输出，全部为 fp32。"""

    logits: torch.Tensor  # [B, A]，opt_mask 之外为 -inf
    logp: torch.Tensor  # [B, A]，合并选项类别上的 log-softmax（mask 之外为 -inf）
    v_combat: torch.Tensor  # [B]
    v_run: torch.Tensor  # [B]
    value: torch.Tensor  # [B]：战斗行取 v_combat，OOC 行取 v_run


#: `E2ENet` 中将 token 转换为 trunk 输入的顶层参数名：ID 表及其增益、小类别表与分区表
#: （X_CHAR、ALLY/ORB token 类型）、数值 stem（所有连续列）。当设置 `ScheduleCfg.lr_input`
#: 时对应优化器的 "input" 参数组（GH #1197 的 adapt 阶段）。
INPUT_ROOTS: tuple[str, ...] = (
    "id_gain",
    "priv_id_gain",
    "pool_gain",
    "ids",
    "small",
    "sec",
    "num",
)
#: trunk 侧的其余部分：所有 block、最终 norm 以及 policy 侧（仅输出头读取的 action-kind
#: embedding 与两个 policy head）。与 `INPUT_ROOTS` 及 "value" 合在一起覆盖全部参数
#: （由 `test_net` 固定检查）。
TRUNK_ROOTS: tuple[str, ...] = ("blocks", "norm", "kind", "head_combat", "head_ooc")


class E2ENet(nn.Module):
    """student 网络：共享 ID 表、各类 stem、trunk、policy heads 与 value 模块。

    参数命名约定：`value.` 下的一切参数属于 value 模块（优化器的 "value" 参数组，
    见 `ppo.e2e.algo.param_groups`）；其余全部属于 trunk 侧。
    """

    def __init__(
        self, cfg: NetConfig | None = None, *, seed: int | None = None, filled: Iterable[str] = ()
    ) -> None:
        """`filled`：本次启动数据行已携带的 fill event（`contracts.FILL_EVENTS`，对应
        learner 的 `--filled` 与 stamps 中的 `filled`）。这些事件对应的预留输入会按 live
        方式初始化（正常初始化、honest `X_ID_AUX` 增益置为 1、encounter 与 move 的 ID 行
        正常初始化）。仅影响初始化阶段：加载 state dict 会覆盖全部权重，因此 checkpoint
        生成后才填充的事件仍保留该 checkpoint 的零权重（恒等规则）。"""
        super().__init__()
        cfg = cfg or NetConfig()
        self.cfg = cfg
        self.layout = layout(filled)
        #: 是否在低精度 autocast 下运行 trunk 与输出头隐藏层。
        self.bf16 = False
        #: `bf16` 开启时使用的 autocast dtype：默认 bf16，或在 Ampere 之前的 GPU 上用 fp16
        #: （无原生 bf16 支持，改用 fp16 tensor cores）。无论哪种方式，权重均保持 fp32。
        self.amp_dtype = torch.bfloat16
        #: `prior` buffer 中 content prior 的 sha256（None 表示全零）。
        self.prior_sha256: str | None = None
        # 参数都在 CPU 上创建，因此仅设置 CPU 随机数生成器即可固定初始化；
        # 退出 `fork_rng` 后会恢复调用方的随机数生成器状态。
        with torch.random.fork_rng(devices=[]):
            if seed is not None:
                torch.default_generator.manual_seed(int(seed))
            self._build(cfg)

    def _build(self, cfg: NetConfig) -> None:
        L, d = self.layout, cfg.dim
        self.ids = nn.Embedding(L.vocab_rows, d, padding_idx=0)
        live = torch.tensor([1.0 if x else 0.0 for x in L.id_live])
        self.id_gain = nn.Parameter(live[:, None].repeat(1, d))
        self.priv_id_gain = nn.Parameter(torch.ones(len(L.id_cols), d))
        self.pool_gain = nn.Parameter(torch.ones(d))
        self.small = nn.Embedding(L.small_rows, d, padding_idx=0)
        self.sec = nn.Embedding(L.n_section, d)
        self.num = NumStem(L.stem_in, cfg.num_hidden, d, L.zero_stem_cols)
        self.fixed_loops: int | None = None
        blk_kw = {"qk_norm": cfg.qk_norm, "attn_gate": cfg.attn_gate}
        if cfg.n_core > 0:
            self.blocks = nn.ModuleList(
                Block(d, cfg.n_heads, cfg.ffn, **blk_kw) for _ in range(cfg.n_prelude)
            )
            self.core_blocks: nn.ModuleList | None = nn.ModuleList(
                Block(d, cfg.n_heads, cfg.ffn, **blk_kw) for _ in range(cfg.n_core)
            )
            self.coda_blocks: nn.ModuleList | None = nn.ModuleList(
                Block(d, cfg.n_heads, cfg.ffn, **blk_kw) for _ in range(cfg.n_coda)
            )
            self.core_s_norm: nn.RMSNorm | None = nn.RMSNorm(d)
            self.core_x0_norm: nn.RMSNorm | None = nn.RMSNorm(d)
            self.core_adapter: nn.Linear | None = nn.Linear(2 * d, d, bias=False)
        else:
            self.blocks = nn.ModuleList(
                Block(d, cfg.n_heads, cfg.ffn, **blk_kw) for _ in range(cfg.n_layers)
            )
            self.core_blocks = None
            self.coda_blocks = None
            self.core_s_norm = None
            self.core_x0_norm = None
            self.core_adapter = None
        if cfg.n_think > 0:
            self.think_emb: nn.Parameter | None = nn.Parameter(torch.empty(cfg.n_think, d))
        else:
            self.think_emb = None
        self.norm = nn.RMSNorm(d)
        self.kind = nn.Embedding(L.n_kind, d)
        self.head_combat = PolicyHead(d, cfg.head_hidden)
        self.head_ooc = PolicyHead(d, cfg.head_hidden)
        self.value = ValueModule(cfg)
        self.register_buffer("prior", torch.zeros(L.vocab_rows, L.n_prior))
        self.register_buffer("id_cols", torch.tensor(L.id_cols), persistent=False)
        self.register_buffer("small_cols", torch.tensor(L.small_cols), persistent=False)
        self.register_buffer("small_absent", torch.tensor(L.small_absent), persistent=False)
        self.register_buffer("small_off", torch.tensor(L.small_offsets), persistent=False)
        with torch.no_grad():
            for emb in (self.ids, self.sec, self.kind, self.small):
                nn.init.normal_(emb.weight, 0.0, cfg.emb_std)
            if self.think_emb is not None:
                nn.init.normal_(self.think_emb, 0.0, cfg.emb_std)
            self.ids.weight[0] = 0.0
            self.small.weight[0] = 0.0
            for off, size, absent, ok in zip(
                L.small_offsets, L.small_sizes, L.small_absent, L.small_live, strict=True
            ):
                if not ok:
                    self.small.weight[off : off + size] = 0.0
                self.small.weight[off + absent] = 0.0  # 永不读取：缺失值映射到第 0 行
            self.sec.weight[list(L.reserved_sections)] = 0.0
            dead_kinds = sorted(set(range(L.n_kind)) - set(L.live_kinds))
            self.kind.weight[dead_kinds] = 0.0
            off = dict(zip(L.small_cols, L.small_offsets, strict=True))
            for name, live, n in (
                ("X_KIND", L.live_kinds, L.n_kind),
                ("X_DTYPE", L.live_dtypes, L.n_dtype),
            ):
                dead = sorted(set(range(1, n)) - set(live))
                self.small.weight[[off[C.XC[name]] + k for k in dead]] = 0.0
            self.ids.weight[list(zero_id_rows(L.filled))] = 0.0
        self._serve_num_w_noprior: torch.Tensor | None = None
        self._serve_num_w_cont: torch.Tensor | None = None
        self._serve_num_w_prior: torch.Tensor | None = None
        self._serve_prior_lut: torch.Tensor | None = None
        self._serve_core_s_w: torch.Tensor | None = None
        self._serve_core_x0_w: torch.Tensor | None = None
        self._serve_kind_combat_lut: torch.Tensor | None = None
        self._serve_kind_ooc_lut: torch.Tensor | None = None

    def _clear_serve_cache(self) -> None:
        self._serve_num_w_noprior = None
        self._serve_num_w_cont = None
        self._serve_num_w_prior = None
        self._serve_prior_lut = None
        self._serve_core_s_w = None
        self._serve_core_x0_w = None
        self._serve_kind_combat_lut = None
        self._serve_kind_ooc_lut = None
        for m in self.modules():
            if isinstance(m, Block):
                m._serve_qg_w = None
                m._serve_wv_w = None

    def train(self, mode: bool = True) -> E2ENet:
        if mode:
            self._clear_serve_cache()
        return super().train(mode)

    def load_state_dict(
        self, state_dict: Mapping[str, Any], strict: bool = True, assign: bool = False
    ):
        res = super().load_state_dict(state_dict, strict=strict, assign=assign)
        self._clear_serve_cache()
        return res

    # ── 阀门开关与先验表 ──

    def set_valve(self, on: bool) -> None:
        """设置 value 到 trunk 的 stop-gradient 阀门开关（plan §5；仅在 checkpoint 处修改）。"""
        self.cfg = dataclasses.replace(self.cfg, valve=bool(on))

    @torch.no_grad()
    def set_prior(self, table: np.ndarray | torch.Tensor, sha256: str | None = None) -> None:
        """填充 content prior（`[VOCAB_ROWS, N_PRIOR]`，第 0 行须为零），即
        "content-prior" fill event。prior 对应的 stem 权重初始为零，因此在训练更新
        它们之前不会改变任何输出。`prior_sha256` 会设为该表的哈希（`content_prior.sha256`）；
        若传入的 `sha256` 与表内容不符则抛出异常。"""
        t = torch.from_numpy(np.array(table, dtype=np.float32))  # 显式拷贝：table() 可能是只读的
        if tuple(t.shape) != tuple(self.prior.shape):
            raise ValueError(f"prior shape {tuple(t.shape)} != {tuple(self.prior.shape)}")
        if bool(t[0].any()):
            raise ValueError("prior row 0 (NONE) must be zero")
        got = prior_buffer_sha256(t)
        if sha256 is not None and sha256 != got:
            raise ValueError(f"prior sha256 {sha256!r} is not the table's ({got})")
        self.prior.copy_(t.to(self.prior.device))
        self.prior_sha256 = got
        self._serve_num_w_noprior = None
        self._serve_num_w_cont = None
        self._serve_num_w_prior = None
        self._serve_prior_lut = None

    # ── 子组件 ──

    def _autocast(self, device: torch.device, bf16: bool | None) -> torch.autocast:
        on = self.bf16 if bf16 is None else bool(bf16)
        return torch.autocast(device.type, dtype=self.amp_dtype, enabled=on)

    def embed(
        self,
        cat: torch.Tensor,
        cont: torch.Tensor,
        sec: torch.Tensor,
        pool_t: torch.Tensor,
        pool_ok: torch.Tensor,
        pool_cnt: torch.Tensor,
        *,
        priv: bool = False,
    ) -> torch.Tensor:
        """计算 token embedding `[B, T, D]`（BF16 autocast 下输出 bf16 残差流，其余模式保持 fp32）。

        查表与池化在 fp32 下运行（关闭 autocast）；数值 stem 在调用方的 autocast
        下运行。`priv` 用于选择是否使用 PRIV ID 增益。
        """
        b, t, n_cat = cat.shape
        d = self.cfg.dim
        bf16_ac = (
            torch.is_autocast_enabled(cat.device.type)
            and torch.get_autocast_dtype(cat.device.type) == torch.bfloat16
        )
        with torch.autocast(cat.device.type, enabled=False):
            x, prior = self._lookups(
                cat.reshape(b * t, n_cat), sec.reshape(b * t), priv, bf16_bwd=bf16_ac
            )
            assert prior is not None
            x, prior = x.view(b, t, d), prior.view(b, t, -1)
            if pool_cnt.shape[1]:
                cnt = pool_cnt.float()
                w = cnt.sum(-1, keepdim=True).clamp(min=1.0)
                pe = torch.matmul(cnt, self.ids.weight) / w
                pp = torch.matmul(cnt, self.prior) / w
                at = torch.arange(t, device=cat.device)
                hot = ((at[None, :, None] == pool_t[:, None, :]) & pool_ok[:, None, :]).float()
                x = x + torch.matmul(hot, pe * self.pool_gain)
                prior = prior + torch.matmul(hot, pp)
        out = x + self.num(torch.cat([cont, prior], -1))
        if bf16_ac:
            out = out.to(torch.bfloat16)
        return out

    def _lookups(
        self,
        cat: torch.Tensor,
        sec: torch.Tensor,
        priv: bool,
        *,
        bf16_bwd: bool = False,
        need_prior: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """扁平 token（`cat` `[N, N_CAT]`，`sec` `[N]`）的逐 token 查表：返回
        分区、ID 与小类别列 embedding 的总和 `[N, D]`，以及 `X_ID_MAIN` 对应的
        content prior 行 `[N, N_PRIOR]`（`need_prior=False` 时返回 None）。调用时须关闭 autocast。"""
        gain = self.priv_id_gain if priv else self.id_gain
        x = self.sec(sec)
        for k, col in enumerate(self.layout.id_cols):
            x = x + self.ids(cat[:, col]) * gain[k]
        v = cat[:, self.small_cols]
        idx = torch.where(v == self.small_absent, 0, v + self.small_off)
        x = x + small_bag(idx, self.small.weight, disjoint_nonzero=True, bf16_bwd=bf16_bwd)
        prior = self.prior[cat[:, self.layout.main_col]] if need_prior else None
        return x, prior

    def embed_packed(
        self,
        cat: torch.Tensor,
        cont: torch.Tensor,
        sec: torch.Tensor,
        pool_tok: torch.Tensor,
        pool_vid: torch.Tensor,
        pool_wn: torch.Tensor,
        *,
        priv: bool = False,
        pool_u: torch.Tensor | None = None,
        pool_inv: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """紧排 token `[N, D]` 上的 `embed`：稀疏池化条目按归一化权重 `pool_wn` 累加到 `pool_tok`。"""
        bf16_ac = (
            torch.is_autocast_enabled(cat.device.type)
            and torch.get_autocast_dtype(cat.device.type) == torch.bfloat16
        )
        skip_prior = (
            not self.training
            and self._serve_num_w_noprior is not None
            and self._serve_num_w_noprior.device == cat.device
        )
        use_prior_lut = (
            not self.training
            and not skip_prior
            and self._serve_prior_lut is not None
            and self._serve_num_w_cont is not None
            and self._serve_num_w_prior is not None
            and self._serve_prior_lut.device == cat.device
            and (pool_tok.numel() == 0 or (pool_u is not None and pool_inv is not None))
        )
        need_prior = not (skip_prior or use_prior_lut)
        p_pool: torch.Tensor | None = None
        u_main: torch.Tensor | None = None
        main_ids: torch.Tensor | None = None
        with torch.autocast(cat.device.type, enabled=False):
            x, prior = self._lookups(cat, sec, priv, bf16_bwd=bf16_ac, need_prior=need_prior)
            if use_prior_lut:
                main_ids = cat[:, self.layout.main_col]
            if pool_tok.numel() > 0:
                wn = pool_wn.float()[:, None]
                pe = self.ids.weight[pool_vid] * (wn * self.pool_gain)
                x = x.index_add(0, pool_tok, pe)
                if need_prior:
                    assert prior is not None
                    pp = self.prior[pool_vid] * wn
                    prior = prior.index_add(0, pool_tok, pp)
                elif use_prior_lut:
                    assert main_ids is not None and pool_u is not None and pool_inv is not None
                    u_main = main_ids[pool_u]
                    p_pool = self.prior[u_main].float().clone()
                    p_pool.index_add_(0, pool_inv, self.prior[pool_vid].float() * wn)
        if skip_prior:
            assert self._serve_num_w_noprior is not None
            num_h = F.linear(symlog(cont.float()), self._serve_num_w_noprior, self.num.inp.bias)
            out = x + self.num.out(F.silu(num_h))
        elif use_prior_lut:
            assert (
                self._serve_num_w_cont is not None
                and self._serve_num_w_prior is not None
                and self._serve_prior_lut is not None
                and main_ids is not None
            )
            num_h = F.linear(symlog(cont.float()), self._serve_num_w_cont, self.num.inp.bias)
            num_h = num_h + self._serve_prior_lut[main_ids].to(num_h.dtype)
            if p_pool is not None:
                assert pool_u is not None and u_main is not None
                delta = F.linear(symlog(p_pool), self._serve_num_w_prior) - self._serve_prior_lut[
                    u_main
                ].to(num_h.dtype)
                num_h = num_h.index_add(0, pool_u, delta.to(num_h.dtype))
            out = x + self.num.out(F.silu(num_h))
        else:
            assert prior is not None
            out = x + self.num(torch.cat([cont, prior], -1))
        if bf16_ac:
            out = out.to(torch.bfloat16)
        return out

    def _row_loops(self, cat0: torch.Tensor, cont0: torch.Tensor) -> torch.Tensor:
        """基于每行 RUNCTX（token 0）计算确定性循环次数 `loops` `[B]` ∈ [min, max]。
        同一决策在 rollout 推理（serve）、prepass 与 update 中必然获得完全相同的循环轮数，
        避免 PPO ratio 跨深度比较产生虚假 KL，同时在批内均匀覆盖 1..max 轮。"""
        lo, hi = self.cfg.train_loops_min, self.cfg.train_loops_max
        span = hi - lo + 1
        with torch.autocast(cat0.device.type, enabled=False):
            c_i = cat0.to(torch.int64)
            w_c = (
                torch.arange(1, c_i.shape[-1] + 1, device=cat0.device, dtype=torch.int64)
                * 1_000_003
            )
            h = (c_i * w_c).sum(dim=-1)
            f_i = cont0.to(torch.float16).view(torch.int16).to(torch.int64)
            w_f = (
                torch.arange(1, f_i.shape[-1] + 1, device=cont0.device, dtype=torch.int64)
                * 1_000_033
            )
            h = h ^ (f_i * w_f).sum(dim=-1)
            h = (h ^ (h >> 13) ^ (h >> 23)) & 0x7FFFFFFF
            return lo + (h % span)

    def _core_x0_proj(self, x0: torch.Tensor) -> torch.Tensor:
        """预计算循环不变量 `x0` 的锚定投影（等价于 `core_adapter` 右半列乘以 `RMSNorm(x0)`）。"""
        assert self.core_x0_norm is not None
        assert self.core_adapter is not None
        w = (
            self._serve_core_x0_w
            if (
                not self.training
                and self._serve_core_x0_w is not None
                and self._serve_core_x0_w.device == x0.device
            )
            else self.core_adapter.weight[:, x0.shape[-1] :]
        )
        return F.linear(self.core_x0_norm(x0), w)

    def _core_fuse_hoisted(
        self, s: torch.Tensor, x0_proj: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        """输入锚定融合（复用循环外预计算的 `x0_proj`，并保持残差流为 `out_dtype`）。"""
        assert self.core_s_norm is not None
        assert self.core_adapter is not None
        w = (
            self._serve_core_s_w
            if (
                not self.training
                and self._serve_core_s_w is not None
                and self._serve_core_s_w.device == s.device
            )
            else self.core_adapter.weight[:, : s.shape[-1]]
        )
        return (F.linear(self.core_s_norm(s), w) + x0_proj).to(out_dtype)

    def _core_fuse(self, s: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        """Huginn 风格输入锚定融合：`Linear([RMSNorm(s); RMSNorm(x0)])`。"""
        return self._core_fuse_hoisted(s, self._core_x0_proj(x0), x0.dtype)

    def trunk(self, b: TokenBatch) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 `(residual stream, normed outputs)`，两者形状均为 `[B, T, D]`，
        仅基于 honest token 字段计算（不读取任何 PRIV 字段）。"""
        x = self.embed(b.cat, b.cont, b.sec, b.pool_t, b.pool_ok, b.pool_cnt)
        bsz, t_orig, _ = x.shape
        keep = (~b.pad)[:, None, None, :]
        if self.think_emb is not None:
            m = self.think_emb.shape[0]
            think = self.think_emb.to(x.dtype).unsqueeze(0).expand(bsz, m, -1)
            x = torch.cat([x, think], dim=1)
            keep_think = torch.ones((bsz, 1, 1, m), dtype=keep.dtype, device=keep.device)
            keep = torch.cat([keep, keep_think], dim=-1)
        for blk in self.blocks:
            x = blk(x, keep)
        if self.core_blocks is not None:
            x0 = x
            x0_proj = self._core_x0_proj(x0)
            res_dtype = x0.dtype
            fixed = self.fixed_loops
            if fixed is not None:
                s = x0
                for _ in range(fixed):
                    s = self._core_fuse_hoisted(s, x0_proj, res_dtype)
                    for blk in self.core_blocks:
                        s = blk(s, keep)
                x = s
            elif self.cfg.train_loops_min == self.cfg.train_loops_max:
                s = x0
                for _ in range(self.cfg.train_loops_max):
                    s = self._core_fuse_hoisted(s, x0_proj, res_dtype)
                    for blk in self.core_blocks:
                        s = blk(s, keep)
                x = s
            else:
                loops = self._row_loops(b.cat[:, 0], b.cont[:, 0])
                s = x0
                out = x0
                for step in range(1, self.cfg.train_loops_max + 1):
                    s = self._core_fuse_hoisted(s, x0_proj, res_dtype)
                    for blk in self.core_blocks:
                        s = blk(s, keep)
                    take = (loops == step)[:, None, None]
                    out = torch.where(take, s, out)
                x = out
            if self.coda_blocks is not None:
                for blk in self.coda_blocks:
                    x = blk(x, keep)
        if self.think_emb is not None:
            x = x[:, :t_orig]
        return x, self.norm(x)

    def _logits(self, h: torch.Tensor, b: TokenBatch) -> torch.Tensor:
        h_opt = torch.gather(h, 1, b.cls_pos[..., None].expand(-1, -1, h.shape[-1]))
        h_state = h[:, 0]
        e_kind = self.kind(b.cls_kind)
        if self.cfg.fp32_heads:
            # X-B 的回退方案：在任意 autocast 下均以 fp32 运行 policy heads 的隐藏层。
            with torch.autocast(h.device.type, enabled=False):
                h_opt, h_state, e_kind = h_opt.float(), h_state.float(), e_kind.float()
                zc = self.head_combat(h_opt, h_state, e_kind)
                zo = self.head_ooc(h_opt, h_state, e_kind)
        else:
            # 沿用调用方的 autocast：`bf16=True` 时为 bf16，否则为 fp32。
            # （若在此嵌套 `torch.autocast(enabled=True)`，即使在 `bf16=False` 下也会强行开启 bf16。）
            zc = self.head_combat(h_opt, h_state, e_kind)
            zo = self.head_ooc(h_opt, h_state, e_kind)
        z = torch.where(b.is_combat[:, None], zc, zo)
        return z.masked_fill(~b.opt_mask, float("-inf"))

    # ── 入口方法 ──

    @staticmethod
    def _copy_or_set(cur: torch.Tensor | None, val: torch.Tensor) -> torch.Tensor:
        if (
            cur is not None
            and cur.shape == val.shape
            and cur.device == val.device
            and cur.dtype == val.dtype
        ):
            cur.copy_(val)
            return cur
        return val

    @torch.no_grad()
    def refresh_serve_cache(self) -> None:
        """Refresh pre-concatenated per-block and eval serving weights in-place."""
        for m in self.modules():
            if isinstance(m, Block):
                m.refresh_serve_cache()
        if self.prior_sha256 is None and not bool(self.prior.any()):
            self._serve_num_w_noprior = self._copy_or_set(
                self._serve_num_w_noprior,
                self.num.inp.weight[:, : C.N_CONT].detach().contiguous(),
            )
            self._serve_num_w_cont = None
            self._serve_num_w_prior = None
            self._serve_prior_lut = None
        else:
            self._serve_num_w_noprior = None
            w_cont = self.num.inp.weight[:, : C.N_CONT].detach().contiguous()
            w_prior = self.num.inp.weight[:, C.N_CONT :].detach().contiguous()
            lut = (
                F.linear(symlog(self.prior.detach().float()), w_prior.float())
                .to(w_prior.dtype)
                .contiguous()
            )
            self._serve_num_w_cont = self._copy_or_set(self._serve_num_w_cont, w_cont)
            self._serve_num_w_prior = self._copy_or_set(self._serve_num_w_prior, w_prior)
            self._serve_prior_lut = self._copy_or_set(self._serve_prior_lut, lut)
        if self.core_adapter is not None:
            d = self.cfg.dim
            self._serve_core_s_w = self._copy_or_set(
                self._serve_core_s_w, self.core_adapter.weight[:, :d].detach().contiguous()
            )
            self._serve_core_x0_w = self._copy_or_set(
                self._serve_core_x0_w, self.core_adapter.weight[:, d:].detach().contiguous()
            )
        else:
            self._serve_core_s_w = None
            self._serve_core_x0_w = None
        kw = self.kind.weight.detach()
        self._serve_kind_combat_lut = self._copy_or_set(
            self._serve_kind_combat_lut, F.linear(kw, self.head_combat.kind.weight.detach())
        )
        self._serve_kind_ooc_lut = self._copy_or_set(
            self._serve_kind_ooc_lut, F.linear(kw, self.head_ooc.kind.weight.detach())
        )

    def policy(self, b: TokenBatch, *, bf16: bool | None = None) -> torch.Tensor:
        """计算 policy logits `[B, A]`（fp32，`opt_mask` 之外为 -inf）。不读取任何 PRIV 字段。

        推理服务路径：不运行 value 模块，也不使用 PRIV token。
        """
        with self._autocast(b.cat.device, bf16):
            _, h = self.trunk(b)
            return self._logits(h, b)

    def forward(self, b: TokenBatch, *, bf16: bool | None = None) -> NetOut:
        """计算 logits、fp32 log-probs 以及两个价值估计（learner 训练路径）。"""
        with self._autocast(b.cat.device, bf16):
            x, h = self.trunk(b)
            logits = self._logits(h, b)
            e_priv = self.embed(
                b.pcat, b.pcont, b.psec, b.ppool_t, b.ppool_ok, b.ppool_cnt, priv=True
            )
            if self.cfg.valve:
                x, e_priv = x.detach(), e_priv.detach()
            v_combat, v_run = self.value(x, b.pad, e_priv, b.ppad)
        logp = torch.log_softmax(logits.float(), dim=-1)
        value = torch.where(b.is_combat, v_combat, v_run)
        return NetOut(logits, logp, v_combat, v_run, value)

    def forward_with_vhs(
        self, b: TokenBatch, *, bf16: bool | None = None
    ) -> tuple[NetOut, torch.Tensor]:
        """同 `forward`，额外返回 `ValueModule` 归一化隐藏态 `v_hs`（供训练期辅助头使用）。"""
        with self._autocast(b.cat.device, bf16):
            x, h = self.trunk(b)
            logits = self._logits(h, b)
            e_priv = self.embed(
                b.pcat, b.pcont, b.psec, b.ppool_t, b.ppool_ok, b.ppool_cnt, priv=True
            )
            if self.cfg.valve:
                x, e_priv = x.detach(), e_priv.detach()
            v_combat, v_run, v_hs = self.value(x, b.pad, e_priv, b.ppad, return_hs=True)
        logp = torch.log_softmax(logits.float(), dim=-1)
        value = torch.where(b.is_combat, v_combat, v_run)
        return NetOut(logits, logp, v_combat, v_run, value), v_hs

    def _trunk_packed(
        self, pb: PackedBatch, mode: str, *, policy_query_last: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """在 `PackedBatch` 上执行 `trunk`：返回 `[N, D]` 的 residual stream 与 normed
        outputs，仅基于 honest token 字段计算（不读取任何 PRIV 字段）。
        当 `policy_query_last=True` 且存在可裁剪的末层 block 时，仅对 `{RUNCTX} ∪ cls_tok`
        执行末层 query 与 `self.norm`，返回 `(h_opt, h_state)` 供 `_logits_packed_hs` 直接打分。"""
        x = self.embed_packed(
            pb.cat,
            pb.cont,
            pb.sec,
            pb.pool_tok,
            pb.pool_vid,
            pb.pool_wn,
            pool_u=pb.pool_u,
            pool_inv=pb.pool_inv,
        )
        n = x.shape[0]
        b = pb.n_real
        orig_dst: torch.Tensor | None = None
        if self.think_emb is not None:
            m = self.think_emb.shape[0]
            orig_idx = torch.arange(n, device=x.device)
            row_of_tok = torch.searchsorted(pb.cu[1:].long(), orig_idx, right=True)
            cu_ext = pb.cu + torch.arange(b + 1, device=x.device, dtype=pb.cu.dtype) * m
            n_ext = n + b * m
            orig_dst = orig_idx + row_of_tok * m
            think_base = cu_ext[1:].long() - m
            think_dst = (think_base[:, None] + torch.arange(m, device=x.device)[None, :]).reshape(
                -1
            )
            x_ext = x.new_empty((n_ext, x.shape[1]))
            x_ext[orig_dst] = x
            x_ext[think_dst] = (
                self.think_emb.to(x.dtype).unsqueeze(0).expand(b, m, -1).reshape(b * m, -1)
            )
            x = x_ext
            cu_use = cu_ext
            max_len_use = pb.max_len + m
            n_use = n_ext
        else:
            cu_use = pb.cu
            max_len_use = pb.max_len
            n_use = n
        attn = Varlen(cu_use, cu_use, max_len_use, max_len_use, n_use, n_use, mode)
        n_cls = int(pb.cls_tok.shape[0])
        prune_last = policy_query_last and b > 0 and n_cls > 0
        last_blk: Block | None = None
        if self.core_blocks is None:
            if prune_last and len(self.blocks) > 0:
                for blk in self.blocks[:-1]:
                    x = blk.forward_packed(x, attn)
                last_blk = self.blocks[-1]
            else:
                for blk in self.blocks:
                    x = blk.forward_packed(x, attn)
        else:
            for blk in self.blocks:
                x = blk.forward_packed(x, attn)
            x0 = x
            res_dtype = x0.dtype
            fixed = self.fixed_loops
            if fixed is not None:
                x0_proj = self._core_x0_proj(x0)
                s = x0
                for _ in range(fixed):
                    s = self._core_fuse_hoisted(s, x0_proj, res_dtype)
                    for blk in self.core_blocks:
                        s = blk.forward_packed(s, attn)
                x = s
            elif self.cfg.train_loops_min == self.cfg.train_loops_max:
                x0_proj = self._core_x0_proj(x0)
                s = x0
                for _ in range(self.cfg.train_loops_max):
                    s = self._core_fuse_hoisted(s, x0_proj, res_dtype)
                    for blk in self.core_blocks:
                        s = blk.forward_packed(s, attn)
                x = s
            elif b > 0 and n_use > 0:
                r0 = pb.cu[:-1].long()
                loops = self._row_loops(pb.cat[r0], pb.cont[r0])
                hi = self.cfg.train_loops_max
                # 按循环轮数降序重排行（4→3→2→1），使每轮活跃行成为连续前缀：
                # 已完成行直接退出后续 Core 前向与反向激活保存，数学上与全量跑满完全等价。
                order = torch.argsort(loops, descending=True, stable=True)
                lens = (cu_use[1:] - cu_use[:-1]).long()
                lens_ord = lens[order]
                cu_ord = torch.zeros(b + 1, dtype=torch.int32, device=x.device)
                cu_ord[1:] = torch.cumsum(lens_ord, dim=0).to(torch.int32)
                sorted_row = torch.repeat_interleave(
                    torch.arange(b, device=x.device), lens_ord, output_size=n_use
                )
                pos_in_row = torch.arange(n_use, device=x.device) - cu_ord[sorted_row].long()
                src_tok = cu_use[order[sorted_row]].long() + pos_in_row
                inv_tok = torch.empty_like(src_tok)
                inv_tok[src_tok] = torch.arange(n_use, device=x.device)

                loops_ord = loops[order]
                steps_t = torch.arange(1, hi + 1, device=x.device)
                b_act_t = (loops_ord[None, :] >= steps_t[:, None]).sum(dim=1)
                n_act_t = cu_ord[b_act_t].long()
                meta = torch.stack([b_act_t, n_act_t], dim=1).tolist()

                x0_ord = x[src_tok]
                x0_proj_ord = self._core_x0_proj(x0_ord)
                s = x0_ord
                done_parts: list[torch.Tensor] = []
                for step_idx in range(hi):
                    b_cur, n_cur = int(meta[step_idx][0]), int(meta[step_idx][1])
                    if b_cur == 0 or n_cur == 0:
                        break
                    if step_idx == 0 and b_cur == b:
                        attn_cur = Varlen(
                            cu_ord, cu_ord, max_len_use, max_len_use, n_use, n_use, mode
                        )
                        x0_proj_cur = x0_proj_ord
                    else:
                        cu_cur = cu_ord[: b_cur + 1]
                        attn_cur = Varlen(
                            cu_cur, cu_cur, max_len_use, max_len_use, n_cur, n_cur, mode
                        )
                        x0_proj_cur = x0_proj_ord[:n_cur]
                    s = self._core_fuse_hoisted(s, x0_proj_cur, res_dtype)
                    for blk in self.core_blocks:
                        s = blk.forward_packed(s, attn_cur)
                    n_next = int(meta[step_idx + 1][1]) if step_idx + 1 < hi else 0
                    if n_cur > n_next:
                        done_parts.append(s[n_next:n_cur])
                    if n_next > 0:
                        s = s[:n_next]
                    else:
                        break
                s_done = torch.cat(list(reversed(done_parts)), dim=0)
                x = s_done[inv_tok]
            if self.coda_blocks is not None and len(self.coda_blocks) > 0:
                if prune_last:
                    for blk in self.coda_blocks[:-1]:
                        x = blk.forward_packed(x, attn)
                    last_blk = self.coda_blocks[-1]
                else:
                    for blk in self.coda_blocks:
                        x = blk.forward_packed(x, attn)
        if last_blk is not None:
            if pb.cu_q is not None and pb.max_q > 0:
                cu_q = pb.cu_q
                max_q = pb.max_q
            else:
                n_cls_row = torch.bincount(pb.cls_row, minlength=b)
                n_q_row = n_cls_row + 1
                cu_q = torch.zeros(b + 1, dtype=torch.int32, device=x.device)
                cu_q[1:] = torch.cumsum(n_q_row, dim=0).to(torch.int32)
                max_q = int(n_q_row.max())
            state_out_idx = cu_q[:-1].long()
            opt_out_idx = torch.arange(n_cls, device=x.device) + 1 + pb.cls_row
            at = torch.empty(b + n_cls, dtype=torch.long, device=x.device)
            at[state_out_idx] = cu_use[:-1].long()
            at[opt_out_idx] = orig_dst[pb.cls_tok] if orig_dst is not None else pb.cls_tok
            attn_q = Varlen(cu_q, cu_use, max_q, max_len_use, b + n_cls, n_use, mode)
            h_q = self.norm(last_blk.forward_query(x, at, attn_q))
            return h_q[opt_out_idx], h_q[state_out_idx]
        if orig_dst is not None:
            x = x[orig_dst]
        h = self.norm(x)
        if policy_query_last:
            return h[pb.cls_tok], h[pb.cu[:-1].long()]
        return x, h

    def _score_head_eval(
        self,
        head: PolicyHead,
        lut: torch.Tensor | None,
        h_opt: torch.Tensor,
        h_state: torch.Tensor,
        row: torch.Tensor,
        cls_kind: torch.Tensor,
    ) -> torch.Tensor:
        k_proj = (
            lut[cls_kind]
            if (lut is not None and lut.device == h_opt.device and lut.dtype == h_opt.dtype)
            else head.kind(self.kind(cls_kind))
        )
        z = F.silu(head.opt(h_opt) + k_proj + head.state(h_state)[row])
        with torch.autocast(z.device.type, enabled=False):
            return F.linear(z.float(), head.out.weight, head.out.bias).squeeze(-1)

    def _logits_packed_hs(
        self, h_opt: torch.Tensor, h_state: torch.Tensor, pb: PackedBatch
    ) -> torch.Tensor:
        """在已抽取的 `(h_opt, h_state)` 上执行 `_logits_packed`：返回 `[B, A]`。"""
        row = pb.cls_row
        if not self.training and not h_opt.is_cuda and not torch.compiler.is_compiling():
            is_c = pb.is_combat[row]
            n_c = int(is_c.sum())
            n_all = int(row.shape[0])
            ctx = (
                torch.autocast(h_opt.device.type, enabled=False)
                if self.cfg.fp32_heads
                else contextlib.nullcontext()
            )
            with ctx:
                ho = h_opt.float() if self.cfg.fp32_heads else h_opt
                hs = h_state.float() if self.cfg.fp32_heads else h_state
                if n_c == n_all:
                    z = self._score_head_eval(
                        self.head_combat, self._serve_kind_combat_lut, ho, hs, row, pb.cls_kind
                    )
                elif n_c == 0:
                    z = self._score_head_eval(
                        self.head_ooc, self._serve_kind_ooc_lut, ho, hs, row, pb.cls_kind
                    )
                else:
                    c_idx = torch.nonzero(is_c, as_tuple=True)[0]
                    o_idx = torch.nonzero(~is_c, as_tuple=True)[0]
                    zc = self._score_head_eval(
                        self.head_combat,
                        self._serve_kind_combat_lut,
                        ho[c_idx],
                        hs,
                        row[c_idx],
                        pb.cls_kind[c_idx],
                    )
                    zo = self._score_head_eval(
                        self.head_ooc,
                        self._serve_kind_ooc_lut,
                        ho[o_idx],
                        hs,
                        row[o_idx],
                        pb.cls_kind[o_idx],
                    )
                    z = zc.new_empty((n_all,))
                    z[c_idx] = zc
                    z[o_idx] = zo
            out = z.new_full((pb.n_real * pb.n_opt,), float("-inf"))
            out[pb.cls_dst] = z
            return out.view(pb.n_real, pb.n_opt)
        e_kind = self.kind(pb.cls_kind)
        if self.cfg.fp32_heads:
            with torch.autocast(h_opt.device.type, enabled=False):
                h_opt, h_state, e_kind = h_opt.float(), h_state.float(), e_kind.float()
                zc = self.head_combat.forward_packed(h_opt, h_state, e_kind, row)
                zo = self.head_ooc.forward_packed(h_opt, h_state, e_kind, row)
        else:
            zc = self.head_combat.forward_packed(h_opt, h_state, e_kind, row)
            zo = self.head_ooc.forward_packed(h_opt, h_state, e_kind, row)
        z = torch.where(pb.is_combat[row], zc, zo)
        out = z.new_full((pb.n_real * pb.n_opt,), float("-inf"))
        out[pb.cls_dst] = z
        return out.view(pb.n_real, pb.n_opt)

    def _logits_packed(self, h: torch.Tensor, pb: PackedBatch) -> torch.Tensor:
        """在紧排输出 `h` `[N, D]` 上执行 `_logits`：返回 `[B, A]`，有效选项类别之外为 -inf。"""
        return self._logits_packed_hs(h[pb.cls_tok], h[pb.cu[:-1].long()], pb)

    def policy_packed(
        self,
        pb: PackedBatch,
        *,
        bf16: bool | None = None,
        attn: str = "auto",
        query_last: bool = False,
    ) -> torch.Tensor:
        """在 `PackedBatch` 上执行 `policy`：返回 logits `[B, A]`。不读取任何 PRIV 字段。"""
        with self._autocast(pb.cat.device, bf16):
            if (
                query_last
                and not self.training
                and (
                    (not pb.cat.is_cuda and not torch.compiler.is_compiling())
                    or (pb.cu_q is not None and pb.max_q > 0)
                )
            ):
                h_opt, h_state = self._trunk_packed(pb, attn, policy_query_last=True)
                return self._logits_packed_hs(h_opt, h_state, pb)
            _, h = self._trunk_packed(pb, attn)
            return self._logits_packed(h, pb)

    def forward_packed(
        self,
        pb: PackedBatch,
        *,
        bf16: bool | None = None,
        attn: str = "auto",
        compute_logp: bool = True,
    ) -> NetOut:
        """在 `PackedBatch` 上执行 `forward`（learner 的紧排推理服务路径）：在浮点舍入
        误差内输出与 `forward` 相同，但完全不计算任何填充 token。`attn` 用于指定注意力
        kernel（`Varlen`）；仅限推理使用。"""
        with self._autocast(pb.cat.device, bf16):
            x, h = self._trunk_packed(pb, attn)
            logits = self._logits_packed(h, pb)
            e_priv = self.embed_packed(
                pb.pcat,
                pb.pcont,
                pb.psec,
                pb.ppool_tok,
                pb.ppool_vid,
                pb.ppool_wn,
                priv=True,
                pool_u=pb.ppool_u,
                pool_inv=pb.ppool_inv,
            )
            if self.cfg.valve:
                x, e_priv = x.detach(), e_priv.detach()
            v_combat, v_run = self.value.forward_packed(x, e_priv, pb, attn)
        logp = torch.log_softmax(logits.float(), dim=-1) if compute_logp else logits
        value = torch.where(pb.is_combat, v_combat, v_run)
        return NetOut(logits, logp, v_combat, v_run, value)

    def forward_packed_nologp(self, pb: PackedBatch) -> NetOut:
        """供 `update.py` prepass/训练使用的紧排前向：跳过后续会被重算的 `log_softmax`。"""
        return self.forward_packed(pb, compute_logp=False)

    def forward_packed_with_vhs(
        self,
        pb: PackedBatch,
        *,
        bf16: bool | None = None,
        attn: str = "auto",
        compute_logp: bool = True,
    ) -> tuple[NetOut, torch.Tensor]:
        """同 `forward_packed`，额外返回 `ValueModule` 归一化隐藏态 `v_hs`（供训练期辅助头使用）。"""
        with self._autocast(pb.cat.device, bf16):
            x, h = self._trunk_packed(pb, attn)
            logits = self._logits_packed(h, pb)
            e_priv = self.embed_packed(
                pb.pcat,
                pb.pcont,
                pb.psec,
                pb.ppool_tok,
                pb.ppool_vid,
                pb.ppool_wn,
                priv=True,
                pool_u=pb.ppool_u,
                pool_inv=pb.ppool_inv,
            )
            if self.cfg.valve:
                x, e_priv = x.detach(), e_priv.detach()
            v_combat, v_run, v_hs = self.value.forward_packed(x, e_priv, pb, attn, return_hs=True)
        logp = torch.log_softmax(logits.float(), dim=-1) if compute_logp else logits
        value = torch.where(pb.is_combat, v_combat, v_run)
        return NetOut(logits, logp, v_combat, v_run, value), v_hs

    def forward_packed_nologp_with_vhs(self, pb: PackedBatch) -> tuple[NetOut, torch.Tensor]:
        """供 `update.py` 启用辅助头训练路径使用的紧排前向：跳过死 `log_softmax`。"""
        return self.forward_packed_with_vhs(pb, compute_logp=False)

    @torch.no_grad()
    def act_greedy(self, b: TokenBatch, *, bf16: bool | None = None) -> torch.Tensor:
        """返回每个真实行的贪心（argmax）合并选项类别索引，`[n_real]` int64。
        循环深度网络在贪心推理时固定执行 `eval_loops`（可用环境变量 `STS2_E2E_EVAL_LOOPS` 覆盖以测试算力扩展）。"""
        if self.core_blocks is None or self.fixed_loops is not None:
            return self.policy(b, bf16=bf16)[: b.n_real].argmax(-1)
        env_loops = os.environ.get("STS2_E2E_EVAL_LOOPS")
        loops = int(env_loops) if env_loops else self.cfg.eval_loops
        prev = self.fixed_loops
        self.fixed_loops = loops
        try:
            return self.policy(b, bf16=bf16)[: b.n_real].argmax(-1)
        finally:
            self.fixed_loops = prev

    @torch.inference_mode()
    def act_greedy_packed(
        self, pb: PackedBatch, *, bf16: bool | None = None, attn: str = "auto"
    ) -> torch.Tensor:
        """同 `act_greedy`，但走无填充紧排 `policy_packed` 路径，完全保持 `STS2_E2E_EVAL_LOOPS` / `eval_loops` 语义。"""
        if self.core_blocks is None or self.fixed_loops is not None:
            return self.policy_packed(pb, bf16=bf16, attn=attn, query_last=True)[
                : pb.n_real
            ].argmax(-1)
        env_loops = os.environ.get("STS2_E2E_EVAL_LOOPS")
        loops = int(env_loops) if env_loops else self.cfg.eval_loops
        prev = self.fixed_loops
        self.fixed_loops = loops
        try:
            return self.policy_packed(pb, bf16=bf16, attn=attn, query_last=True)[
                : pb.n_real
            ].argmax(-1)
        finally:
            self.fixed_loops = prev

    def param_groups(self, *, split_input: bool = False) -> dict[str, list[nn.Parameter]]:
        """返回 `{"trunk": ..., "value": ...}`：对应 plan §6 的两个优化器参数组
        （trunk 侧 1e-4，value 模块 3e-4）。"trunk" 包含 value 模块之外的所有参数：
        ID 表、stems、trunk 与 policy heads。与 `ppo.e2e.algo.param_groups(net, ("value.",))`
        的划分等价。当 `split_input=True` 时，会将 `INPUT_ROOTS` 参数单独拆出为排在首位
        的 "input" 组（对应设置 `lr_input` 时的 `algo.param_groups`）。"""
        value = list(self.value.parameters())
        ids = {id(p) for p in value}
        rest = [(n, p) for n, p in self.named_parameters() if id(p) not in ids]
        if not split_input:
            return {"trunk": [p for _, p in rest], "value": value}
        is_in = [n.split(".", 1)[0] in INPUT_ROOTS for n, _ in rest]
        return {
            "input": [p for (_, p), i in zip(rest, is_in, strict=True) if i],
            "trunk": [p for (_, p), i in zip(rest, is_in, strict=True) if not i],
            "value": value,
        }


# ── 参数统计 ──────────────────────────────────────────────────────────────


def n_params(m: nn.Module | Sequence[nn.Parameter]) -> int:
    ps = m.parameters() if isinstance(m, nn.Module) else m
    return sum(p.numel() for p in ps)


def param_breakdown(net: E2ENet) -> dict[str, int]:
    """按 plan §5 的组件表统计各部分参数量。"""
    stems = n_params(net.sec) + n_params(net.small) + n_params(net.num)
    stems += n_params([net.id_gain, net.priv_id_gain, net.pool_gain])
    trunk = n_params(net.blocks) + n_params(net.norm)
    if net.think_emb is not None:
        trunk += n_params([net.think_emb])
    if net.core_blocks is not None:
        trunk += n_params(net.core_blocks)
    if net.coda_blocks is not None:
        trunk += n_params(net.coda_blocks)
    if net.core_s_norm is not None:
        trunk += n_params(net.core_s_norm)
    if net.core_x0_norm is not None:
        trunk += n_params(net.core_x0_norm)
    if net.core_adapter is not None:
        trunk += n_params(net.core_adapter)
    heads = n_params(net.kind) + n_params(net.head_combat) + n_params(net.head_ooc)
    out = {
        "id_table": n_params(net.ids),
        "stems": stems,
        "trunk": trunk,
        "policy_heads": heads,
        "value_module": n_params(net.value),
    }
    out["total"] = sum(out.values())
    if out["total"] != n_params(net):
        raise AssertionError(f"breakdown {out['total']} != total {n_params(net)}")
    return out


def format_breakdown(net: E2ENet) -> str:
    rows = param_breakdown(net)
    w = max(len(k) for k in rows)
    return "\n".join(f"{k:<{w}}  {v:>10,}  ({v / 1e6:.3f}M)" for k, v in rows.items())


# ── torch.compile 编译支持 ────────────────────────────────────────────────


def static_shapes(batch_sizes: Sequence[int] = (1,)) -> int:
    """计算分桶批次可能出现的静态形状总数：batch size 数量 x token 分桶数 x
    选项分桶数 x 池化分桶数（PRIV 仅填充到单一分桶，且只有 5 个摘要 token 拥有
    池条目，因此 J 固定为 5）。"""
    return len(batch_sizes) * len(LEN_BUCKETS) * len(OPT_BUCKETS) * len(POOL_BUCKETS)


def raise_recompile_limit(n: int) -> None:
    """将 dynamo 每个函数允许保留的编译图上限提升到至少 `n`。其默认值（8）远小于
    `static_shapes()`：一旦超出，开启 `dynamic=False` 的编译会对每个新形状静默回退到 eager。"""
    import torch._dynamo.config as dc

    for name in (
        "recompile_limit",
        "cache_size_limit",
        "accumulated_recompile_limit",
        "accumulated_cache_size_limit",
    ):
        if hasattr(dc, name) and getattr(dc, name) < n:
            setattr(dc, name, n)


def compile_net(
    net: E2ENet,
    *,
    batch_sizes: Sequence[int] = (1,),
    entry: str = "policy",
    mode: str | None = None,
) -> Callable[..., Any]:
    """对 `net.policy`（或 `entry="forward"`）执行 `torch.compile(fullgraph=True, dynamic=False)`，
    并将 dynamo 的重编译上限提高以覆盖 `batch_sizes` 的全部静态形状（`static_shapes`）。
    每个新形状在首次使用时编译一次（在笔记本 GPU 上约需 7 s）。"""
    raise_recompile_limit(static_shapes(batch_sizes) + 8)
    fn = getattr(net, entry)
    return torch.compile(fn, fullgraph=True, dynamic=False, mode=mode)


# ── 精度校验（X-B） ───────────────────────────────────────────────────────


def _xb_parts(
    net: E2ENet, b: TokenBatch, bf16_policy: Callable[..., torch.Tensor] | None
) -> tuple[torch.Tensor, torch.Tensor]:
    """计算每个真实合并选项类别上的 `|logp_fp32 - logp_bf16|`，以及每个真实行上的
    KL(fp32 || bf16)。log-probs 按 `E2ENet.forward` 的方式计算（fp32 logits 的 fp32 log-softmax）。"""
    pol = net.policy if bf16_policy is None else bf16_policy
    lp32 = torch.log_softmax(net.policy(b, bf16=False).float(), -1)[: b.n_real].double()
    lp16 = torch.log_softmax(pol(b, bf16=True).float(), -1)[: b.n_real].double()
    m = b.opt_mask[: b.n_real]
    p32 = lp32.exp()
    kl = torch.where(m, p32 * (lp32 - lp16), torch.zeros_like(p32)).sum(-1)
    return (lp32 - lp16).abs()[m], kl


def _xb_stats(d: torch.Tensor, kl: torch.Tensor) -> dict[str, float]:
    return {
        "p99_abs_dlogp": float(torch.quantile(d, 0.99)),
        "max_abs_dlogp": float(d.max()),
        "mean_kl": float(kl.mean()),
        "n_rows": int(kl.numel()),
        "n_options": int(d.numel()),
    }


@torch.no_grad()
def precision_gap(
    net: E2ENet, b: TokenBatch, *, bf16_policy: Callable[..., torch.Tensor] | None = None
) -> dict[str, float]:
    """单个批次上 fp32 eager 与 bf16 log-probs 的差异：X-B 统计量（plan §9）。

    返回所有真实合并选项类别上 `|logp_fp32 - logp_bf16|` 的 p99 与最大值，以及每真实行
    的平均 KL(fp32 || bf16)。`bf16_policy`（默认 `net.policy`）为待测的 bf16 路径，
    例如 `compile_net(net)`；它会以 `bf16_policy(b, bf16=True)` 调用并返回 logits。
    """
    return _xb_stats(*_xb_parts(net, b, bf16_policy))


@torch.no_grad()
def precision_gap_rows(
    net: E2ENet,
    rb: Mapping[str, np.ndarray],
    *,
    device: str | torch.device = "cpu",
    chunk: int = 1024,
    bf16_policy: Callable[..., torch.Tensor] | None = None,
) -> dict[str, float]:
    """在整个行批次上计算 X-B（plan §9：50K 个决策），每次按 `chunk` 行切分并填充到
    `chunk` 行的分桶批次（与编译后 `bf16_policy` 所见的静态形状一致），最后汇总全部行的统计量。"""
    ds, kls = [], []
    for i in range(0, len(rb["n_tok"]), chunk):
        sub = select_rows(rb, np.arange(i, min(i + chunk, len(rb["n_tok"]))))
        d, kl = _xb_parts(net, to_batch(sub, device, n_rows=chunk), bf16_policy)
        ds.append(d.cpu())
        kls.append(kl.cpu())
    return _xb_stats(torch.cat(ds), torch.cat(kls))


# ── Checkpoint 存取 ───────────────────────────────────────────────────────


class SchemaMismatch(ValueError):
    """Checkpoint 记录的 schema（或 vocab）sha256 与当前代码检出版本不一致。"""


def prior_buffer_sha256(prior: torch.Tensor | np.ndarray) -> str:
    """计算 prior buffer 的 float32 字节（C 顺序）的 sha256，即 `content_prior.sha256`。"""
    t = prior.detach().cpu().numpy() if isinstance(prior, torch.Tensor) else prior
    return hashlib.sha256(np.ascontiguousarray(t, np.float32).tobytes()).hexdigest()


def check_serving(stamps: Mapping[str, Any], where: str = "checkpoint") -> None:
    """拒绝在不匹配的输入上提供 checkpoint 推理服务（SCHEMA.md 10，评审结论 LRN-2）：
    包括其他游戏版本的标记、当前进程 wheel 未填充的 wheel-filled 事件（`fillcheck.WHEEL_EVENTS`，
    例如在缺少对应 getter 的 wheel 上运行 WP-ENG-1 网络），或在未填充 "chars" 事件的进程中
    运行依赖 "chars" 的网络（`factory.fill_chars`）。content prior 随 checkpoint 一同保存
    （由 `check_prior` 校验）；D9 与 #1069 没有 wheel 探针。"""
    from . import fillcheck as FC

    gv = stamps.get("game_version")
    if gv is not None and gv != C.GAME_VERSION:
        raise SchemaMismatch(f"{where}: stamped for {gv}, this schema is {C.GAME_VERSION}")
    read = set(stamps.get("filled") or ()) & set(FC.WHEEL_EVENTS)
    if missing := sorted(read - set(FC.wheel_filled())):
        raise SchemaMismatch(f"{where}: it read {missing}, which this wheel does not fill")
    from . import factory

    filled_set = set(stamps.get("filled") or ())
    # GH #1197：读取过 "chars" 列（X_CHAR、orbs、Doom）的网络，若在未开启该事件的进程中
    # 运行，看到的 Ironclad 行中这些列全为零。
    if C.FILL_CHARS in filled_set and not factory.fill_chars():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_CHARS}", which this {factory.CHARACTER} process does'
            f" not fill: set {factory.CHARS_ENV}=1"
        )
    if C.FILL_RUN_HISTORY in filled_set and not factory.fill_run_history():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_RUN_HISTORY}", which this process does'
            f" not fill: set {factory.RUN_HISTORY_ENV}=1"
        )
    if C.FILL_ROUTE_RELIC in filled_set and not factory.fill_route_relic():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_ROUTE_RELIC}", which this process does'
            f" not fill: set {factory.ROUTE_RELIC_ENV}=1"
        )
    if C.FILL_DECK_SELECT in filled_set and not factory.fill_deck_select():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_DECK_SELECT}", which this process does'
            f" not fill: set {factory.DECK_SELECT_ENV}=1"
        )
    if C.FILL_OOC_POTION in filled_set and not factory.fill_ooc_potion():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_OOC_POTION}", which this process does'
            f" not fill: set {factory.OOC_POTION_ENV}=1"
        )
    if C.FILL_REWARD_SCREEN in filled_set and not factory.fill_reward_screen():
        raise SchemaMismatch(
            f'{where}: it read "{C.FILL_REWARD_SCREEN}", which this process does'
            f" not fill: set {factory.REWARD_SCREEN_ENV}=1"
        )


def check_prior(net: E2ENet, where: str = "checkpoint") -> None:
    """校验网络的 `prior` buffer 是否与 `prior_sha256` 一致，否则抛出 `SchemaMismatch`：
    `prior_sha256` 为 None 时必须全零，否则字节哈希必须吻合（评审结论 NT-2：若 EMA 将
    prior 一起平均，会导致推理时使用被缩放过的 prior）。"""
    if net.prior_sha256 is None:
        if bool(net.prior.any()):
            raise SchemaMismatch(f"{where}: prior_sha256 is None but the prior buffer is not zero")
        return
    got = prior_buffer_sha256(net.prior)
    if got != net.prior_sha256:
        raise SchemaMismatch(
            f"{where}: the prior buffer's sha256 {got} != its prior_sha256 {net.prior_sha256}"
        )


def default_stamps(
    *,
    vocab_sha256: str | None = None,
    prior_sha256: str | None = None,
    filled: Sequence[str] = (),
    teacher: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """生成 checkpoint 的活动标记（campaign stamps）：合并 `ppo.e2e.stamps.stamps()`
    （WP1：游戏版本、Python 与客户端源码摘要、wheel）以及 `contracts.stamps()`（schema、
    vocab 与 prior sha256、fill events，以及 `teacher`——当网络在战斗 teacher 的
    RareMap 映射行上训练时对应的 `contracts.teacher_stamp`）。

    保存流程绝不会因生成标记而失败：若 WP1 的 stamps 抛出异常（例如进程尚未选定 v0.111.0），
    则仅记录该错误信息。只要提供了 `prior_sha256`，就会自动加入 "content-prior" fill event
    （携带 prior 的网络必然经历过该填充）。
    """
    vocab_sha256 = vocab_sha256 or current_vocab_sha256()
    if prior_sha256 is not None:
        filled = sorted({*filled, "content-prior"})
    out: dict[str, Any] = {}
    try:
        from ppo.e2e import stamps as wp1

        out.update(wp1.stamps(vocab_sha256=vocab_sha256, schema_sha256=C.schema_sha256()))
    except Exception as e:  # 生成标记绝不能导致保存失败
        out["stamp_error"] = repr(e)
    out.update(
        C.stamps(
            vocab_sha256=vocab_sha256,
            prior_sha256=prior_sha256,
            filled=filled,
            teacher=teacher,
            wheel=out.get("wheel"),
            source_digest=out.get("py_src"),
        )
    )
    out["torch"] = str(torch.__version__)  # TorchVersion 对象会导致 weights_only 加载失败
    return out


def _plain(x: Any) -> Any:
    """将 `x` 转为类 JSON 的纯基础数据（dict、list、str、int、float、bool、None），
    以便 `torch.load(weights_only=True)` 读回；其余类型转为 `str`。"""
    if x is None or type(x) in (bool, int, float, str):
        return x
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x)
    return str(x)


def net_state(
    net: E2ENet,
    *,
    vocab_sha256: str | None = None,
    schema_sha256: str | None = None,
    stamps: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """将网络序列化为纯数据字典：`{"format", "cfg", "state_dict"}`（CPU 张量）。

    `cfg` 携带 `NetConfig`、schema/vocab/prior sha256（schema 与 vocab 默认取当前
    检出版本）以及 stamps（未提供时调用 `default_stamps`），均以纯基础类型存储，确保
    weights-only 的 `torch.load` 可正常读取。learner 也可将此字典直接嵌入自身的 `state.pt`。
    """
    if vocab_sha256 is None:
        vocab_sha256 = current_vocab_sha256()
    if not vocab_sha256:
        raise ValueError("net_state: vocab_sha256 is empty")
    schema = schema_sha256 or C.schema_sha256()
    if stamps is None:
        stamps = default_stamps(vocab_sha256=vocab_sha256, prior_sha256=net.prior_sha256)
    return {
        "format": FORMAT,
        "cfg": {
            "net": net.cfg.to_dict(),
            "schema_sha256": str(schema),
            "vocab_sha256": str(vocab_sha256),
            "prior_sha256": net.prior_sha256,
            "stamps": _plain(dict(stamps)),
        },
        "state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
    }


def net_from_state(
    ck: Mapping[str, Any],
    *,
    vocab_sha256: str | None = None,
    schema_sha256: str | None = None,
    device: str | torch.device = "cpu",
    want_stamps: Mapping[str, Any] | None = None,
    restart: bool = False,
) -> E2ENet:
    """从 `net_state` 生成的字典重建网络；拒绝不同的 schema 或 vocab（默认取当前检出版本的
    `contracts.schema_sha256()` 与 `current_vocab_sha256()`；传入 `vocab_sha256=""` 可跳过
    vocab 校验）。

    提供 `want_stamps`（当前进程的 `contracts.stamps`）时，还会调用
    `contracts.check_stamps(saved, want_stamps, restart=restart)` 校验 fill 状态、prior
    和 teacher 标记（不匹配时抛出 `SchemaError`）。`prior` buffer 必须与保存的
    `prior_sha256` 一致（`check_prior`）。"""
    if ck.get("format") != FORMAT:
        raise ValueError(f"not an {FORMAT} checkpoint (format {ck.get('format')!r})")
    cfg = ck["cfg"]
    want = schema_sha256 or C.schema_sha256()
    if cfg.get("schema_sha256") != want:
        raise SchemaMismatch(
            f"checkpoint schema sha256 {cfg.get('schema_sha256')!r} != this checkout's {want!r}"
        )
    if vocab_sha256 is None:
        vocab_sha256 = current_vocab_sha256()
    if vocab_sha256 and cfg.get("vocab_sha256") != vocab_sha256:
        raise SchemaMismatch(
            f"checkpoint vocab sha256 {cfg.get('vocab_sha256')!r} != this checkout's "
            f"{vocab_sha256!r}"
        )
    if want_stamps is not None:
        C.check_stamps(cfg.get("stamps") or {}, want_stamps, restart=restart)
    net = E2ENet(NetConfig.from_dict(cfg["net"]))
    net.load_state_dict(ck["state_dict"])
    net.prior_sha256 = cfg.get("prior_sha256")
    check_prior(net)
    return net.to(device)


def save_checkpoint(path: str | pathlib.Path, net: E2ENet, **kw: Any) -> str:
    """原子保存 `net_state(net, **kw)`；返回保存文件的 sha256。"""
    path = pathlib.Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(net_state(net, **kw), tmp)
    tmp.replace(path)
    return file_sha256(path)


def load_checkpoint(
    path: str | pathlib.Path,
    *,
    vocab_sha256: str | None = None,
    schema_sha256: str | None = None,
    device: str | torch.device = "cpu",
    want_stamps: Mapping[str, Any] | None = None,
    restart: bool = False,
) -> tuple[E2ENet, dict[str, Any]]:
    """从 `save_checkpoint` 保存的文件加载 `(net, cfg)`；拒绝不同的 schema 或 vocab，
    并在传入 `want_stamps` 时校验 stamps（见 `net_from_state`）。"""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    net = net_from_state(
        ck,
        vocab_sha256=vocab_sha256,
        schema_sha256=schema_sha256,
        device=device,
        want_stamps=want_stamps,
        restart=restart,
    )
    return net, ck["cfg"]


def file_sha256(path: str | pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ── 贪心 student 策略（评估用） ───────────────────────────────────────────


def decision_row(
    d: Any, enc: Mapping[str, Any], priv: Mapping[str, Any] | None = None
) -> dict[str, np.ndarray]:
    """根据 tokenizer 的 `encode(d)` 输出（以及 value 路径上的 `encode_priv(d)` 输出），
    为决策 `d`（`contracts.EnvDecision`）构造单行行批次。

    token、member、class 与池化数组取自 `enc`（与 `priv`），计数取各自长度。
    当编码结果省略 `mem_class` 或 `cls_kind` 时，默认取自决策对象本身
    （`d.member_class`、`d.class_kinds()`）。执行期字段使用默认值：actor 0（student）、
    action 0、reward/`logp_behav`/`v_behav` 为 0、`t_src` 为 0、`tprob` 为 NaN。
    """
    rep = np.asarray(d.rep, np.int64)
    n_cls = len(rep)
    src = {**enc, **(priv or {})}
    src.setdefault("mem_class", d.member_class)
    src.setdefault("cls_kind", np.asarray(d.kinds, np.uint8)[rep])
    src.setdefault("tprob", np.full(n_cls, np.nan, np.float32))
    out: dict[str, np.ndarray] = {}
    for f in C.ROW_FIELDS:
        if f.axis == "row":
            continue
        v = src.get(f.name)
        shape = (-1, f.width) if f.width else (-1,)
        if v is None:
            v = np.zeros((0, f.width) if f.width else (0,), f.dtype)
        out[f.name] = np.asarray(v, f.dtype).reshape(shape)
    scalars = {
        "run_uid": d.run_uid,
        "t": d.t,
        "is_combat": d.is_combat,
        "dtype": d.dtype,
        "n_classes": n_cls,
        "cell": d.cell,
        "n_tok": len(out["sec"]),
        "n_mem": len(out["mem_tok"]),
        "n_priv": len(out["psec"]),
        "n_pool": len(out["pool_vid"]),
        "n_ppool": len(out["ppool_vid"]),
        "sctx_lo": src.get("sctx_lo", 0),
        "n_sctx": src.get("n_sctx", 0),
    }
    for f in C.ROW_FIELDS:
        if f.axis == "row":
            out[f.name] = np.asarray([scalars.get(f.name, 0)], f.dtype)
    return out


class TokenizerRows:
    """基于 WP3b tokenizer（`ppo.e2e.tokens`）实现的 `StudentPolicy.encode_row`：
    将 `env.E2EDecision` 转为单行行批次，仅包含 policy 数组（`priv=False`）。

    `tokens.encode` 直接读取决策自带的战斗视图（`d.snap` 中的环境 intent 日志、
    `d.sel` 中的 grant 选择），因此不需要环境钩子：评估器的 `Player` 构建环境时
    无需传入 tokenizer。其生成的行与 actor 保存的 `contracts.Tokenizer` 行完全等价
    （`test_net.py` 会在真实对局上验证这一点）。`begin_run` 会清理 tokenizer 的
    局内静态缓存（否则最多会保留 512 局已结束对局的缓存）。`rare` 是战斗 teacher 用于
    S_ctx 内容槽位的 RareMap；student 从不读取这些槽位，因此设为 None（默认）对
    student 而言输入完全相同。
    """

    def __init__(self, rare: Any = None) -> None:
        from . import tokens

        self.tokens = tokens
        self.rare = rare

    def begin_run(self, seed: int | None = None) -> None:
        self.tokens.clear_cache()

    def end_run(self, key: int | None = None) -> None:
        self.tokens.clear_cache(key)

    def __call__(self, d: Any) -> dict[str, np.ndarray]:
        tk = self.tokens.encode(d, rare=self.rare, priv=False)
        return self.tokens.row_batch([tk], run_uid=[d.run_uid], t=[d.row])

    def encode_batch(self, decisions: Sequence[Any]) -> dict[str, np.ndarray]:
        tks = [self.tokens.encode(d, rare=self.rare, priv=False) for d in decisions]
        return self.tokens.row_batch(
            tks,
            run_uid=[d.run_uid for d in decisions],
            t=[d.row for d in decisions],
        )


class StudentPolicy:
    """基于 `E2ENet` 的贪心策略：在每个决策处选择 argmax 合并选项类别。

    实现 `ppo.e2e.evaluate.StudentPolicy` 接口（`act_decisions`，以及可选的
    `begin_run` 和 `meta`）；`make_student` 是 `--policy` 的工厂函数。`act` 对
    行批次打分；`act_decisions` 会先通过 `encode_row`（决策 -> 单行行批次，如
    `TokenizerRows`）或 `tokenizer`（`contracts.Tokenizer`，经 `decision_row`）
    将环境决策转为行批次。两者均返回合并选项类别索引：环境通过 `E2EEnv.step(c)`
    接收类别 `c`。若使用 `contracts.Tokenizer`，须保持其 `reset_fight` 与 `observe`
    调用处于最新状态——将 tokenizer 传入环境的 `EnvConfig` 时环境会自动维护。评估默认
    使用 fp32（plan section 11 读取贪心 argmax，使用 fp32 可消除 bf16 导致的并列抖动）。
    """

    def __init__(
        self,
        net: E2ENet,
        *,
        device: str | torch.device = "cpu",
        bf16: bool = False,
        tokenizer: Any = None,
        encode_row: Callable[[Any], Mapping[str, np.ndarray]] | None = None,
        meta: Mapping[str, Any] | None = None,
    ) -> None:
        self.net = net.to(device).eval()
        self.net.refresh_serve_cache()
        self.device = torch.device(device)
        self.bf16 = bool(bf16)
        self.tokenizer = tokenizer
        self.encode_row = encode_row
        self.meta = dict(meta or {})

    @classmethod
    def from_checkpoint(
        cls,
        path: str | pathlib.Path,
        *,
        vocab_sha256: str | None = None,
        device: str | torch.device = "cpu",
        want_stamps: Mapping[str, Any] | None = None,
        **kw: Any,
    ) -> StudentPolicy:
        """加载 `save_checkpoint` 保存的文件；拒绝不同的 schema 或词表 sha256、
        当前进程无法服务的游戏版本或 wheel 填充状态（`check_serving`），以及在提供
        `want_stamps`（服务进程的 `contracts.stamps`）时拒绝不匹配的 fill 状态、prior
        或 teacher 标记。"""
        net, cfg = load_checkpoint(
            path, vocab_sha256=vocab_sha256, device=device, want_stamps=want_stamps
        )
        check_serving(cfg.get("stamps") or {}, str(path))
        meta = {"path": str(path), "sha256": file_sha256(path), "cfg": cfg}
        return cls(net, device=device, meta=meta, **kw)

    def begin_run(self, seed: int) -> None:
        """每局开始前调用（`ppo.e2e.evaluate`）：若 `encode_row` 存在局内状态则重置之。"""
        begin = getattr(self.encode_row, "begin_run", None)
        if begin is not None:
            begin(seed)

    def end_run(self, key: int | None = None) -> None:
        """每局结束后调用（`ppo.e2e.evaluate`）：仅驱逐本局对应 `rm` 键的缓存条目。"""
        end = getattr(self.encode_row, "end_run", None)
        if end is not None:
            end(key)

    @torch.inference_mode()
    def act(self, rb: Mapping[str, np.ndarray]) -> list[int]:
        """返回行批次中每一行的贪心合并选项类别索引（无填充紧排 policy-only 路径）。"""
        if len(rb["n_tok"]) == 0:
            return []
        pb = to_packed(rb, self.device, policy_only=True)
        return [int(i) for i in self.net.act_greedy_packed(pb, bf16=self.bf16).cpu()]

    def row(self, d: Any) -> Mapping[str, np.ndarray]:
        """将决策 `d` 转为单行行批次：优先调用 `encode_row(d)`，否则调用
        `decision_row(e, tokenizer.encode(e))`，其中 `e` 为 `contracts.EnvDecision`
        （即 `env.E2EDecision` 的 `decision` 属性）。"""
        if self.encode_row is not None:
            return self.encode_row(d)
        if self.tokenizer is None:
            raise RuntimeError("StudentPolicy has neither encode_row nor a tokenizer")
        e = d.decision if hasattr(d, "decision") else d
        return decision_row(e, self.tokenizer.encode(e))

    def act_decisions(self, decisions: Sequence[Any]) -> list[int]:
        """将决策序列编码为行批次并执行 `act`：支持 `RsDecision` 直通 `raw_row_batch`
        以及 `TokenizerRows.encode_batch` 免二次拼接。"""
        if not decisions:
            return []
        if hasattr(decisions[0], "raw_tok"):
            from .rsenv import raw_row_batch

            rb = raw_row_batch(
                [d.raw_tok for d in decisions],
                t=[d.row for d in decisions],
            )
            return self.act(rb)
        enc_batch = getattr(self.encode_row, "encode_batch", None)
        if enc_batch is not None:
            return self.act(enc_batch(decisions))
        if len(decisions) == 1:
            return self.act(self.row(decisions[0]))
        return self.act(concat_rows([self.row(d) for d in decisions]))


def make_student(
    ckpt: str | pathlib.Path, device: str | torch.device = "cpu", **kw: Any
) -> StudentPolicy:
    """`ppo.e2e.evaluate` 的 `--policy ppo.e2e.net:make_student` 工厂：基于 checkpoint
    `ckpt` 与 WP3b 的 tokenizer 行（`TokenizerRows`）构造贪心 student。拒绝不同 schema
    或词表的 checkpoint。"""
    return StudentPolicy.from_checkpoint(ckpt, device=device, encode_row=TokenizerRows(), **kw)
