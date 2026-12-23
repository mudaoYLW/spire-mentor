"""e2e learner 的算法核心（plan §6 与 §7），不依赖网络与 Token。

这里的一切都是纯函数、经过单元测试的函数，或带有 ``to_dict`` / ``from_dict``
的小型状态对象。learner 负责将它们串联起来；schedule 位于 `ppo.e2e.schedules`。

**行（Rows）。** 每次迭代交接一张 *table*：一个由等长 numpy 列组成的 dict，
每条存储的决策占一行，列名定义在 `COLUMNS` 中（即 schema 的行字段；
`table_from` 负责重命名）。一局 run（或一个 practice segment）是指具有相同
``run_uid`` 且按 ``t`` 排序的一组行。一行的后继（successor）是同一 run 中
下一条存储的行（任意类型），或是终态（terminal）。``reward`` 是从当前行到
其后继（或终态）之间的全部奖励。

**截断与 Bootstrap 行（Cuts and bootstrap rows）。** 每次迭代都会被截断。对于
每个仍在进行中的 run，table 末尾必须带有一条 *bootstrap 行*：该 run 下一条
存储决策的副本，标记为 ``bootstrap``。仅使用它的价值（value），作为其前一行
的后继价值。它不参与任何 loss、归一化器或统计项，collector 会在下一次迭代的
table 中将其作为普通行再次存储。一个 practice segment 以设置了 ``done`` 的
bootstrap 行结束（表示该 segment 结束）。已结束的 run 则以一条非 bootstrap
的 ``done`` 行结尾。

**回报（Returns，§6 Returns，γ = 1）。** 每局 run 的行上运行两条链：

- *combat 链*，按行相邻关系：``δ_t = r_t + V(succ) - V(t)`` 且
  ``A_t = δ_t + λ_c · 1[succ 是非 bootstrap 的 combat 行] · A_succ``。因此
  act-3 boss 1 会链接到 boss 2，且一场战斗会将其价值传递给下一条 run 行
  （此时 ``V(succ)`` 即为 ``V_run``）。
- *run 链*，跨越一局 run 中的各条 run 行：``δ_i = R(i→j) + V(j) - V(i)`` 且
  ``A_i = δ_i + λ_r · A_j``，其中 j 是下一条 run 行，R(i→j) 累加从 i 到 j
  之间每一行的奖励。若没有下一条 run 行，则 j 为终点：bootstrap 行（截断处）
  或终态（价值为 0）。

Combat 行在存储它的那次迭代即参与训练；其链在该处截断。Run 行会被 *暂存
（held back）*（`HoldBack`）：它们会等待直到所在 run 结束，或达到
``hold_iters``（4）次迭代的龄期（age），然后以当前 bootstrap 行作为链截断处
参与训练。在等待期间，已经训练并离开 table 的 combat 行的奖励会被折叠累加到
它们身上，从而保证 R 保持精确。重启会丢失所有未结束的 run，因此恢复会话时会
丢弃当时暂存的行（`HoldBack.resume`），同时 `Returns.overdue` 会统计等待
过久的行，使泄漏能体现在统计数据中。

**价值（Values）** 来自调用方在更新开始前的 pre-pass，对应 table 中的每一行：
combat 行对应 ``V_combat``，run 行对应 ``V_run``，包括暂存行和 bootstrap 行。
对于非休眠（dormant，见 `Returns.dormant`）run 中的每一行，其 value 必须是
有限值（finite）。

**单次迭代协议**（`AlgoState`；``sched`` 固定所有的 lr、β 和 λ）：

.. code-block:: text

    sched = state.begin(n_collected, t_wall)   # decisions += n_collected
    table = state.join(fresh)                  # 暂存行 + 本次迭代的新行
    values = prepass(table)                    # learner：每行的 V 和 π_prox
    ret = state.returns(table, values)         # advantage、target 与掩码
    adv = state.normalize(table, ret)          # 按决策类型统计 student 行的矩
    strata = length_strata(n_tok[ret.trained]) # 仅对参与训练的行划分 minibatch
    for epoch ...: for mb in epoch_minibatches(...): ppo_losses(...); clip_and_step(...)
        if state.kl.stop(probe_kl, sched, state.cfg): break
    state.end(table, ret, probe_kl=..., entropy_per_type=...)

**恢复（Resume）。** 新的 learner 会话通过 ``AlgoState.from_dict`` 恢复状态，
并在首次 ``join`` 以及将状态分发给各 rank 之前调用一次 ``state.hold.resume()``。
在每个副本首次 ``join`` 之前通过 ``hold.drop`` 丢弃所有暂存行所属的 run，
会丢弃相同的行。

在给定输入下每一步都是确定性的，因此每个数据并行 rank 都可以维护一份完全一致
的状态副本。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .contracts import COMBAT_DTYPES
from .schedules import (
    DEFAULT,
    Clocks,
    EntropyCollapse,
    IterSchedule,
    KLControl,
    ScheduleCfg,
    schedule_for,
)

__all__ = [
    "ACTOR_COMBAT_TEACHER",
    "ACTOR_RUN_TEACHER",
    "ACTOR_STUDENT",
    "ADV_FILTER_EWMA",
    "ADV_FILTER_MODES",
    "ADV_MIN_ROWS",
    "CELL_NONE",
    "COLUMNS",
    "HOLD_ITERS",
    "LAM_C",
    "LAM_R",
    "N_TYPES",
    "AdvNorm",
    "AlgoState",
    "Ema",
    "HoldBack",
    "LossCfg",
    "LossOut",
    "LossRows",
    "Returns",
    "adv_filter_keep",
    "clip_and_step",
    "compute_returns",
    "entropy_by_type",
    "epoch_minibatches",
    "explained_variance",
    "length_strata",
    "logp_of",
    "make_optimizer",
    "masked_log_softmax",
    "pad_ragged",
    "padding_ratio",
    "param_groups",
    "ppo_losses",
    "probe_kl",
    "probe_strata",
    "row_rewards",
    "set_lr",
    "stats_means",
    "table_from",
]

# ── 行列定义 ─────────────────────────────────────────────────────────────

#: 内部列名 -> schema 的行字段名（`ppo.e2e.contracts`，在 schema 分支上冻结）。
#: 若 schema 重命名了某个字段，只需修改此处的右侧值，其余代码无需改动。
COLUMNS: dict[str, str] = {
    "run_uid": "run_uid",  # int64：每局 run 或 practice segment 唯一
    "t": "t",  # int32：该存储行在所属 run 中的顺序
    "is_combat": "is_combat",  # bool
    "dtype": "dtype",  # uint8：决策类型 ID
    "reward": "reward",  # float32：到下一条存储行（或终态）为止的奖励
    "done": "done",  # bool：该行之后 run 或 segment 结束
    "bootstrap": "bootstrap",  # bool：仅用于提供价值的 bootstrap 行
    "actor": "actor",  # uint8：0 student，1 combat teacher，2 run teacher
    "logp_behav": "logp_behav",  # float32：行动策略在所选类别上的对数概率
    "n_classes": "n_classes",  # uint16：合并后的可选类别数
    "action": "action",  # uint16：所选的合并类别
    "iter": "iter",  # int32：采样迭代轮次
    "v_behav": "v_behav",  # float32：行动时的价值估计
    "cell": "cell",  # uint8：practice cell，255 表示无
}
ACTOR_STUDENT, ACTOR_COMBAT_TEACHER, ACTOR_RUN_TEACHER = 0, 1, 2
CELL_NONE = 255
N_TYPES = 256  # dtype 为 uint8
LAM_C, LAM_R, HOLD_ITERS = 0.95, 0.97, 4
#: 某种决策类型在使用自身矩进行归一化之前必须见过的最少行数（`AdvNorm`）。
ADV_MIN_ROWS = 64


def table_from(cols: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """将 schema 的列名映射为内部列名（`COLUMNS`）；其他列原样透传。"""
    back = {v: k for k, v in COLUMNS.items()}
    return {back.get(k, k): np.asarray(v) for k, v in cols.items()}


def _col(table: Mapping[str, Any], name: str, dt: Any, default: Any = None) -> np.ndarray:
    if name in table:
        return np.asarray(table[name]).astype(dt, copy=False)
    if default is None:
        raise KeyError(f"table has no column {name!r}")
    return np.full(len(np.asarray(table["run_uid"])), default, dt)


def _nrows(table: Mapping[str, Any]) -> int:
    lens = {k: len(np.asarray(v)) for k, v in table.items()}
    if len(set(lens.values())) > 1:
        raise ValueError(f"columns differ in length: {lens}")
    return next(iter(lens.values()), 0)


def pad_ragged(
    flat: np.ndarray, lengths: np.ndarray, width: int | None = None, fill: float = 0.0
) -> np.ndarray:
    """将变长行（如 teacher 概率）打包为 [B, width] 的 float32 矩阵。

    第 i 行为 ``flat[o_i : o_i + lengths[i]]``，其中 ``o_i = sum(lengths[:i])``；
    ``lengths[i]`` 及之后的位置填充为 ``fill``。NaN 行（无 teacher）在其有效
    长度内保持为 NaN。
    """
    flat = np.asarray(flat, np.float32)
    lengths = np.asarray(lengths, np.int64)
    if int(lengths.sum()) != len(flat):
        raise ValueError(f"lengths sum to {int(lengths.sum())}, flat has {len(flat)}")
    w = int(lengths.max(initial=0)) if width is None else int(width)
    if lengths.size and int(lengths.max()) > w:
        raise ValueError(f"a row is longer ({int(lengths.max())}) than width {w}")
    out = np.full((len(lengths), w), fill, np.float32)
    rows = np.repeat(np.arange(len(lengths)), lengths)
    offs = np.concatenate([[0], np.cumsum(lengths)[:-1]]) if lengths.size else lengths
    cols = np.arange(len(flat)) - np.repeat(offs, lengths)
    out[rows, cols] = flat
    return out


# ── 每条存储行的奖励 ─────────────────────────────────────────────────────


def row_rewards(step_reward: np.ndarray, stored: np.ndarray) -> np.ndarray:
    """将单局 run 的逐步奖励汇总到其存储行上（即 ``reward`` 列）。

    ``step_reward[s]`` 是环境步 s 之后转移的奖励，涵盖包括自动推进在内的每一步；
    ``stored[s]`` 标记哪些步成为了存储行。每条存储行获得从其对应步到下一条
    存储步之间的全部奖励；最后一条获得直至终态的全部奖励。第一条存储步之前的
    奖励归入第一条存储行，从而保证所有存储行之和精确等于整局 run 的总奖励（T4）。
    """
    r = np.asarray(step_reward, np.float64)
    idx = np.flatnonzero(np.asarray(stored, bool))
    if idx.size == 0:
        raise ValueError("a run needs at least one stored row")
    out = np.add.reduceat(r, idx)
    out[0] += r[: idx[0]].sum()
    return out


# ── 回报（Returns） ──────────────────────────────────────────────────────


def _scan(delta: np.ndarray, nxt: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """在由多条链组成的森林上计算 ``A[i] = delta[i] + mult[i] · A[nxt[i]]``（``nxt = -1`` 表示链尾）。

    指针跳跃（pointer jumping）：每轮将每个节点沿链累加的距离翻倍，因此长度为 L
    的链约需 log2(L) 轮向量化迭代。求和结合顺序与顺序递推不同，仅在浮点舍入
    量级（约 1e-16）上存在差异。
    """
    s = np.asarray(delta, np.float64).copy()
    j = np.asarray(nxt, np.int64).copy()
    p = np.where(j >= 0, np.asarray(mult, np.float64), 0.0)
    act = np.flatnonzero(j >= 0)
    while act.size:
        jj = j[act]
        s[act] = s[act] + p[act] * s[jj]
        p[act] = p[act] * p[jj]
        j[act] = j[jj]
        act = act[j[act] >= 0]
    return s


@dataclass(eq=False)
class Returns:
    """`compute_returns` 的输出，与输入 table 的行对齐。

    - ``adv``、``target``（float64）：原始 advantage 与价值目标（adv + V）。
      本次迭代不参与训练的行上为 NaN。
    - ``trained``：本次迭代需计算 loss 的行。价值损失与 teacher 项作用于
      其中所有行。
    - ``pi``：参与训练且由 student 执行的行。用于 PPO、advantage 矩及统计指标。
    - ``held``：继续等待的 run 行；`HoldBack.carry` 精确保留这些行。
    - ``dormant``：本次迭代未发来任何新行（既无终态也无 bootstrap 行）的 run
      所对应的暂存行。其 age 保持不变。
    - ``overdue``：等待超过 ``hold_iters + 2`` 次迭代的行（按 ``waited`` 计，
      包含 dormant 迭代）。正常运行时应为空；若某行永远无法离开（发生泄漏），
      会一直留在该集合中（对应统计项 ``rows_overdue``）。
    - ``boot_w``：截断处（bootstrap）价值在该行 target 中的权重；若链到达终态
      或下一条 run 行则为 0，未训练行上为 NaN。
    - ``succ``：该行后继在 table 中的索引（所属 run 在 table 中的下一行，
      可能是其 bootstrap 行）；run 的最后一行为 -1。
    - ``order``：table 按 (run_uid, t) 排序的索引顺序。
    """

    adv: np.ndarray
    target: np.ndarray
    trained: np.ndarray
    pi: np.ndarray
    held: np.ndarray
    dormant: np.ndarray
    overdue: np.ndarray
    boot_w: np.ndarray
    succ: np.ndarray
    order: np.ndarray

    def stats(self, table: Mapping[str, Any]) -> dict[str, float]:
        comb = _col(table, "is_combat", bool)
        age = _col(table, "age", np.int64, default=0)
        tc, tr = self.trained & comb, self.trained & ~comb
        return {
            "rows_trained": int(self.trained.sum()),
            "rows_trained_combat": int(tc.sum()),
            "rows_trained_run": int(tr.sum()),
            "rows_pi": int(self.pi.sum()),
            "rows_held": int(self.held.sum()),
            "rows_dormant": int(self.dormant.sum()),
            "rows_overdue": int(self.overdue.sum()),
            "boot_w_combat": float(self.boot_w[tc].mean()) if tc.any() else math.nan,
            "boot_w_run": float(self.boot_w[tr].mean()) if tr.any() else math.nan,
            "age_run_mean": float(age[tr].mean()) if tr.any() else math.nan,
            "age_run_max": int(age[tr].max()) if tr.any() else 0,
        }


def compute_returns(
    table: Mapping[str, Any],
    values: np.ndarray,
    *,
    lam_c: float = LAM_C,
    lam_r: float = LAM_R,
    hold_iters: int = HOLD_ITERS,
    seed_group: int = 1,
    run_seeds: np.ndarray | None = None,
) -> Returns:
    """在单次迭代的 table 上计算双链 GAE（γ = 1，见模块文档字符串）。

    读取的列：run_uid、t、is_combat、reward、done、bootstrap、actor，以及若存在
    则读取 ``age`` / ``waited`` / ``carried``（由 `HoldBack.join` 添加；新行
    的 age 为 0）。一条 run 行参与训练当且仅当其所在 run 在本 table 中结束，或
    其 age 至少达到 ``hold_iters``（0 表示不启用 hold-back：run 行像 combat 行
    一样直接截断）。启用同种子分组（``seed_group > 1`` 且传入 ``run_seeds``）时，
    已结束的完整对局会继续暂存至同种子已结束局数达到 ``seed_group`` 或该局最大
    ``age >= hold_iters``，从而消除异步起止带来的幸存者偏差。``waited`` 仅用于
    计算 ``overdue``。
    当 table 格式非法时抛出 ValueError：存在重复的 (run_uid, t)、bootstrap 或
    done 行不在所在 run 末尾、carried 行为 combat 或 bootstrap 行、包含新行的
    run 既无终态也无 bootstrap 行，或被用到的 value / reward 存在非有限值。
    """
    run = _col(table, "run_uid", np.int64)
    n = len(run)
    t = _col(table, "t", np.int64)
    comb = _col(table, "is_combat", bool)
    rew = _col(table, "reward", np.float64)
    done = _col(table, "done", bool)
    boot = _col(table, "bootstrap", bool)
    actor = _col(table, "actor", np.int64)
    age = _col(table, "age", np.int64, default=0)
    carried = _col(table, "carried", bool, default=False)
    overdue = _col(table, "waited", np.int64, default=0) > hold_iters + 2
    v_in = np.asarray(values, np.float64)
    if v_in.shape != (n,):
        raise ValueError(f"values have shape {v_in.shape}, want ({n},)")
    if n == 0:
        e = np.zeros(0)
        b = np.zeros(0, bool)
        i = np.zeros(0, np.int64)
        return Returns(
            adv=e,
            target=e.copy(),
            trained=b,
            pi=b.copy(),
            held=b.copy(),
            dormant=b.copy(),
            overdue=b.copy(),
            boot_w=e.copy(),
            succ=i,
            order=i.copy(),
        )

    order = np.lexsort((t, run))
    r_, t_, c_, w_, d_, b_, a_, g_, k_, v_ = (
        x[order] for x in (run, t, comb, rew, done, boot, actor, age, carried, v_in)
    )
    pos = np.arange(n)
    same = np.zeros(n, bool)  # same[p]：第 p + 1 行是否属于同一局 run
    same[:-1] = r_[1:] == r_[:-1]
    dup = same[:-1] & (t_[1:] <= t_[:-1])
    if dup.any():
        p = int(np.flatnonzero(dup)[0])
        raise ValueError(f"run {r_[p]}: t {t_[p]} appears twice")
    last = ~same
    first = np.ones(n, bool)
    first[1:] = ~same[:-1]
    starts, ends = np.flatnonzero(first), np.flatnonzero(last)
    rid = np.cumsum(first) - 1  # 每个排序后行对应的 run 索引

    def _bad(mask: np.ndarray, what: str) -> None:
        if mask.any():
            p = int(np.flatnonzero(mask)[0])
            raise ValueError(f"run {r_[p]}, t {t_[p]}: {what}")

    _bad(b_ & ~last, "a bootstrap row must be the last row of its run")
    _bad(d_ & ~b_ & ~last, "a done row must be the last row of its run")
    _bad(k_ & (c_ | b_), "carried rows must be run rows, never combat or bootstrap rows")
    end_boot = b_[ends]
    end_term = d_[ends] & ~b_[ends]
    open_run = ~end_boot & ~end_term
    has_fresh = np.logical_or.reduceat(~k_, starts)
    _bad((open_run & has_fresh)[rid] & last, "new rows but neither a terminal nor a bootstrap row")
    dorm = open_run[rid]  # 仅有暂存行且无结尾：无需计算
    run_ended = end_term | (end_boot & d_[ends])
    ended = run_ended[rid]

    cn = c_ & ~b_  # combat 链节点
    rn = ~c_ & ~b_ & ~dorm  # run 链节点
    _bad(~dorm & ~np.isfinite(v_), "value is not finite")
    _bad((cn | rn) & ~np.isfinite(w_), "reward is not finite")

    succ = np.where(same, pos + 1, -1)
    has_s = succ >= 0
    vnext = np.zeros(n)
    vnext[has_s] = v_[succ[has_s]]
    delta = np.zeros(n)
    nxt = np.full(n, -1, np.int64)
    mult = np.zeros(n)

    # Combat 链：仅当后继是非 bootstrap 的 combat 行时才继续延伸。
    delta[cn] = w_[cn] + vnext[cn] - v_[cn]
    ci = np.flatnonzero(cn & has_s)
    cs = succ[ci]
    ok = c_[cs] & ~b_[cs]
    nxt[ci[ok]] = cs[ok]
    mult[cn] = lam_c

    # Run 链跨越每局 run 的所有 run 行；R(i→j) 通过局部段求和计算（精确无误差）。
    rp = np.flatnonzero(rn)
    nq = np.full(rp.size, -1, np.int64)
    if rp.size > 1:
        same_r = rid[rp[1:]] == rid[rp[:-1]]
        nq[:-1][same_r] = rp[1:][same_r]
    r_eff = np.where(b_, 0.0, w_)
    seg = np.unique(np.concatenate([rp, starts, np.flatnonzero(b_)]))
    seg_sum = np.add.reduceat(r_eff, seg)
    big_r = seg_sum[np.searchsorted(seg, rp)]
    hq = nq >= 0
    vend = np.zeros(rp.size)
    vend[hq] = v_[nq[hq]]
    e_end = ends[rid[rp[~hq]]]  # 该 run 的最后一行：bootstrap（截断）或终态
    vend[~hq] = np.where(b_[e_end], v_[e_end], 0.0)
    delta[rp] = big_r + vend - v_[rp]
    nxt[rp] = nq
    mult[rp] = lam_r

    adv_s = _scan(delta, nxt, mult)

    # 截断价值的权重：在从截断处 bootstrap 的链尾处为 1。
    cut_end = np.zeros(n)
    ce = np.flatnonzero(cn & (nxt < 0) & has_s)
    cut_end[ce] = b_[succ[ce]]
    cut_end[rp[~hq]] = b_[e_end]
    bw_s = _scan(cut_end, nxt, mult)

    if int(seed_group) > 1 and run_seeds is not None:
        rs_ = np.asarray(run_seeds, np.int64)[order]
        run_seed_val = rs_[ends]
        run_max_age = np.maximum.reduceat(g_, starts)
        ended_full = run_ended & (run_seed_val > 0)
        if ended_full.any():
            _, inv_s, cnt_s = np.unique(
                run_seed_val[ended_full], return_inverse=True, return_counts=True
            )
            grp_max_age = np.zeros(len(cnt_s), np.int64)
            np.maximum.at(grp_max_age, inv_s, run_max_age[ended_full])
            grp_ready = np.ones(len(starts), bool)
            grp_ready[ended_full] = (cnt_s[inv_s] >= int(seed_group)) | (
                grp_max_age[inv_s] >= hold_iters
            )
            release = (ended & grp_ready[rid]) | (g_ >= hold_iters)
        else:
            release = ended | (g_ >= hold_iters)
    else:
        release = ended | (g_ >= hold_iters)
    trained = cn | (rn & release)
    held = (rn & ~release) | dorm
    adv_s = np.where(trained, adv_s, np.nan)
    tgt_s = adv_s + v_
    bw_s = np.where(trained, bw_s, np.nan)
    pi_s = trained & (a_ == ACTOR_STUDENT)
    succ_s = np.where(has_s, order[np.maximum(succ, 0)], -1)

    def back(x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        out[order] = x
        return out

    return Returns(
        adv=back(adv_s),
        target=back(tgt_s),
        trained=back(trained),
        pi=back(pi_s),
        held=back(held),
        dormant=back(dorm),
        overdue=overdue,
        boot_w=back(bw_s),
        succ=back(succ_s),
        order=order,
    )


def seed_group_rloo(
    table: Mapping[str, Any],
    ret: Returns,
    run_seeds: np.ndarray,
    *,
    alpha: float = -1.0,
) -> tuple[np.ndarray, dict[str, float | int]]:
    """同种子留一法控制变量（RLOO Control Variate，不改变 `ret.target`）：
    对本轮同种子一起释放的多局完整对局，以其余同种子兄弟对局在起点处的 GAE 残差
    均值 `delta_{s,-u}` 估计种子运气偏置，并从局外策略 advantage 中减去 `alpha * delta`。
    `alpha < 0` 时按本批次最优控制变量公式 `clip(Cov / Var, 0, 1)` 自适应估计。"""
    comb = _col(table, "is_combat", bool)
    seeds = np.asarray(run_seeds, np.int64)
    ooc_tr = np.asarray(ret.pi, bool) & ~comb & (seeds > 0)
    empty_stats: dict[str, float | int] = {
        "groups": 0,
        "runs": 0,
        "rows": 0,
        "corr": 0.0,
        "alpha": 0.0,
        "var_red": 0.0,
    }
    if not ooc_tr.any():
        return ret.adv, empty_stats

    run_uid = _col(table, "run_uid", np.int64)
    t_col = _col(table, "t", np.int64)
    idx = np.flatnonzero(ooc_tr)
    # 按 (run_uid, t) 排序以精确取出每局最早的 OOC 行（起点残差）及同局行切片。
    ord_i = idx[np.lexsort((t_col[idx], run_uid[idx]))]
    u_ord = run_uid[ord_i]
    first = np.ones(len(ord_i), bool)
    first[1:] = u_ord[1:] != u_ord[:-1]
    u_starts = np.flatnonzero(first)
    u_ends = np.append(u_starts[1:], len(ord_i))
    u_first_row = ord_i[u_starts]
    u_seed = seeds[u_first_row]
    u_res = ret.adv[u_first_row]
    # 仅起点行 t==0 的完整局可作为同种子起点残差；超时局部释放的半截局（t>0）不混入兄弟均值。
    u_is_start = t_col[u_first_row] == 0

    by_seed: dict[int, list[int]] = {}
    for k, s in enumerate(u_seed.tolist()):
        if u_is_start[k]:
            by_seed.setdefault(s, []).append(k)

    cv = np.zeros(len(ret.adv), np.float64)
    ooc_step = np.zeros(len(ret.adv), np.int64)
    matched = np.zeros(len(ret.adv), bool)
    n_groups = 0
    n_runs = 0
    for ks in by_seed.values():
        m = len(ks)
        if m < 2:
            continue
        n_groups += 1
        n_runs += m
        total = sum(float(u_res[k]) for k in ks)
        denom = float(m - 1)
        for k in ks:
            delta_loo = (total - float(u_res[k])) / denom
            rows_k = ord_i[u_starts[k] : u_ends[k]]
            cv[rows_k] = delta_loo
            ooc_step[rows_k] = np.arange(len(rows_k), dtype=np.int64)
            matched[rows_k] = True

    n_rows = int(matched.sum())
    if n_rows < 2:
        return ret.adv, empty_stats

    x = cv[matched]
    y = ret.adv[matched]
    vx = float(np.var(x))
    vy = float(np.var(y))
    cov = float(np.mean((x - x.mean()) * (y - y.mean())))
    corr = cov / math.sqrt(vx * vy) if (vx > 1e-12 and vy > 1e-12) else 0.0
    if alpha < 0.0:
        alpha_global = float(np.clip(cov / max(vx, 1e-12), 0.0, 1.0)) if vx > 1e-12 else 0.0
    else:
        alpha_global = float(alpha)

    adj = ret.adv.copy()
    bucket_stats: dict[str, dict[str, float | int]] | None = None
    # 多幕完整局（含 >=16 步局外决策）在自适应 alpha<0 模式下按局外步数分 5 桶各自中心化拟合 alpha_b：
    # 既在前期（NEOW/一幕）释放 ~25–29% 方差削减，又避免三幕过校正与幸存者均值偏移。
    if alpha < 0.0 and int(ooc_step[matched].max()) >= 16:
        bucket_defs = (
            ("b0_neow", 0, 1),
            ("b1_a1", 1, 16),
            ("b2_a12", 16, 31),
            ("b3_a23", 31, 51),
            ("b4_a3", 51, 1 << 30),
        )
        bucket_stats = {}
        w_alpha_sum = 0.0
        for name, lo, hi in bucket_defs:
            mb = matched & (ooc_step >= lo) & (ooc_step < hi)
            nb = int(mb.sum())
            if nb == 0:
                continue
            xb = cv[mb]
            yb = ret.adv[mb]
            xb_c = xb - float(xb.mean())
            vxb = float(np.var(xb_c))
            vyb = float(np.var(yb))
            if nb >= 64 and vxb > 1e-12 and vyb > 1e-12:
                covb = float(np.mean(xb_c * (yb - float(yb.mean()))))
                corrb = covb / math.sqrt(vxb * vyb)
                ab = float(np.clip(covb / vxb, 0.0, 1.0))
            else:
                corrb = corr
                ab = alpha_global
            adj_b = yb - ab * xb_c
            adj[mb] = adj_b
            vrb = 1.0 - float(np.var(adj_b)) / max(vyb, 1e-12) if vyb > 1e-12 else 0.0
            w_alpha_sum += ab * nb
            bucket_stats[name] = {
                "n": nb,
                "corr": corrb,
                "alpha": ab,
                "var_red": vrb,
            }
        alpha_used = w_alpha_sum / float(n_rows)
    else:
        alpha_used = alpha_global
        adj[matched] = y - alpha_used * x

    var_red = 1.0 - float(np.var(adj[matched])) / max(vy, 1e-12) if vy > 1e-12 else 0.0
    out_stats: dict[str, Any] = {
        "groups": n_groups,
        "runs": n_runs,
        "rows": n_rows,
        "corr": corr,
        "alpha": alpha_used,
        "var_red": var_red,
    }
    if bucket_stats is not None:
        out_stats["buckets"] = bucket_stats
    return adj, out_stats


#: `Cfg.adv_filter` 的可选模式。
ADV_FILTER_MODES = ("off", "pi", "pi+v")
#: 过滤器在滑动最大 |advantage| 中赋予单次迭代最大值的权重
#: （Gigaflow 的 beta，arXiv 2502.03349 附录 C）。
ADV_FILTER_EWMA = 0.25
#: `Cfg.adv_filter_beta_cap` 的默认值：重缩放（rescale）对某种决策类型的
#: 熵系数最多放大的倍数。
ADV_FILTER_BETA_CAP = 4.0


def adv_filter_keep(
    adv: np.ndarray,
    trained: np.ndarray,
    a_max_prev: float | None,
    *,
    frac: float,
    ewma: float = ADV_FILTER_EWMA,
) -> tuple[np.ndarray, float, float]:
    """Gigaflow 的 advantage 过滤器（GH #1538）：返回 ``(keep, a_max, eta)``。

    ``a_max`` 是单次迭代训练行上 |原始 advantage| 的滑动最大值：首次运行
    （``a_max_prev`` 为 None）时取本轮迭代自身的最大值，之后按
    ``(1 - ewma) * a_max_prev + ewma * max`` 更新。``eta = frac * a_max``，
    ``keep`` 标记满足 |advantage| >= eta 的训练行。若本轮迭代无训练行，
    则保持 ``a_max_prev`` 不变。
    """
    tr = np.asarray(trained, bool)
    a = np.abs(np.asarray(adv, np.float64))
    if not tr.any():
        return np.zeros(len(tr), bool), (math.nan if a_max_prev is None else a_max_prev), math.nan
    if not np.isfinite(a[tr]).all():
        raise ValueError("advantages of trained rows must be finite")
    top = float(a[tr].max())
    a_max = top if a_max_prev is None else (1.0 - ewma) * float(a_max_prev) + ewma * top
    eta = float(frac) * a_max
    keep = tr.copy()
    keep[tr] = a[tr] >= eta
    return keep, a_max, eta


def explained_variance(target: np.ndarray, values: np.ndarray, mask: np.ndarray) -> float:
    """在 ``mask`` 标记的行上计算 1 - Var(target - V) / Var(target)（少于 2 行时返回 NaN）。"""
    m = np.asarray(mask, bool)
    if m.sum() < 2:
        return math.nan
    y = np.asarray(target, np.float64)[m]
    d = y - np.asarray(values, np.float64)[m]
    return 1.0 - float(np.var(d)) / max(1e-12, float(np.var(y)))


# ── 暂存队列（Hold-back） ────────────────────────────────────────────────


class HoldBack:
    """等待所在 run 结束或达到释放龄期的 run 行队列（§6 Returns）。

    `HoldBack` 会携带其保留行在 table 中的每一列，包括固定宽度的二维数值列
    （padded Token、经 `pad_ragged` 对齐的 teacher 概率），并由 `to_dict` 保存。
    或者，learner 也可自行保存暂存行的输入，并通过其添加的列（如 ``ref``）进行索引。
    `join` 会新增三列：``age`` 记录在所属 run 有新行发来的迭代中，该行已等待的
    迭代次数——run 处于 dormant 时冻结，达到 ``hold_iters`` 时参与训练；``waited``
    记录总等待迭代次数（包含 dormant 迭代）；``carried`` 标记来自本队列的行。
    每条保留行的 ``reward`` 会累加其自身奖励以及它之后离开 table 的所有行的奖励，
    直至下一条保留行或截断处。

    **重启（Restarts）。** 重启会连同 worker 一起丢失所有未结束的 run，而丢失的
    run 不会再发来新行（segment uid 带有会话标识）。其暂存行将永久处于 dormant
    状态：永远不会训练、永远不会离开，并一直滞留在后续所有 table、row batch 与
    状态中。因此恢复会话会在首次 `join` 之前调用 `resume`（等价于对每条暂存行
    所属的 run 调用 `drop`）。这会丢弃全部暂存行（重启时约 39K 行，不到单次迭代
    131,072 行的三分之一），因此暂存行的输入无需跨重启保留。`Returns.overdue`
    （统计项 ``rows_overdue``）统计等待超过 ``hold_iters + 2`` 次迭代的行；
    正常运行时应恒为 0，从而任何泄漏都会在统计指标中暴露。
    """

    def __init__(self, hold_iters: int = HOLD_ITERS) -> None:
        self.hold_iters = int(hold_iters)
        self.cols: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.cols["run_uid"]) if self.cols else 0

    def join(self, fresh: Mapping[str, Any]) -> dict[str, np.ndarray]:
        """拼接本次迭代的 table：先是暂存行，随后是本次新行（age 为 0）。

        ``fresh`` 包含本次迭代存储的新行以及 bootstrap 行。其列集合必须与暂存行
        一致（不含 age、waited 和 carried）。``reward`` 转为 float64 以确保
        折叠求和精确。
        """
        f = {k: np.asarray(v) for k, v in fresh.items()}
        for k in ("age", "waited", "carried"):
            if k in f:
                raise ValueError(f"fresh rows must not have a {k!r} column")
        n = _nrows(f)
        f["reward"] = f["reward"].astype(np.float64)
        f["age"] = np.zeros(n, np.int64)
        f["waited"] = np.zeros(n, np.int64)
        f["carried"] = np.zeros(n, bool)
        if not self.cols:
            return f
        if set(self.cols) != set(f):
            raise ValueError(
                f"fresh columns {sorted(f)} differ from the held rows' {sorted(self.cols)}"
            )
        return {k: np.concatenate([self.cols[k], f[k]]) for k in f}

    def carry(self, table: Mapping[str, Any], ret: Returns) -> None:
        """保留 ``ret.held`` 行至下一次迭代：折叠奖励并将龄期加 1。

        dormant 行的 ``age`` 保持不变；每条保留行的 ``waited`` 均递增 1。
        """
        keep = np.asarray(ret.held, bool)
        if len(keep) != _nrows(table):
            raise ValueError("ret does not belong to this table")
        if not keep.any():
            self.cols = {}
            return
        order = ret.order
        run_s = _col(table, "run_uid", np.int64)[order]
        boot_s = _col(table, "bootstrap", bool)[order]
        comb_s = _col(table, "is_combat", bool)[order]
        rew_s = _col(table, "reward", np.float64)[order]
        keep_s = keep[order]
        n = len(order)
        first = np.ones(n, bool)
        first[1:] = run_s[1:] != run_s[:-1]
        # 保留行必定是所在 run 中最新的 run 行：其后不可能出现已释放的 run 行。
        rp = np.flatnonzero(~comb_s & ~boot_s)
        if rp.size > 1:
            same = run_s[rp[1:]] == run_s[rp[:-1]]
            if np.any(same & keep_s[rp[:-1]] & ~keep_s[rp[1:]]):
                raise ValueError("a released run row follows a held one in the same run")
        kp = np.flatnonzero(keep_s)
        seg = np.unique(np.concatenate([kp, np.flatnonzero(first), np.flatnonzero(boot_s)]))
        sums = np.add.reduceat(np.where(boot_s, 0.0, rew_s), seg)
        folded = sums[np.searchsorted(seg, kp)]
        idx = order[kp]
        new = {k: np.asarray(v)[idx] for k, v in table.items()}
        new["reward"] = folded
        # 若某局已结束的对局因等待同种子兄弟而继续暂存，将其最后一条保留 OOC 行标记为
        # done=True（其 folded reward 已折叠终局奖励），下轮可精确复现终局 GAE 与目标。
        done_s = _col(table, "done", bool)[order]
        last_s = np.ones(n, bool)
        last_s[:-1] = run_s[:-1] != run_s[1:]
        rid_s = np.cumsum(first) - 1
        run_term = (done_s & ~boot_s)[last_s]
        if run_term.any():
            kept_rid = rid_s[kp]
            kept_last = np.ones(len(kp), bool)
            kept_last[:-1] = kept_rid[:-1] != kept_rid[1:]
            mark = kept_last & run_term[kept_rid]
            if mark.any():
                new["done"] = np.asarray(new["done"], bool).copy()
                new["done"][mark] = True
        age = _col(table, "age", np.int64, default=0)[idx]
        new["age"] = age + np.where(np.asarray(ret.dormant, bool)[idx], 0, 1)
        new["waited"] = _col(table, "waited", np.int64, default=0)[idx] + 1
        new["carried"] = np.ones(len(idx), bool)
        self.cols = new

    def resume(self) -> int:
        """启动恢复会话：丢弃所有暂存行并返回丢弃数量。

        重启时滞留的每一行都属于重启丢失的 run，因此永远不会参与训练（见类文档字符串）。
        每次恢复会话应在首次 `join` 之前、对会话及各 rank 的起始状态调用一次。
        重复调用无副作用并返回 0。丢弃的代价仅为这些行的训练样本：按每周 4-6 次重启
        计算，总计不到 2 次迭代的行数（总迭代数约 70,000 次）。
        """
        n = len(self)
        self.cols = {}
        return n

    def drop(self, run_uids: Iterable[int]) -> int:
        """移除永远不会再发来新行的 run（出错）对应的暂存行，并返回移除数量。"""
        if not self.cols:
            return 0
        gone = np.isin(self.cols["run_uid"], np.asarray(list(run_uids), np.int64))
        if gone.any():
            self.cols = {k: v[~gone] for k, v in self.cols.items()}
        return int(gone.sum())

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_iters": self.hold_iters,
            "cols": {k: _pack(v) for k, v in self.cols.items()},
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> HoldBack:
        h = cls(int(d["hold_iters"]))
        h.cols = {k: _unpack(v) for k, v in d["cols"].items()}
        return h


# ── Advantage 归一化 ─────────────────────────────────────────────────────


def _pooled(a: np.ndarray) -> tuple[float, float]:
    """计算单个 advantage 池的普通均值与标准差（下界与 `AdvNorm.std` 相同）。"""
    m = float(np.mean(a))
    return m, math.sqrt(max(1e-6, float(np.mean(a * a)) - m * m))


class AdvNorm:
    """按决策类型维护指数加权的 advantage 矩（§6 Advantages）。

    **矩统计（Moments）。** 某种类型的前 ``min_rows``（64）行直接将其矩设为
    a 与 a² 的普通均值（达到 ``min_rows`` 的那一整个 batch 全部计入）。此后，
    每个含 k 行的 batch 保留旧矩的 ``(1 - decay)^k`` 权重。这等价于按类型分别
    运行 `ppo.trainer.RunningMoments`（后者的首个 batch 无论大小直接初始化矩，
    即 ``min_rows = 1``）。标准差 std = sqrt(max(1e-6, E[a²] - E[a]²))，因此
    至少为 1e-3。仅使用 student 执行的行来更新。

    **归一化（Normalising）。** 计入本 batch 后已见过至少 ``min_rows`` 行的类型，
    使用自身矩进行归一化。此前则使用本 batch 中其所属大类（combat 或 out of combat）
    的合并矩；若该大类在本 batch 中也不足 ``min_rows`` 行，则回退到整个 batch 的
    合并矩。在 U0 早期，每局只出现一次的决策类型每次迭代仅产生少量 student 行，
    若直接用如此少的行估计自身矩，会在数十次迭代内将其归一化 advantage 放大至约 10 倍。
    """

    def __init__(
        self, n_types: int = N_TYPES, decay: float = 5e-4, min_rows: int = ADV_MIN_ROWS
    ) -> None:
        if int(min_rows) < 1:
            raise ValueError(f"min_rows must be at least 1, not {min_rows}")
        self.decay = float(decay)
        self.min_rows = int(min_rows)
        self.mean = np.zeros(n_types)
        self.sq = np.ones(n_types)
        self.count = np.zeros(n_types, np.int64)  # 每种类型已见过的行数

    @property
    def inited(self) -> np.ndarray:
        """已经见过至少一行的类型掩码。"""
        return self.count > 0

    def update(self, adv: np.ndarray, dtype: np.ndarray) -> None:
        a = np.asarray(adv, np.float64)
        d = np.asarray(dtype, np.int64)
        n_t = len(self.mean)
        if a.shape != d.shape:
            raise ValueError("adv and dtype differ in shape")
        if d.size and (d.min() < 0 or d.max() >= n_t):
            raise ValueError(f"dtype outside [0, {n_t})")
        if not np.all(np.isfinite(a)):
            raise ValueError("advantages must be finite")
        cnt = np.bincount(d, minlength=n_t)
        s1 = np.bincount(d, weights=a, minlength=n_t)
        s2 = np.bincount(d, weights=a * a, minlength=n_t)
        has = cnt > 0
        bm = np.where(has, s1 / np.maximum(cnt, 1), 0.0)
        bs = np.where(has, s2 / np.maximum(cnt, 1), 0.0)
        warm = has & (self.count >= self.min_rows)
        cold = has & ~warm
        # 预热期：迄今为止所有行的普通均值（对首次出现的类型即当前 batch 的均值）。
        w = self.count[cold] / (self.count[cold] + cnt[cold])
        self.mean[cold] = w * self.mean[cold] + (1.0 - w) * bm[cold]
        self.sq[cold] = w * self.sq[cold] + (1.0 - w) * bs[cold]
        keep = (1.0 - self.decay) ** cnt[warm]
        self.mean[warm] = keep * self.mean[warm] + (1.0 - keep) * bm[warm]
        self.sq[warm] = keep * self.sq[warm] + (1.0 - keep) * bs[warm]
        self.count += cnt

    def std(self) -> np.ndarray:
        return np.sqrt(np.maximum(1e-6, self.sq - self.mean * self.mean))

    def normalize(
        self, adv: np.ndarray, dtype: np.ndarray, combat: np.ndarray | None = None
    ) -> np.ndarray:
        """对一个 batch 的 advantage 进行归一化（见类文档字符串）。

        ``combat``（逐行布尔值）将 batch 划分为两个大类；为 None 时所有行归入同一大类。
        """
        a = np.asarray(adv, np.float64)
        d = np.asarray(dtype, np.int64)
        fam = np.zeros(a.shape, bool) if combat is None else np.asarray(combat, bool)
        if d.shape != a.shape or fam.shape != a.shape:
            raise ValueError("adv, dtype and combat differ in shape")
        mean, std = self.mean[d], self.std()[d]
        cold = self.count[d] < self.min_rows
        if cold.any():
            whole = _pooled(a)
            for f in (False, True):
                rows = cold & (fam == f)
                if rows.any():
                    in_f = fam == f
                    m, s = _pooled(a[in_f]) if int(in_f.sum()) >= self.min_rows else whole
                    mean[rows], std[rows] = m, s
        return (a - mean) / std

    def update_normalize(
        self,
        adv: np.ndarray,
        dtype: np.ndarray,
        mask: np.ndarray,
        combat: np.ndarray | None = None,
    ) -> np.ndarray:
        """先用 ``mask`` 选中的行更新矩，再将其作为一个 batch 归一化；其余位置为 NaN。"""
        m = np.asarray(mask, bool)
        a = np.asarray(adv, np.float64)
        d = np.asarray(dtype, np.int64)
        self.update(a[m], d[m])
        out = np.full(len(a), np.nan)
        out[m] = self.normalize(a[m], d[m], None if combat is None else np.asarray(combat, bool)[m])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "min_rows": self.min_rows,
            "mean": self.mean.tolist(),
            "sq": self.sq.tolist(),
            "count": self.count.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> AdvNorm:
        a = cls(len(d["mean"]), float(d["decay"]), int(d["min_rows"]))
        a.mean[:] = d["mean"]
        a.sq[:] = d["sq"]
        a.count[:] = d["count"]
        return a


# ── 损失函数（torch） ────────────────────────────────────────────────────

#: 填充类别（padded classes）的 logits 占位值。取有限值，防止前向或反向传播中
#: 出现 0 · log p 导致 NaN。
NEG = -1e9


def class_mask(n_classes: torch.Tensor, width: int) -> torch.Tensor:
    """[B, width] bool：对每行的合并类别 0 .. n_classes - 1 为 True。"""
    return torch.arange(width, device=n_classes.device)[None, :] < n_classes[:, None]


def masked_log_softmax(logits: torch.Tensor, n_classes: torch.Tensor) -> torch.Tensor:
    """对每行前 ``n_classes`` 个 logits 计算 fp32 log-softmax；填充类别约为 -1e9。

    pre-pass 中也应使用此函数，以确保 π_prox 与 π_θ 的掩码方式完全一致。
    """
    m = class_mask(n_classes, logits.shape[-1])
    return torch.log_softmax(logits.float().masked_fill(~m, NEG), dim=-1)


def logp_of(logits: torch.Tensor, n_classes: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
    """每行的 log π(action)（用于 pre-pass 的 π_prox）。"""
    lp = masked_log_softmax(logits, n_classes)
    return lp.gather(1, action.long()[:, None]).squeeze(1)


@dataclass(frozen=True)
class LossCfg:
    clip: float = 0.2  # 围绕 π_prox 的比率裁剪阈值
    is_clamp: float = 2.0  # IS weight（π_prox / π_behav）的截断上限
    dual_clip: float = 3.0  # 负 advantage 的 Dual-Clip 系数 c
    vf_coef: float = 0.5  # 价值损失 = vf_coef · (V - target)²
    # run（非战斗）行的价值损失系数；None 表示复用 `vf_coef`。run 行约占 lane 总行数的
    # 12%，因此其 Critic 仅分得相应比例的价值梯度；此项允许单独加权。统计指标仍对所有行
    # 统一使用 `vf_coef`。
    vf_coef_run: float | None = None
    # run（非战斗）行的策略损失权重；1.0 表示与战斗行等权。仅定向缩放 PPO 策略项
    # （不改价值损失与熵正则项）；统计指标 `ploss` 仍按未加权行累计，以便跨配置对比。
    ooc_pi_weight: float = 1.0


#: `LossRows` 中允许为 None 的列。
_OPTIONAL_ROWS = ("teacher", "floor_p", "floor_w")


@dataclass(eq=False)
class LossRows:
    """单个 micro-chunk 的逐行 loss 输入（均为同一设备上的长度 B 张量）。

    ``adv`` 是归一化后的 advantage（`AlgoState.normalize`），``target`` 是价值目标；
    在 ``pi`` 和 ``v`` 之外的位置允许为 NaN。``beta`` 和 ``ks`` 分别来自
    `IterSchedule.beta_rows` / `ks_rows`。``teacher`` 形状为 [B, A]（`pad_ragged`），
    无 teacher 的行为 NaN；所有行均无 teacher 时为 None。``floor_p`` 来自
    `IterSchedule.floor_rows`，``floor_w`` 为其逐行系数；未开启概率下限时均为 None。
    """

    n_classes: torch.Tensor  # int64
    action: torch.Tensor  # int64
    lp_prox: torch.Tensor  # float32，来自更新开始前的 pre-pass
    lp_behav: torch.Tensor  # float32，来自行动策略
    adv: torch.Tensor  # float32
    target: torch.Tensor  # float32
    pi: torch.Tensor  # bool：参与 PPO、熵奖励与策略统计的行
    v: torch.Tensor  # bool：参与价值损失与 teacher 项的行（训练行）
    beta: torch.Tensor  # float32：熵系数
    ks: torch.Tensor  # float32：teacher 项权重 λ_KS
    dtype: torch.Tensor  # int64：决策类型
    teacher: torch.Tensor | None = None  # float32 [B, A]
    # GH #1541 概率下限：每行的下限值 p（0 表示不启用）及其系数。
    # 两者均为 None 时表示没有任何行启用概率下限。
    floor_p: torch.Tensor | None = None  # float32
    floor_w: torch.Tensor | None = None  # float32

    @classmethod
    def from_numpy(cls, device: Any = "cpu", **cols: Any) -> LossRows:
        """从 numpy 列构建（关键字参数名与字段名一致）。"""
        dev = torch.device(device)
        if dev.type == "cuda":
            from .net import pin_upload

            int_keys = ("n_classes", "action", "dtype", "pi", "v")
            flt_keys = ("lp_prox", "lp_behav", "adv", "target", "beta", "ks")
            opt_flt = [k for k in ("floor_p", "floor_w") if cols.get(k) is not None]
            for k in (*int_keys, *flt_keys):
                if cols.get(k) is None:
                    raise KeyError(f"missing loss column {k!r}")
            iblk = np.stack([np.asarray(cols[k], np.int64) for k in int_keys], axis=0)
            fblk = np.stack(
                [np.asarray(cols[k], np.float32) for k in (*flt_keys, *opt_flt)], axis=0
            )
            gi = pin_upload(iblk, dev, pinned=True, reuse_stage=True)
            gf = pin_upload(fblk, dev, pinned=True, reuse_stage=True)
            out: dict[str, Any] = {
                "n_classes": gi[0],
                "action": gi[1],
                "dtype": gi[2],
                "pi": gi[3].bool(),
                "v": gi[4].bool(),
                "teacher": None,
                "floor_p": None,
                "floor_w": None,
            }
            for i, k in enumerate((*flt_keys, *opt_flt)):
                out[k] = gf[i]
            t = cols.get("teacher")
            if t is not None:
                out["teacher"] = pin_upload(
                    np.asarray(t, dtype=np.float32), dev, pinned=True, reuse_stage=True
                )
            return cls(**out)
        dt = {
            "n_classes": torch.int64,
            "action": torch.int64,
            "dtype": torch.int64,
            "pi": torch.bool,
            "v": torch.bool,
        }
        out = {}
        for k in cls.__dataclass_fields__:
            x = cols.get(k)
            if x is None:
                if k not in _OPTIONAL_ROWS:
                    raise KeyError(f"missing loss column {k!r}")
                out[k] = None
                continue
            h = torch.as_tensor(np.asarray(x), dtype=dt.get(k, torch.float32))
            out[k] = h.to(dev)
        return cls(**out)

    def index(self, idx: Any) -> LossRows:
        return LossRows(
            **{
                k: (None if getattr(self, k) is None else getattr(self, k)[idx])
                for k in self.__dataclass_fields__
            }
        )

    def to(self, device: Any) -> LossRows:
        return LossRows(
            **{
                k: (None if getattr(self, k) is None else getattr(self, k).to(device))
                for k in self.__dataclass_fields__
            }
        )


@dataclass(eq=False)
class LossOut:
    loss: torch.Tensor  # 标量，用于反向传播
    stats: dict[str, torch.Tensor]  # 已 detach 的求和统计项（见 `stats_means`）
    denom: float


_COMBAT_IDS: dict[str, torch.Tensor] = {}
_COMBAT_LUT: dict[str, torch.Tensor] = {}


def _combat_ids(device: torch.device) -> torch.Tensor:
    """将 `contracts.COMBAT_DTYPES` 转为 `device` 上的 int64 张量（带缓存）。"""
    key = str(device)
    t = _COMBAT_IDS.get(key)
    if t is None:
        t = torch.tensor(sorted(COMBAT_DTYPES), dtype=torch.int64, device=device)
        _COMBAT_IDS[key] = t
    return t


def _combat_lut(device: torch.device) -> torch.Tensor:
    """将 `contracts.COMBAT_DTYPES` 转为长度为 `N_TYPES` 的 bool 查找表（替代每 chunk `torch.isin`）。"""
    key = str(device)
    t = _COMBAT_LUT.get(key)
    if t is None:
        t = torch.zeros(N_TYPES, dtype=torch.bool, device=device)
        for i in COMBAT_DTYPES:
            t[i] = True
        _COMBAT_LUT[key] = t
    return t


def ppo_losses(
    logits: torch.Tensor | None,
    value: torch.Tensor,
    rows: LossRows,
    *,
    policy_on: bool = True,
    denom: float | None = None,
    cfg: LossCfg = LossCfg(),
    n_types: int = N_TYPES,
    check_actions: bool = True,
) -> LossOut:
    """计算单个 micro-chunk 上的更新损失（§6 Objective、Values、Entropy；§7 Loss）。

    每一项均为其对应行上的求和再除以 ``denom``：即整个 minibatch 在所有 rank 上的
    训练行总数（默认为当前 chunk 中 ``rows.v`` 的行数）。这样将所有 chunk 与 rank
    的梯度求和后，即得到 minibatch 均值的梯度。

    - value：在 ``v`` 行上计算 ``vf_coef · (V - target)²``，不做 value clipping
      （若设置了 ``vf_coef_run``，则在 run 行上改用该系数；价值统计项仍对所有行
      统一使用 ``vf_coef``，以便在不同配置间对比）；
    - PPO（``pi`` 行）：比率 ratio = π_θ/π_prox 按 ``clip`` 裁剪，乘以截断在
      ``is_clamp`` 以内的 IS weight（π_prox/π_behav），并对 A < 0 施加
      ``dual_clip · A`` 的 Dual-Clip；
    - 熵奖励（``pi`` 行）：在合并类别上计算 β · H / log(n_classes)；
    - teacher 项（``v`` 行中 ks > 0 且存在 teacher 的行）：
      λ_KS · KL(π_T ‖ π_S)，其梯度等价于 U0 交叉熵 H(π_T, π_S)；
    - 概率下限（``pi`` 行中 floor_p > 0 的行，GH #1541）：
      在该行所有有效类别上计算 floor_w · Σ_a max(0, log floor_p − log π(a))。

    ``policy_on=False``（V-warm 阶段）仅返回价值损失；此时 ``logits`` 可为 None。
    ``v`` 之外的行处于惰性状态：其输入（logits、value 及各列）在使用前均被替换，
    因此即使含 NaN 也不会流入 loss、统计项或关于 ``logits`` 和 ``value`` 的梯度。
    不过仍应避免将此类行放入 minibatch：网络前向内部产生的 NaN 依然会污染权重梯度。
    若有效行出现 n_classes < 2 或 action 越界，则抛出 ValueError（调用方若已在
    CPU 端一次性校验完毕，可传 ``check_actions=False`` 以避免每个 chunk 触发 CUDA 同步）。
    """
    v_m = rows.v.bool()
    pi_m = rows.pi.bool() & v_m
    if denom is None:
        denom = float(max(1, int(v_m.sum())))
    zero = torch.zeros_like(value, dtype=torch.float32)
    vt = torch.where(v_m, value.float(), zero)
    tgt = torch.where(v_m, rows.target.float(), zero)
    vmf = v_m.float()
    sq = (vt - tgt) ** 2 * vmf
    vl_rows = cfg.vf_coef * sq
    # `rows.dtype` 可能编码为 `char_idx * N_TYPES + dt`（见 update.py `ct_all`），
    # 取模还原基础决策类型，避免非 Ironclad（char_idx >= 1）战斗行被误判为局外行。
    dt_base = rows.dtype.long() % N_TYPES
    if cfg.vf_coef_run is None:
        vloss = vl_rows.sum() / denom
    else:
        combat = _combat_lut(rows.dtype.device)[dt_base]
        coef = torch.where(combat, cfg.vf_coef, float(cfg.vf_coef_run))
        vloss = (coef * sq).sum() / denom
    st: dict[str, torch.Tensor] = {
        "n_v": vmf.sum().detach(),
        "vloss": vl_rows.sum().detach(),
    }
    with torch.no_grad():  # 按决策类型的价值损失（仅用于统计）
        dv = torch.where(v_m, rows.dtype.long(), torch.zeros_like(rows.dtype.long()))
        st["n_v_t"] = torch.zeros(n_types, device=vt.device).index_add_(0, dv, vmf)
        st["vloss_t"] = torch.zeros(n_types, device=vt.device).index_add_(0, dv, vl_rows)
    if not policy_on:
        return LossOut(vloss, st, denom)
    if logits is None:
        raise ValueError("the policy terms need logits")
    b, width = logits.shape
    nc_raw = rows.n_classes.long()
    act_raw = rows.action.long()
    if check_actions:
        bad = v_m & ((nc_raw < 2) | (act_raw < 0) | (act_raw >= nc_raw) | (nc_raw > width))
        if bool(bad.any()):
            i = int(torch.nonzero(bad)[0])
            raise ValueError(
                f"row {i}: n_classes {int(nc_raw[i])}, action {int(act_raw[i])}, width {width}"
                " (a stored row needs 2 or more classes and an action among them)"
            )
    nc = torch.where(v_m, nc_raw, torch.full_like(nc_raw, 2))
    act = torch.where(v_m, act_raw, torch.zeros_like(act_raw))
    lg = torch.where(v_m[:, None], logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    cmask = class_mask(nc, width)
    lp_all = torch.log_softmax(lg.masked_fill(~cmask, NEG), dim=-1)
    lp = lp_all.gather(1, act[:, None]).squeeze(1)
    pim = pi_m.float()

    # 解耦 PPO（Hilton et al. 2021）结合 Dual-Clip（Ye et al. 2020）。
    # 对 log-ratio 钳位到 [-20, 20] 再做 exp：e^20 ≈ 4.85e8 远大于 clip/dual_clip/is_clamp，
    # 不改变任意正常行的损失与梯度，同时彻底杜绝极端小概率动作触发 fp32 exp→+inf 与 0*inf=NaN。
    lpp = torch.where(pi_m, rows.lp_prox.float(), zero)
    lpb = torch.where(pi_m, rows.lp_behav.float(), zero)
    a = torch.where(pi_m, rows.adv.float(), zero)
    d = torch.where(pi_m, lp - lpp, zero).clamp(-20.0, 20.0)
    ratio = d.exp()
    w_raw = (lpp - lpb).clamp(-20.0, 20.0).exp()
    w = w_raw.clamp(max=cfg.is_clamp)
    s1 = ratio * a
    s2 = ratio.clamp(1.0 - cfg.clip, 1.0 + cfg.clip) * a
    surr = torch.min(s1, s2)
    dual = cfg.dual_clip * a
    use_dual = (a < 0) & (surr < dual)
    surr = torch.where(use_dual, dual, surr)
    pl_rows = -(w * surr) * pim
    if math.isclose(cfg.ooc_pi_weight, 1.0, rel_tol=0.0, abs_tol=1e-9):
        pl_weighted = pl_rows
    else:
        if cfg.ooc_pi_weight < 0.0:
            raise ValueError(f"ooc_pi_weight must be >= 0, got {cfg.ooc_pi_weight}")
        combat_pi = _combat_lut(rows.dtype.device)[dt_base]
        pl_weighted = torch.where(combat_pi, 1.0, float(cfg.ooc_pi_weight)) * pl_rows

    # 合并类别上的熵，除以 log(n_classes) 归一化到 [0, 1]。
    p_all = lp_all.exp()
    h = -(torch.where(cmask, p_all * lp_all, torch.zeros_like(lp_all))).sum(-1)
    hn = (h / torch.log(nc.float())).clamp(0.0, 1.0)
    beta = torch.where(pi_m, rows.beta.float(), zero)
    eb_rows = beta * hn * pim

    # Teacher 项：在带有 teacher 的训练行上计算 λ_KS · KL(π_T ‖ π_S)。
    ks_w = torch.where(v_m, rows.ks.float(), zero)
    if rows.teacher is not None:
        if rows.teacher.shape != logits.shape:
            raise ValueError(f"teacher {tuple(rows.teacher.shape)} vs logits {(b, width)}")
        tp = rows.teacher.float()
        t_fin = torch.where(cmask, torch.isfinite(tp), torch.ones_like(cmask)).all(-1)
        t_ok = (ks_w > 0) & t_fin
        p_t = torch.where(cmask & t_ok[:, None], tp, torch.zeros_like(tp))
        ce_rows = -(p_t * lp_all).sum(-1)
        kl_rows = (torch.xlogy(p_t, p_t) - p_t * lp_all).sum(-1)
        missing = (ks_w > 0) & ~t_fin
    else:
        t_ok = torch.zeros_like(v_m)
        ce_rows = kl_rows = zero
        missing = ks_w > 0
    tkf = t_ok.float()
    ks_rows = ks_w * kl_rows * tkf

    # 概率下限：对低于 floor_p 的每个类别在 log π 上施加 hinge 惩罚。
    if rows.floor_p is not None and rows.floor_w is not None:
        fp = torch.where(pi_m, rows.floor_p.float(), zero)
        fw = torch.where(pi_m, rows.floor_w.float(), zero)
        f_on = (fp > 0) & (fw > 0)
        gap = (torch.log(fp.clamp_min(1e-30))[:, None] - lp_all).clamp_min(0.0)
        gap = torch.where(cmask & f_on[:, None], gap, torch.zeros_like(gap))
        fl_rows = fw * gap.sum(-1)
        fl_below = (gap > 0).float().sum(-1)
        flf = f_on.float()
    else:
        fl_rows = fl_below = flf = zero

    loss = vloss + (pl_weighted.sum() - eb_rows.sum() + ks_rows.sum() + fl_rows.sum()) / denom

    with torch.no_grad():
        k3 = (ratio - 1.0) - d  # 在所选动作处的 KL(π_prox ‖ π_θ) 估计值
        dt = torch.where(pi_m, rows.dtype.long(), torch.zeros_like(rows.dtype.long()))
        st.update(
            {
                "n_pi": pim.sum(),
                "ploss": pl_rows.sum(),
                "ent": (h * pim).sum(),
                "ent_n": (hn * pim).sum(),
                "ent_bonus": eb_rows.sum(),
                "kl": (k3 * pim).sum(),
                "clipfrac": (((ratio - 1.0).abs() > cfg.clip).float() * pim).sum(),
                "dualfrac": (use_dual.float() * pim).sum(),
                "isw": (w * pim).sum(),
                "is_clamped": ((w_raw > cfg.is_clamp).float() * pim).sum(),
                "n_ks": tkf.sum(),
                "n_ks_missing": missing.float().sum(),
                "ks_kl": (kl_rows * tkf).sum(),
                "ks_ce": (ce_rows * tkf).sum(),
                "ks_loss": ks_rows.sum(),
                # 按类型分桶的 teacher 项统计（使用训练行分桶，同 vloss_t）。
                "n_ks_t": torch.zeros(n_types, device=vt.device).index_add_(0, dv, tkf),
                "ks_kl_t": torch.zeros(n_types, device=vt.device).index_add_(0, dv, kl_rows * tkf),
                "n_fl": flf.sum(),
                "fl_loss": fl_rows.sum(),
                "fl_below": fl_below.sum(),
                "n_pi_t": torch.zeros(n_types, device=vt.device).index_add_(0, dt, pim),
                "ent_t": torch.zeros(n_types, device=vt.device).index_add_(0, dt, h * pim),
                "kl_t": torch.zeros(n_types, device=vt.device).index_add_(0, dt, k3 * pim),
            }
        )
    return LossOut(loss, {k: v.detach() for k, v in st.items()}, denom)


def stats_means(sums: Mapping[str, Any]) -> dict[str, Any]:
    """将跨 chunk、minibatch 和 rank 求和后的 `ppo_losses` 统计量转为均值。

    标量和分别除以其对应的行数（n_v、n_pi 或 n_ks）；按类型向量（``*_t``）
    除以 n_pi_t（其中 ``vloss_t`` 除以 n_v_t，``ks_kl_t`` 除以 n_ks_t），
    无样本的类型填 NaN。
    """

    def f(x: Any) -> np.ndarray:
        return np.asarray(x.detach().cpu() if torch.is_tensor(x) else x, np.float64)

    out: dict[str, Any] = {}
    n_v, n_pi = f(sums.get("n_v", 0.0)), f(sums.get("n_pi", 0.0))
    n_ks = f(sums.get("n_ks", 0.0))
    for k in ("vloss",):
        if k in sums:
            out[k] = float(f(sums[k]) / n_v) if n_v > 0 else math.nan
    for k in ("ploss", "ent", "ent_n", "ent_bonus", "kl", "clipfrac", "dualfrac", "isw"):
        if k in sums:
            out[k] = float(f(sums[k]) / n_pi) if n_pi > 0 else math.nan
    if "is_clamped" in sums:
        out["is_clamped"] = float(f(sums["is_clamped"]) / n_pi) if n_pi > 0 else math.nan
    for k in ("ks_kl", "ks_ce", "ks_loss"):
        if k in sums:
            out[k] = float(f(sums[k]) / n_ks) if n_ks > 0 else math.nan
    n_fl = f(sums.get("n_fl", 0.0))
    for k in ("fl_loss", "fl_below"):
        if k in sums:
            out[k] = float(f(sums[k]) / n_fl) if n_fl > 0 else math.nan
    for k in ("n_v", "n_pi", "n_ks", "n_ks_missing", "n_fl"):
        if k in sums:
            out[k] = int(f(sums[k]))
    if "n_pi_t" in sums:
        cnt = f(sums["n_pi_t"])
        with np.errstate(invalid="ignore", divide="ignore"):
            for k in ("ent_t", "kl_t"):
                if k in sums:
                    out[k] = np.where(cnt > 0, f(sums[k]) / cnt, np.nan)
        out["n_pi_t"] = cnt
    if "n_ks_t" in sums and "ks_kl_t" in sums:  # 按类型统计 teacher 项行的均值
        cnt = f(sums["n_ks_t"])
        with np.errstate(invalid="ignore", divide="ignore"):
            out["ks_kl_t"] = np.where(cnt > 0, f(sums["ks_kl_t"]) / cnt, np.nan)
        out["n_ks_t"] = cnt
    if "n_v_t" in sums and "vloss_t" in sums:  # 按类型统计价值行的均值（n_v_t）
        cnt = f(sums["n_v_t"])
        with np.errstate(invalid="ignore", divide="ignore"):
            out["vloss_t"] = np.where(cnt > 0, f(sums["vloss_t"]) / cnt, np.nan)
        out["n_v_t"] = cnt
    return out


def entropy_by_type(
    logits: torch.Tensor,
    n_classes: torch.Tensor,
    dtype: torch.Tensor,
    mask: torch.Tensor,
    n_types: int = N_TYPES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """按决策类型累加 ``mask`` 行的原始熵（单位：nat）及对应的行数。

    传入 student 执行的训练行的 pre-pass logits，并在各 rank 间对两者求和；
    其比值即为供 `EntropyCollapse.update` 使用的按类型平均熵。
    """
    m = mask.bool()
    nc = torch.where(m, n_classes.long(), torch.full_like(n_classes.long(), 2))
    lg = torch.where(m[:, None], logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    cm = class_mask(nc, logits.shape[-1])
    lp = torch.log_softmax(lg.masked_fill(~cm, NEG), dim=-1)
    h = -(torch.where(cm, lp.exp() * lp, torch.zeros_like(lp))).sum(-1)
    mf = m.float()
    dt = torch.where(m, dtype.long(), torch.zeros_like(dtype.long()))
    zs = torch.zeros(n_types, device=logits.device)
    return zs.index_add(0, dt, h * mf), zs.index_add(0, dt, mf)


def probe_kl(
    logits_new: torch.Tensor,
    logits_prox: torch.Tensor,
    n_classes: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在合并类别上计算 ``mask`` 行的精确 KL(π_prox ‖ π_θ) 之和及行数。

    ``mask`` 为 probe 中由 student 执行的行。跨所有 rank 汇总后的均值（总和 / 总行数）
    用于在每个 epoch 结束后调用 `KLControl.stop`，并在迭代末尾调用 `KLControl.update`。
    """
    m = mask.bool()
    nc = torch.where(m, n_classes.long(), torch.full_like(n_classes.long(), 2))
    cm = class_mask(nc, logits_new.shape[-1])

    def lsm(x: torch.Tensor) -> torch.Tensor:
        x = torch.where(m[:, None], x.float(), torch.zeros_like(x, dtype=torch.float32))
        return torch.log_softmax(x.masked_fill(~cm, NEG), dim=-1)

    lo, ln = lsm(logits_prox), lsm(logits_new)
    kl = torch.where(cm, lo.exp() * (lo - ln), torch.zeros_like(lo)).sum(-1)
    mf = m.float()
    return (kl * mf).sum(), mf.sum()


# ── Minibatch 分层（§6 Batches） ─────────────────────────────────────────


def length_strata(n_tok: np.ndarray, n_strata: int = 384) -> list[np.ndarray]:
    """按 Token 长度对行索引（指向 ``n_tok``）排序并切分为 ``n_strata`` 层（strata）。

    对于 131,072 行：切分为 384 个 strata，每层 341 或 342 行。仅在本轮迭代的
    训练行上构建。
    """
    order = np.argsort(np.asarray(n_tok), kind="stable")
    return list(np.array_split(order, n_strata))


def epoch_minibatches(
    strata: Sequence[np.ndarray],
    *,
    seed: int,
    it: int,
    epoch: int,
    per_mb: int = 24,
    world: int = 3,
) -> list[list[list[np.ndarray]]]:
    """生成单个 epoch 的 minibatch 划分：``mbs[i][rank]`` 是该 rank 负责的 strata 列表。

    每个 minibatch 由随机抽取的 ``per_mb`` 个 strata 组成（每个 rank 分得
    ``per_mb / world`` 个），每个 epoch 根据 (seed, it, epoch) 重新打乱，保证
    所有 rank 抽样结果完全一致。每行在每个 epoch 中恰好出现一次。每个 stratum
    单独 padding（作为一个 micro-chunk），此时 `padding_ratio` 即反映其 padding 开销。
    """
    if per_mb % world:
        raise ValueError(f"per_mb {per_mb} is not a multiple of world {world}")
    if len(strata) % per_mb:
        raise ValueError(f"{len(strata)} strata do not split into minibatches of {per_mb}")
    rng = np.random.default_rng([seed, it, 0, epoch])
    perm = rng.permutation(len(strata))
    k = per_mb // world
    return [
        [[strata[j] for j in perm[i + r * k : i + (r + 1) * k]] for r in range(world)]
        for i in range(0, len(perm), per_mb)
    ]


def probe_strata(n_strata: int, *, seed: int, it: int, k: int = 24) -> np.ndarray:
    """迭代 ``it`` 的 KL probe：抽取 ``k`` 个 strata（131,072 行时约 8,192 行），在该迭代的所有 epoch 中固定不变。"""
    rng = np.random.default_rng([seed, it, 1])
    return np.sort(rng.choice(n_strata, size=min(k, n_strata), replace=False))


def padding_ratio(n_tok: np.ndarray, groups: Iterable[np.ndarray]) -> float:
    """当每组各自 padding 至组内最长行时，计算填充后总 Token 数与真实 Token 数之比。"""
    nt = np.asarray(n_tok, np.int64)
    real = padded = 0
    for g in groups:
        if len(g):
            x = nt[g]
            real += int(x.sum())
            padded += int(x.max()) * len(g)
    return padded / real if real else 1.0


# ── 权重的 EMA ───────────────────────────────────────────────────────────


class Ema:
    """按不同衰减率维护 state dict 的影子副本，每次迭代更新一次（§6 EMA）。

    对浮点张量执行 ``shadow ← d · shadow + (1 - d) · weights``；其余张量（如计数器）
    以及 `copy` 指定的键直接拷贝——例如 E2ENet 中冻结的 `prior` buffer，若参与平均
    会向重启替换前的旧值衰减（review finding NT-2）。在每次迭代 131,072 条决策下，
    0.996 与 0.999 分别对应约 33M 与 131M 条决策的滑动平均。浮点张量的影子至少以
    fp32 精度保存，并驻留在首个 state dict 所在的设备上。随训练保存 `state_dict`。
    """

    def __init__(
        self,
        state: Mapping[str, torch.Tensor],
        decays: Sequence[float] = (0.996, 0.999),
        *,
        copy: Iterable[str] = (),
    ) -> None:
        self.decays = tuple(float(d) for d in decays)
        self.copy_keys = frozenset(copy)
        if unknown := sorted(self.copy_keys - set(state)):
            raise KeyError(f"copy keys {unknown} are not in the state dict")

        def clone(v: torch.Tensor) -> torch.Tensor:
            v = v.detach()
            if v.is_floating_point() and torch.finfo(v.dtype).bits < 32:
                return v.float()
            return v.clone()

        self.shadows: dict[str, dict[str, torch.Tensor]] = {
            self.key(d): {k: clone(v) for k, v in state.items()} for d in self.decays
        }

    @staticmethod
    def key(decay: float) -> str:
        return f"ema{decay:g}"

    @torch.no_grad()
    def update(self, state: Mapping[str, torch.Tensor]) -> None:
        for d in self.decays:
            sh = self.shadows[self.key(d)]
            if set(sh) != set(state):
                raise KeyError("the state dict's keys changed")
            for k, v in state.items():
                s = sh[k]
                x = v.detach().to(device=s.device, dtype=s.dtype)
                if s.is_floating_point() and k not in self.copy_keys:
                    s.lerp_(x, 1.0 - d)
                else:
                    s.copy_(x)

    @torch.no_grad()
    def copy_from(self, state: Mapping[str, torch.Tensor]) -> None:
        """将 `state` 中的 `copy` 键同步到每个影子副本（加载后调用：重启填充新 prior 后，
        不能在下次更新前导出旧 prior）。"""
        for sh in self.shadows.values():
            for k in self.copy_keys:
                sh[k].copy_(state[k].detach().to(device=sh[k].device, dtype=sh[k].dtype))

    def shadow(self, decay: float) -> dict[str, torch.Tensor]:
        return self.shadows[self.key(decay)]

    def state_dict(self) -> dict[str, Any]:
        return {"decays": list(self.decays), "shadows": self.shadows}

    def load_state_dict(self, d: Mapping[str, Any]) -> None:
        dev: torch.device | None = None
        for sh in self.shadows.values():
            for t in sh.values():
                dev = t.device
                break
            if dev is not None:
                break
        self.decays = tuple(float(x) for x in d["decays"])
        if dev is not None:
            self.shadows = {
                k: {pk: pv.detach().to(device=dev) for pk, pv in v.items()}
                for k, v in d["shadows"].items()
            }
        else:
            self.shadows = {k: dict(v) for k, v in d["shadows"].items()}


# ── 优化器（§6 Optimizer） ───────────────────────────────────────────────


def param_groups(
    model: torch.nn.Module,
    value_prefixes: Sequence[str] = ("value.",),
    *,
    lr_trunk: float = DEFAULT.lr_trunk,
    lr_value: float = DEFAULT.lr_value,
    lr_input: float | None = None,
    input_roots: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """按参数名划分 AdamW 参数组："trunk"（其余所有参数）和 "value"。

    trunk 侧包括 ID 表、stem、主干和策略头；价值模块参数指名称以 ``value_prefixes``
    中任意前缀开头的参数。当设置 ``lr_input`` 时，会在最前面拆分出第三个组 "input"：
    即顶层名称（首个 "." 之前的部分）位于 ``input_roots``（`ppo.e2e.net.INPUT_ROOTS`）
    中的原 trunk 侧参数。每个可训练参数恰好归入一个组（共享张量仅按首次出现的名称计入
    一次）。每个组都保留 ``base_lr`` 供 `set_lr` 使用。
    """
    pre = tuple(value_prefixes)
    roots = frozenset(input_roots) if lr_input is not None else frozenset()
    inp: list[torch.nn.Parameter] = []
    trunk: list[torch.nn.Parameter] = []
    value: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(pre):
            value.append(p)
        elif name.split(".", 1)[0] in roots:
            inp.append(p)
        else:
            trunk.append(p)
    if not value:
        raise ValueError(f"no parameter name starts with {pre}")
    if not trunk:
        raise ValueError("every parameter is in the value module")
    out = [
        {"params": trunk, "lr": lr_trunk, "base_lr": lr_trunk, "name": "trunk"},
        {"params": value, "lr": lr_value, "base_lr": lr_value, "name": "value"},
    ]
    if lr_input is None:
        return out
    if not inp:
        raise ValueError(f"lr_input is set but no parameter is under the input roots {roots}")
    return [{"params": inp, "lr": lr_input, "base_lr": lr_input, "name": "input"}, *out]


def make_optimizer(
    model: torch.nn.Module,
    value_prefixes: Sequence[str] = ("value.",),
    *,
    cfg: ScheduleCfg = DEFAULT,
    input_roots: Sequence[str] = (),
    weight_decay: float = 1e-4,
    **adamw: Any,
) -> torch.optim.AdamW:
    """在 `param_groups` 上以 cfg 的基础学习率创建一个 AdamW 优化器（默认 weight decay 1e-4）。

    lr 为 0 的参数组不会发生更新：AdamW 会用 lr 同时缩放步长与解耦权重衰减
    （`ScheduleCfg.lr_input` 的 adapt 阶段正是借此冻结 trunk）。
    """
    groups = param_groups(
        model,
        value_prefixes,
        lr_trunk=cfg.lr_trunk,
        lr_value=cfg.lr_value,
        lr_input=cfg.lr_input,
        input_roots=input_roots,
    )
    return torch.optim.AdamW(groups, lr=cfg.lr_trunk, weight_decay=weight_decay, **adamw)


def load_opt_state(
    opt: torch.optim.Optimizer,
    saved: Mapping[str, Any],
    model: torch.nn.Module,
    value_prefixes: Sequence[str] = ("value.",),
    *,
    input_roots: Sequence[str] = (),
) -> None:
    """执行 `opt.load_state_dict(saved)`，同时兼容 `param_groups` 布局的变化。

    优化器状态以展平、按组排序后的参数位置为键，因此用 2 组（"trunk"、"value"）
    保存的状态无法直接加载到 3 组（"input"、"trunk"、"value"）中，反之亦然。
    此时根据 ``model`` 与 ``input_roots`` 重建保存时的分组布局，将每个保存位置映射
    回对应参数对象，再把状态迁移到该参数在 ``opt`` 中的新位置；参数组保留 ``opt``
    当前的超参数配置。
    """
    have = [g.get("name") for g in opt.param_groups]
    was = [g.get("name") for g in saved["param_groups"]]
    if was == have:
        opt.load_state_dict(saved)  # type: ignore[arg-type]
        return
    layouts = {
        False: param_groups(model, value_prefixes, input_roots=input_roots),
        True: param_groups(model, value_prefixes, lr_input=0.0, input_roots=input_roots),
    }
    old = {g["name"]: g["params"] for g in layouts["input" in was]}
    if set(was) != set(old):
        raise ValueError(f"saved optimizer groups {was} are not a param_groups layout")
    old_flat: list[torch.nn.Parameter] = []
    for g in saved["param_groups"]:
        ps = old[g["name"]]
        if len(ps) != len(g["params"]):
            raise ValueError(
                f"saved group {g['name']!r} has {len(g['params'])} parameters, the model {len(ps)}"
            )
        old_flat.extend(ps)
    saved_idx = [i for g in saved["param_groups"] for i in g["params"]]
    by_param = {id(p): saved_idx[k] for k, p in enumerate(old_flat)}
    state: dict[int, Any] = {}
    groups: list[dict[str, Any]] = []
    i = 0
    for g in opt.param_groups:
        idx = []
        for p in g["params"]:
            j = by_param[id(p)]
            if j in saved["state"]:
                st = saved["state"][j]
                ea = st.get("exp_avg")
                if ea is not None and tuple(ea.shape) != tuple(p.shape):
                    raise ValueError(f"saved moments {tuple(ea.shape)} != {tuple(p.shape)}")
                state[i] = st
            idx.append(i)
            i += 1
        groups.append({k: v for k, v in g.items() if k != "params"} | {"params": idx})
    opt.load_state_dict({"state": state, "param_groups": groups})


def set_lr(opt: torch.optim.Optimizer, frac: float) -> dict[str, float]:
    """将每个参数组的 lr 设为 ``base_lr · frac``（``sched.lr_frac``），并回读返回。

    返回的值应记入日志（`IterSchedule.log_fields(applied=...)`）。
    """
    out: dict[str, float] = {}
    for i, g in enumerate(opt.param_groups):
        g["lr"] = float(g["base_lr"]) * float(frac)
        out[str(g.get("name", i))] = float(g["lr"])
    return out


def clip_and_step(opt: torch.optim.Optimizer, max_norm: float = 1.0) -> torch.Tensor:
    """对所有带有梯度的参数执行一次 clip_grad_norm，然后执行一步优化器更新。

    每个 minibatch 在所有 chunk 的梯度累积并完成 all-reduce 之后调用一次。
    返回裁剪前的梯度范数（张量形式，不触发同步）。
    """
    params = [p for g in opt.param_groups for p in g["params"] if p.grad is not None]
    gn = torch.nn.utils.clip_grad_norm_(params, max_norm)
    opt.step()
    return gn


# ── state.pt 持久化状态 ──────────────────────────────────────────────────


def _pack(a: np.ndarray) -> dict[str, Any]:
    """将 numpy 数组封装为 ``torch.load(weights_only=True)`` 可接受的类型。"""
    a = np.ascontiguousarray(a)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"cannot pack dtype {a.dtype}")
    safe = a.astype(np.int64) if a.dtype.kind == "u" and a.dtype.itemsize > 1 else a
    return {"dtype": a.dtype.str, "data": torch.from_numpy(safe.copy())}


def _unpack(d: Mapping[str, Any]) -> np.ndarray:
    return d["data"].numpy().astype(np.dtype(d["dtype"]), copy=True)


class AlgoState:
    """所有需要跨重启持久化的 learner 算法状态（``state.pt``）。

    保存时钟（迭代轮次、决策数、λ_KS 保持与通过状态）、KL 因子、熵坍塌计数器、
    按决策类型的 advantage 矩以及 hold-back 队列。`to_dict` 仅返回能被
    ``torch.load(weights_only=True)`` 读回的类型；应在两次迭代之间（`end` 之后）
    保存。EMA 影子、模型权重与优化器状态由 learner 另行保存（`Ema.state_dict`）。
    恢复会话需调用 ``hold.resume()``（见 `HoldBack`）。

    VERSION 2 新增了 advantage 矩的按类型行数计数、时钟的 ``ks_passed`` 以及
    暂存行的 ``waited``；拒绝加载 version 1 的状态。
    """

    VERSION = 2

    def __init__(
        self,
        cfg: ScheduleCfg | None = None,
        *,
        n_types: int = N_TYPES,
        teacher_types: np.ndarray | None = None,
        hold_iters: int = HOLD_ITERS,
        adv_decay: float = 5e-4,
        adv_min_rows: int = ADV_MIN_ROWS,
        lam_c: float = LAM_C,
        lam_r: float = LAM_R,
    ) -> None:
        self.cfg = cfg or ScheduleCfg()
        self.n_types = int(n_types)
        self.teacher_types = (
            np.ones(n_types, bool) if teacher_types is None else np.asarray(teacher_types, bool)
        )
        if self.teacher_types.shape != (n_types,):
            raise ValueError("teacher_types must have one entry per decision type")
        self.lam_c, self.lam_r = float(lam_c), float(lam_r)
        self.clocks = Clocks()
        self.kl = KLControl()
        self.collapse = EntropyCollapse(n_types)
        self.adv = AdvNorm(n_types, adv_decay, adv_min_rows)
        self.hold = HoldBack(hold_iters)
        self.sched: IterSchedule | None = None
        self._normalized = False
        # advantage 过滤器的滑动最大 |advantage|（`adv_filter_keep`）；在执行过
        # 过滤更新之前为 None，之后以 "adv_max" 键持久化。
        self.adv_max: float | None = None

    # 单次迭代协议（见模块文档字符串）。

    def begin(self, n_collected: int, t_wall: float) -> IterSchedule:
        """累计本批次存储的决策行数，并确定本次更新的 schedule。"""
        if self.sched is not None:
            raise RuntimeError("end() the previous iteration first")
        self.clocks.decisions += int(n_collected)
        self.sched = schedule_for(
            self.clocks, t_wall, self.kl.m, self.collapse, self.cfg, self.teacher_types
        )
        self._normalized = False
        return self.sched

    def join(self, fresh: Mapping[str, Any]) -> dict[str, np.ndarray]:
        return self.hold.join(fresh)

    def returns(
        self,
        table: Mapping[str, Any],
        values: np.ndarray,
        *,
        seed_group: int = 1,
        run_seeds: np.ndarray | None = None,
    ) -> Returns:
        return compute_returns(
            table,
            values,
            lam_c=self.lam_c,
            lam_r=self.lam_r,
            hold_iters=self.hold.hold_iters,
            seed_group=seed_group,
            run_seeds=run_seeds,
        )

    def normalize(
        self,
        table: Mapping[str, Any],
        ret: Returns,
        *,
        adv_override: np.ndarray | None = None,
        mask_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """计算 ``ret.pi``（或 ``mask_override``）行的归一化 advantage（其余为 NaN），并更新一次矩统计。

        使用行的 ``is_combat`` 为尚在预热期的决策类型选择对应大类池（见 `AdvNorm`）。
        若传入 ``adv_override``（例如同种子 RLOO 减方差后的策略 advantage），则以其
        替代 ``ret.adv`` 进行归一化，同时保持 ``ret.target`` 不变。
        """
        if self._normalized:
            raise RuntimeError("normalize() runs once per iteration")
        self._normalized = True
        adv_in = ret.adv if adv_override is None else adv_override
        mask_in = ret.pi if mask_override is None else np.asarray(mask_override, bool)
        return self.adv.update_normalize(
            adv_in, _col(table, "dtype", np.int64), mask_in, _col(table, "is_combat", bool)
        )

    def filter_rows(self, ret: Returns, frac: float) -> tuple[np.ndarray, float]:
        """返回 advantage 过滤器保留的训练行及阈值（`adv_filter_keep`），并推进滑动最大值。
        每次迭代应在 `normalize` 之后调用一次。"""
        keep, a_max, eta = adv_filter_keep(ret.adv, ret.trained, self.adv_max, frac=frac)
        if math.isfinite(a_max):
            self.adv_max = a_max
        return keep, eta

    def end(
        self,
        table: Mapping[str, Any],
        ret: Returns,
        *,
        probe_kl: float | None = None,
        entropy_per_type: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """结束本次迭代：暂存未释放行、自适应更新 m、统计熵坍塌并递增 ``it``。"""
        s = self.sched
        if s is None:
            raise RuntimeError("begin() first")
        self.hold.carry(table, ret)
        m0 = self.kl.m
        m1 = self.kl.update(probe_kl, s, self.cfg)
        fired = self.collapse.update(entropy_per_type, s, self.cfg)
        self.clocks.it += 1
        self.sched = None
        return {"kl_m_before": m0, "kl_m": m1, "collapsed_types": fired.tolist()}

    # 序列化。

    def to_dict(self) -> dict[str, Any]:
        if self.sched is not None:
            raise RuntimeError("save between iterations (after end())")
        d = {
            "version": self.VERSION,
            "cfg": self.cfg.to_dict(),
            "n_types": self.n_types,
            "teacher_types": self.teacher_types.tolist(),
            "lam_c": self.lam_c,
            "lam_r": self.lam_r,
            "clocks": self.clocks.to_dict(),
            "kl": self.kl.to_dict(),
            "collapse": self.collapse.to_dict(),
            "adv": self.adv.to_dict(),
            "hold": self.hold.to_dict(),
        }
        # 可选字段，保证未经任何过滤更新修改的状态与旧版格式完全一致。
        if self.adv_max is not None:
            d["adv_max"] = float(self.adv_max)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], cfg: ScheduleCfg | None = None) -> AlgoState:
        """恢复已保存的状态。传入 ``cfg`` 可覆盖已保存的 schedule 常量（用于有意调整配置）。"""
        if int(d["version"]) != cls.VERSION:
            raise ValueError(f"state version {d['version']}, this code reads {cls.VERSION}")
        s = cls(
            cfg or ScheduleCfg.from_dict(d["cfg"]),
            n_types=int(d["n_types"]),
            teacher_types=np.asarray(d["teacher_types"], bool),
            lam_c=float(d["lam_c"]),
            lam_r=float(d["lam_r"]),
        )
        s.clocks = Clocks.from_dict(d["clocks"])
        s.kl = KLControl.from_dict(d["kl"])
        # 当在更窄的 [kl_m_min, kl_m_max] 下恢复（有意调整学习率范围）时，将 m 钳位至
        # 区间内，否则闭式学习率校验会拒绝该行。
        s.kl.m = min(s.cfg.kl_m_max, max(s.cfg.kl_m_min, s.kl.m))
        s.collapse = EntropyCollapse.from_dict(d["collapse"])
        s.adv = AdvNorm.from_dict(d["adv"])
        s.hold = HoldBack.from_dict(d["hold"])
        if d.get("adv_max") is not None:
            s.adv_max = float(d["adv_max"])
        return s
