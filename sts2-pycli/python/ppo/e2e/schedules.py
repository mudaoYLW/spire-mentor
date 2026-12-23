"""e2e learner 的时钟与调度函数（plan §6 至 §8），全部实现为纯函数。

这里的每条调度曲线都是显式时钟的纯函数。因此，断点续训只需从 ``state.pt`` 恢复
这些时钟，就能精确复现每一条调度曲线。涉及的时钟包括：

- ``t_wall``：Unix 秒级墙上时间（wall time）。用于驱动学习率退火（anneal）以及
  KL 自适应因子的冻结（两者均始于 2026 年 11 月 8 日周日 06:00 CET）。每次迭代在
  更新开始时读取一次并写入日志。
- ``it``：自 T0 起已完成的更新次数。用于驱动 lr warmup 和仅训练价值网络的迭代
  （V-warm）。
- ``decisions``：自 T0 起收集的已存储策略行总数（不计入 bootstrap 副本）。用于驱动
  teacher 决策概率（β_act）以及 U0 阶段的结束。
- *KS 时钟*，即 ``decisions - ks_offset``：用于驱动 λ_KS 与熵系数（entropy）调度。
  偏移量 `ks_offset` 使学习检查（learning check）得以将 λ_KS 维持在 1（§7）。当
  ``ks_hold`` 置位时，λ_KS 恒为 1；检查通过时，`Clocks.pass_learning_check` 会设置
  偏移量，使 1 → 0 的线性下降从该决策计数处开始。学习检查会在 K2 及每次重启时重新运行。
  一旦通过过一次，后续复检失败将保持时钟与下降曲线不变：`Clocks.hold_ks` 返回 False，
  由 learner 将其转为 OPERATOR 级别告警。

阶段划分（§7）：V-warm（前 ``value_only_iters`` 次更新仅训练价值头）、U0
（decisions < 80M：teacher 以概率 β_act 执行动作）、U1（λ_KS > 0）和 U2（λ_KS = 0）。
KL 控制仅在 U1 与 U2 运行：包含 probe 硬停止以及学习率倍率因子 m。

每个参数组的学习率为 ``base · m · anneal(t_wall) · warmup(it)``。`check_lr_row`
会从日志中的统计行重新计算该值。当记录的 lr 偏离闭式解超过 1e-6 时，运维 watchdog
会触发告警（§8 Runbook）。

单次迭代协议（由 `ppo.e2e.algo.AlgoState` 封装）：

1. 在 ``clocks.decisions`` 计入新批次后，调用
   ``sched = schedule_for(clocks, t_wall, kl.m, collapse, cfg, teacher_types)``；
2. 更新过程使用 ``sched`` 提供的全部 lr、β 和 λ，并在每个 epoch 结束后调用
   ``kl.stop(probe_kl, sched, cfg)``；
3. 调用 ``kl.update(probe_kl, sched, cfg)``、``collapse.update(entropy, sched, cfg)``
   并令 ``clocks.it += 1``。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np

__all__ = [
    "ANNEAL_START",
    "CET",
    "FLOOR_SHARE",
    "LR_LOG_KEYS",
    "Clocks",
    "EntropyCollapse",
    "IterSchedule",
    "KLControl",
    "LrWatch",
    "ScheduleCfg",
    "anneal",
    "beta_act",
    "check_lr_row",
    "ent_gate_decisions",
    "entropy_beta",
    "floor_coef_at",
    "floor_mask",
    "kl_control_on",
    "lam_ks",
    "lr",
    "lr_frac",
    "lr_hold",
    "phase",
    "policy_on",
    "schedule_for",
    "warmup",
]

#: 11 月的中欧时间（UTC+1；夏令时已于 10 月 25 日结束）。
#: 使用固定偏移而非 zoneinfo 时区：Windows 可能缺少 tz 数据库。
CET = timezone(timedelta(hours=1), "CET")
#: 2026 年 11 月 8 日周日 06:00 CET：开始 lr 退火并冻结 KL 因子。
ANNEAL_START = datetime(2026, 11, 8, 6, 0, tzinfo=CET).timestamp()
#: `ScheduleCfg.distill_source` 的可选取值。
DISTILL_SOURCES = ("update", "acting")


@dataclass(frozen=True)
class ScheduleCfg:
    """plan §6 至 §8 的全部调度常量，默认值为计划书设定。"""

    # 墙上时间退火：anneal(t) = 1 - anneal_drop * clamp((t - anneal_start) / anneal_hours)。
    anneal_start: float = ANNEAL_START
    anneal_hours: float = 24.0
    anneal_drop: float = 0.7
    # KL 自适应因子 m 从该墙上时间起停止变化。
    kl_freeze_at: float = ANNEAL_START
    # 两个 AdamW 参数组的基础学习率（§6 Optimizer）。
    lr_trunk: float = 1e-4
    lr_value: float = 3e-4
    # 第三个参数组 "input"（`net.INPUT_ROOTS`：ID 表及其增益、小列表与区块表、数值 stem）
    # 的基础学习率，从 trunk 侧拆分出来。为 None 时不拆该组，输入层照旧留在 "trunk" 中使用
    # lr_trunk。GH #1197 的 adapt 阶段将 lr_trunk 设为 0、lr_input > 0：仅训练输入层与
    # value 模块（LP-FT 风格）。m、anneal、warmup 与 hold 同样作用于该组。
    lr_input: float | None = None
    # 当 decisions < lr_hold_decisions 时 lr 为 0（用于手术式重启：让 Adam 的一二阶矩 m/v
    # 在权重移动前先适应新数据；优化器仍照常 step）。0 表示关闭。全角色重启的 lane 调度参考
    # （仅作文档记录，非默认值）：{"lr_trunk": 5e-5, "lr_value": 1.5e-4,
    # "lr_hold_decisions": 5000000, "u0_end": 1, "ks_end": 2, "ent_combat": [0.002, 0.002],
    # "ent_ooc": [0.006, 0.006], "anneal_start": 1798779600, "kl_freeze_at": 1798779600,
    # "budget_decisions": 1500000000}。
    lr_hold_decisions: int = 0
    # 前若干次迭代的线性 lr warmup：warmup(it) = min(1, (it + 1) / n)。
    lr_warmup_iters: int = 10
    # 前若干次迭代仅训练价值网络（V-warm，§7）。
    value_only_iters: int = 3
    # 自 T0 起的决策数：在此处 U0 结束且 β_act 降至 0；λ_KS 开始线性下降。
    u0_end: int = 80_000_000
    # λ_KS 在此决策数处（按 KS 时钟计）降至 0。
    ks_end: int = 500_000_000
    # 当某决策类型的 λ_KS > ent_gate（按 KS 时钟计为 374M）时，其熵系数 β 为 0。
    ent_gate: float = 0.3
    # β 按类别族从门控点（374M）至 ent_end（KS 时钟）呈几何衰减。
    ent_end: int = 4_000_000_000
    ent_combat: tuple[float, float] = (0.01, 0.002)
    ent_ooc: tuple[float, float] = (0.0125, 0.006)
    # KL 控制（U1、U2）：单个 epoch 后若超过 kl_stop 则硬停止；每次迭代结束后，低于 kl_low
    # 时 m *= kl_mult，高于 kl_high 时 m /= kl_mult，并裁剪至 [m_min, m_max]。
    kl_low: float = 0.005
    kl_high: float = 0.02
    kl_stop: float = 0.06
    kl_mult: float = 1.5
    kl_m_min: float = 0.3
    kl_m_max: float = 2.0
    # 熵坍缩（Entropy collapse）：若原始熵连续 collapse_iters 次迭代低于 collapse_nats，
    # 则打开该类型的门控并将其 β 乘以 collapse_boost，最多触发 collapse_max 次。
    # 若设置 collapse_decay_nats > 0，则当原始熵连续 collapse_decay_iters 次迭代不低于该
    # 恢复阈值时，逐级回落 boosts（滞回衰减），防止历史瞬态误触成为终身惩罚。
    collapse_nats: float = 0.1
    collapse_iters: int = 20
    collapse_boost: float = 1.5
    collapse_max: int = 2
    collapse_decay_nats: float = 0.0
    collapse_decay_iters: int = 20
    # GH #1541：对全局 β 容易放任坍缩的局外选择，为每个合法选项施加概率下界（例如某张牌
    # 被提供 1,700 次却从未拿过，导致完全没有梯度）。对于 `floor_types` 类型的策略行，每个
    # 概率 π 低于 p = min(floor_p, floor_share / n_classes) 的类别都会在损失中加上
    # floor_coef · ramp · (log p − log π)。floor_coef 为 0（默认）表示关闭。
    #
    # 若直接全强度开启，该下界会在 3 次迭代内把 allchar lane 上的所有 OOC 类型拉平，连
    # 未施加下界的类型也不例外：抬高极小 π 最廉价的方式是缩小共享 OOC logits（等价于升温），
    # 而 50% 的 share 会让 SHOP 趋近均匀分布（训练胜率从 0.42 跌至 0.05）。因此采用较小的
    # share、默认不含 SHOP 并加入斜坡预热：系数在 learner 决策时钟的 `floor_start` 到
    # floor_start + floor_ramp 之间从 0 线性升至 floor_coef（floor_ramp 为 0 表示在
    # floor_start 阶跃生效）。
    floor_p: float = 0.02
    floor_coef: float = 0.0
    floor_types: tuple[str, ...] = ("CARD_REWARD", "CARD_BUNDLE")
    floor_share: float = 0.1
    floor_start: int = 0
    floor_ramp: int = 20_000_000
    # 训练到达此处决策预算即停止。#1081 的 1e9 配置将 lr 退火至 0 并在 1B 处停止。
    budget_decisions: int = 10_000_000_000
    # learner 侧蒸馏（GH #1197：防止全角色 lane 遗忘 Ironclad）。
    # 冻结的 teacher 网络（`distill_ckpt`，`--init` 可加载的 student 导出权重，其文件 sha256
    # 为 `distill_sha256`）在更新自身的 minibatch 输入上运行；对于 `distill_chars` 中的训练
    # 行，通过 kickstarting 项（`algo.ppo_losses`）向损失加入 distill_lambda * KL(pi_T || pi_S)。
    # 当 distill_ckpt 为 None 或 lambda 为 0 时关闭。该机制不干扰 lam_ks、熵门控与 KL 控制，
    # 且更新过程会拒绝在存储行 KS teacher 开启的同时启用它。checkpoint 仅保存路径与 sha
    # （位于 state.pt 的 algo.cfg 中），绝不保存 teacher 权重。早于这些字段的旧 state 加载时
    # 自动使用默认值（关闭）。
    distill_ckpt: str | None = None
    distill_sha256: str | None = None
    distill_lambda: float = 0.0
    distill_chars: tuple[str, ...] = ("Ironclad",)
    # teacher 概率的来源。"update"：更新 rank 直接在存储行（student 读取的行）上运行 teacher。
    # "acting"：worker 在每个蒸馏角色 segment 旁同步运行一个关闭 chars 的 shadow env，learner
    # 在推理服务时用 teacher 对 shadow 行打分并将概率存入行的 `tprob`；更新阶段直接读取 `tprob`
    # 而不再运行 teacher。"acting" 模式用于让未启用 "chars" fill event 训练出的 teacher，在携带
    # 该事件的 lane 上仍能看到自己原本格式的输入（`update.check_distill_teacher_inputs`）。
    distill_source: str = "update"
    # "acting" 模式下：缓冲的 shadow 行累积到该数量时由 learner 批量打分（且在每次收集结束前
    # 必定 flush）。
    distill_flush_rows: int = 2048
    # "acting" 模式下：teacher 自身训练行在其战斗 S_ctx 内容槽位上使用的 RareMap（带 #1081
    # combat teacher 的 lane，即 `--teacher-pair R3`，会通过该 teacher 的 map 存储行）：指向
    # 含该 map（`ck["rare"]`）的 #1081 战斗 checkpoint 及其 `teachers.rare_sha256`。shadow
    # env 通过它进行 tokenization，从而让 teacher 读到与其训练时完全一致的行。None 表示使用
    # 全量词表（universe rows）。
    distill_rare: str | None = None
    distill_rare_sha256: str | None = None

    def __post_init__(self) -> None:
        if self.distill_source not in DISTILL_SOURCES:
            raise ValueError(
                f"distill_source {self.distill_source!r}: one of {list(DISTILL_SOURCES)}"
            )
        if int(self.distill_flush_rows) < 1:
            raise ValueError(f"distill_flush_rows {self.distill_flush_rows!r} must be >= 1")
        if self.distill_ckpt is not None:
            if not self.distill_sha256:
                raise ValueError("distill_ckpt needs distill_sha256 (the file's sha256)")
            if not self.distill_chars:
                raise ValueError("distill_ckpt needs at least one of distill_chars")
        if (self.distill_rare is None) != (self.distill_rare_sha256 is None):
            raise ValueError("distill_rare and distill_rare_sha256 go together")
        if self.distill_rare is not None and self.distill_source != "acting":
            raise ValueError(
                'distill_rare needs distill_source "acting" (only the shadow rows take it)'
            )
        lam = float(self.distill_lambda)
        if not (math.isfinite(lam) and lam >= 0.0):
            raise ValueError(f"distill_lambda {self.distill_lambda!r} must be finite and >= 0")

    @property
    def distill_on(self) -> bool:
        """更新阶段是否启用了蒸馏 teacher（已指定 checkpoint 且 lambda > 0）。"""
        return self.distill_ckpt is not None and float(self.distill_lambda) > 0.0

    @property
    def distill_acting(self) -> bool:
        """teacher 是否在推理服务阶段对 worker 的 chars-off shadow 行打分。"""
        return self.distill_on and self.distill_source == "acting"

    def to_dict(self) -> dict[str, Any]:
        return {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(self).items()}

    def base_lrs(self) -> dict[str, float]:
        """按优化器参数组顺序返回各组基础 lr："input"（仅在设置 lr_input 时存在）、"trunk"、
        "value"。所有感知参数组的代码均遍历此字典。"""
        out = {} if self.lr_input is None else {"input": float(self.lr_input)}
        return out | {"trunk": float(self.lr_trunk), "value": float(self.lr_value)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ScheduleCfg:
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


DEFAULT = ScheduleCfg()

#: `ScheduleCfg.floor_share` 的默认值：一行中 n 个类别的概率下界总和最多占此比例
#: （每个类别的下界上限为 floor_share / n）。
FLOOR_SHARE = 0.1


def _clamp01(x: float) -> float:
    return min(1.0, max(0.0, x))


# ── 纯调度函数 ───────────────────────────────────────────────────────────


def anneal(t_wall: float, cfg: ScheduleCfg = DEFAULT) -> float:
    """lr 退火因子：开始前恒为 1，之后在 anneal_hours 内线性降至 1 - anneal_drop。"""
    span = cfg.anneal_hours * 3600.0
    return 1.0 - cfg.anneal_drop * _clamp01((t_wall - cfg.anneal_start) / span)


def warmup(it: int, cfg: ScheduleCfg = DEFAULT) -> float:
    """索引为 ``it``（从 0 开始）的更新对应的线性 lr warmup：1/n, 2/n, ..., 1。"""
    if cfg.lr_warmup_iters <= 0:
        return 1.0
    return min(1.0, (it + 1) / cfg.lr_warmup_iters)


def lr_hold(decisions: int, cfg: ScheduleCfg = DEFAULT) -> bool:
    """处于 lr hold 阶段（decisions < lr_hold_decisions）时返回 True。"""
    return int(decisions) < cfg.lr_hold_decisions


def lr_frac(
    t_wall: float, it: int, m: float, cfg: ScheduleCfg = DEFAULT, decisions: int = 0
) -> float:
    """所有基础学习率共同乘上的系数：m · anneal(t_wall) · warmup(it)。

    当 ``decisions``（learner 的全局决策时钟）小于 ``cfg.lr_hold_decisions`` 时为 0.0。
    """
    if lr_hold(decisions, cfg):
        return 0.0
    return m * anneal(t_wall, cfg) * warmup(it, cfg)


def lr(
    base: float, t_wall: float, it: int, m: float, cfg: ScheduleCfg = DEFAULT, decisions: int = 0
) -> float:
    """基础学习率为 ``base`` 的参数组对应的闭式学习率。"""
    return base * lr_frac(t_wall, it, m, cfg, decisions)


def policy_on(it: int, cfg: ScheduleCfg = DEFAULT) -> bool:
    """在 V-warm 期间返回 False：索引为 ``it`` 的更新仅训练价值网络。"""
    return it >= cfg.value_only_iters


def beta_act(decisions: int, cfg: ScheduleCfg = DEFAULT) -> float:
    """teacher 决策概率：在 decisions [0, u0_end] 上从 1 线性降至 0。"""
    return 1.0 - _clamp01(decisions / cfg.u0_end)


def lam_ks(
    decisions: int, cfg: ScheduleCfg = DEFAULT, *, hold: bool = False, offset: int = 0
) -> float:
    """Kickstarting 权重：在 KS 时钟下，u0_end 前恒为 1，之后线性降至 ks_end 处的 0。

    ``hold`` 将其维持在 1（学习检查未通过时）。``offset`` 使下降斜坡延后启动
    （由 `Clocks.pass_learning_check` 设置）。
    """
    if hold:
        return 1.0
    d = decisions - offset
    return 1.0 - _clamp01((d - cfg.u0_end) / (cfg.ks_end - cfg.u0_end))


def ent_gate_decisions(cfg: ScheduleCfg = DEFAULT) -> float:
    """λ_KS 降至 ent_gate（374M）对应的 KS 时钟决策数：即熵门控开启点。"""
    return cfg.u0_end + (1.0 - cfg.ent_gate) * (cfg.ks_end - cfg.u0_end)


def entropy_beta(
    decisions: int, combat: bool, cfg: ScheduleCfg = DEFAULT, *, offset: int = 0
) -> float:
    """施加门控与坍缩增益之前的各族熵系数。

    在 KS 时钟下，从门控点（374M）的起始值几何衰减至 ent_end（4B）的终值；区间外保持恒定。
    """
    b0, b1 = cfg.ent_combat if combat else cfg.ent_ooc
    g = ent_gate_decisions(cfg)
    f = _clamp01((decisions - offset - g) / (cfg.ent_end - g))
    return b0 * (b1 / b0) ** f


def phase(
    it: int, decisions: int, cfg: ScheduleCfg = DEFAULT, *, hold: bool = False, offset: int = 0
) -> str:
    """索引为 ``it`` 的更新所处的冷启动阶段（§7）。"""
    if not policy_on(it, cfg):
        return "V-warm"
    if decisions < cfg.u0_end:
        return "U0"
    if lam_ks(decisions, cfg, hold=hold, offset=offset) > 0.0:
        return "U1"
    return "U2"


def kl_control_on(ph: str) -> bool:
    """KL 控制（probe 硬停止、倍率因子 m）仅在 U1 与 U2 运行（§6）。"""
    return ph in ("U1", "U2")


# ── 状态 ─────────────────────────────────────────────────────────────────


@dataclass
class Clocks:
    """迭代与决策计数器，以及 λ_KS 的 hold/pass 状态（均保存在 ``state.pt`` 中）。"""

    it: int = 0
    decisions: int = 0
    ks_hold: bool = False
    ks_offset: int = 0
    ks_passed: bool = False  # 一旦通过过学习检查，λ_KS 下降曲线便不再重新被 hold

    def hold_ks(self) -> bool:
        """学习检查未通过（§7）。当且仅当 λ_KS 现已被维持在 1 时返回 True。

        在尚未通过任何检查前，将 λ_KS 维持在 1 并返回 True。一旦通过过一次，已启动的
        下降曲线保持不动：后续复检失败（K2 或重启时）不改动时钟并返回 False，由调用方
        触发 OPERATOR 告警，而不是把 λ_KS 重置为 1 并平移曲线。
        """
        if self.ks_passed:
            return False
        self.ks_hold = True
        return True

    def pass_learning_check(self, cfg: ScheduleCfg = DEFAULT) -> None:
        """学习检查通过：若此前 λ_KS 被 hold，则从此刻启动其下降斜坡。

        通过设置 offset 保持 λ_KS 连续（在当前决策数处仍为 1）。若在 u0_end 之前通过
        检查，则斜坡仍按计划位置开始。无论哪种情况，``ks_passed`` 都会永久置位，此后
        `hold_ks` 不会再重新 hold λ_KS。
        """
        if self.ks_hold:
            self.ks_offset = max(0, self.decisions - cfg.u0_end)
            self.ks_hold = False
        self.ks_passed = True

    def ks_decisions(self) -> int:
        return self.decisions - self.ks_offset

    def more(self, cfg: ScheduleCfg = DEFAULT) -> bool:
        return self.decisions < cfg.budget_decisions

    def to_dict(self) -> dict[str, Any]:
        return {
            "it": int(self.it),
            "decisions": int(self.decisions),
            "ks_hold": bool(self.ks_hold),
            "ks_offset": int(self.ks_offset),
            "ks_passed": bool(self.ks_passed),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Clocks:
        return cls(
            int(d["it"]),
            int(d["decisions"]),
            bool(d["ks_hold"]),
            int(d["ks_offset"]),
            bool(d["ks_passed"]),
        )


@dataclass(eq=False)
class IterSchedule:
    """单次更新的全部调度数值，在更新开始时固定（由 `schedule_for` 生成）。"""

    it: int
    decisions: int
    ks_decisions: int
    t_wall: float
    phase: str
    policy_on: bool
    kl_control: bool
    kl_m: float
    anneal: float
    warmup: float
    lr_frac: float
    lr_base_trunk: float
    lr_base_value: float
    lam_ks: float
    ks_hold: bool
    ks_offset: int
    ks_passed: bool
    beta_act: float
    beta_combat: float
    beta_ooc: float
    #: 按决策类型的 λ_KS：有 teacher 的类型为 lam_ks，无 teacher 的类型为 0。
    ks_types: np.ndarray = field(repr=False)
    #: 按决策类型的熵增益：熵门控关闭时为 0，否则为坍缩提升倍率。
    ent_gain: np.ndarray = field(repr=False)
    #: 处于 lr hold 阶段：lr_frac 为 0 且 KL 因子 m 不自适应更新。
    lr_hold: bool = False
    #: "input" 参数组的基础 lr（`ScheduleCfg.lr_input`）；None 表示跟随 trunk。
    lr_base_input: float | None = None
    #: GH #1541 概率下界：系数（0 表示关闭）、名义下界以及生效的决策类型
    #: （按类型的布尔数组；None 表示全部关闭）。
    floor_coef: float = 0.0
    floor_p: float = 0.0
    floor_on: np.ndarray | None = field(default=None, repr=False)
    floor_share: float = FLOOR_SHARE
    #: 该系数所处的斜坡参数（`floor_coef_at`），写入日志便于追溯。
    floor_start: int = 0
    floor_ramp: int = 0

    @property
    def lr_trunk(self) -> float:
        return self.lr_base_trunk * self.lr_frac

    @property
    def lr_value(self) -> float:
        return self.lr_base_value * self.lr_frac

    @property
    def lr_input(self) -> float:
        """输入层的 lr（未拆分 "input" 组时与 trunk 相同）。"""
        base = self.lr_base_trunk if self.lr_base_input is None else self.lr_base_input
        return base * self.lr_frac

    def beta_rows(self, dtype: np.ndarray, is_combat: np.ndarray) -> np.ndarray:
        """按行计算熵系数：gain[dtype] × 该行所属类别族的 β。"""
        fam = np.where(np.asarray(is_combat, bool), self.beta_combat, self.beta_ooc)
        return self.ent_gain[np.asarray(dtype, np.int64)] * fam

    def floor_rows(self, dtype: np.ndarray, n_classes: np.ndarray) -> np.ndarray:
        """按行计算概率下界（GH #1541）：对开启下界的类型取 min(floor_p, floor_share / n_classes)，
        其余行或关闭时为 0。`floor_coef` 已包含斜坡系数（`floor_coef_at`）。"""
        dt = np.asarray(dtype, np.int64)
        if self.floor_coef <= 0.0 or self.floor_p <= 0.0 or self.floor_on is None:
            return np.zeros(dt.shape, np.float32)
        nc = np.maximum(np.asarray(n_classes, np.float64), 1.0)
        p = np.minimum(self.floor_p, self.floor_share / nc)
        return np.where(self.floor_on[dt], p, 0.0).astype(np.float32)

    def ks_rows(self, dtype: np.ndarray, has_teacher: np.ndarray) -> np.ndarray:
        """按行计算 kickstarting 权重：取对应决策类型的 λ_KS，无 teacher 输出的行取 0。"""
        lam = self.ks_types[np.asarray(dtype, np.int64)]
        return np.where(np.asarray(has_teacher, bool), lam, 0.0)

    def log_fields(self, applied: Mapping[str, float] | None = None) -> dict[str, Any]:
        """构造统计行字段，包含 `check_lr_row` 所需的全部输入。

        传入 ``applied`` = `ppo.e2e.algo.set_lr` 的返回值（即从优化器读回的实际 lr），
        以便 watchdog 校核优化器真正使用的学习率，而非重新算出来的值。
        """
        lr_t = self.lr_trunk if applied is None else float(applied["trunk"])
        lr_v = self.lr_value if applied is None else float(applied["value"])
        # 未拆分 "input" 组时，输入层位于 "trunk" 中并使用其学习率。
        lr_i = self.lr_input if applied is None else float(applied.get("input", lr_t))
        base_i = self.lr_base_trunk if self.lr_base_input is None else self.lr_base_input
        return {
            "it": self.it,
            "decisions": self.decisions,
            "ks_decisions": self.ks_decisions,
            "t_wall": self.t_wall,
            "phase": self.phase,
            "policy_on": self.policy_on,
            "kl_control": self.kl_control,
            "kl_m": self.kl_m,
            "anneal": self.anneal,
            "warmup": self.warmup,
            "lr_frac": self.lr_frac,
            "lr_hold": self.lr_hold,
            "lr_base_trunk": self.lr_base_trunk,
            "lr_base_value": self.lr_base_value,
            "lr_trunk": lr_t,
            "lr_value": lr_v,
            "lr_base_input": base_i,
            "lr_input": lr_i,
            "lam_ks": self.lam_ks,
            "ks_hold": self.ks_hold,
            "ks_offset": self.ks_offset,
            "ks_passed": self.ks_passed,
            "beta_act": self.beta_act,
            "beta_combat": self.beta_combat,
            "beta_ooc": self.beta_ooc,
            "ent_gated_types": int(np.sum(self.ent_gain <= 0.0)),
            "floor_coef": self.floor_coef,
            "floor_p": self.floor_p,
            "floor_share": self.floor_share,
            "floor_start": self.floor_start,
            "floor_ramp": self.floor_ramp,
        }


@dataclass
class KLControl:
    """KL 自适应学习率因子 m（§6 KL control），保存在 ``state.pt`` 中。"""

    m: float = 1.0

    def stop(self, probe_kl: float, sched: IterSchedule, cfg: ScheduleCfg = DEFAULT) -> bool:
        """单个 epoch 结束后：当且仅当必须跳过剩余 epoch 时返回 True（U1/U2 且 KL > kl_stop）。"""
        return bool(sched.kl_control and probe_kl > cfg.kl_stop)

    def update(
        self, probe_kl: float | None, sched: IterSchedule, cfg: ScheduleCfg = DEFAULT
    ) -> float:
        """更新结束后：根据最后一次 probe KL 调整 m，并返回新的 m。

        在 V-warm 与 U0 期间、lr hold 期间（lr 为 0 会导致 KL 必然极低）、达到
        kl_freeze_at 之后，或 KL 缺失/非有限值时保持不变。
        """
        if (
            not sched.kl_control
            or sched.lr_hold
            or probe_kl is None
            or not math.isfinite(probe_kl)
            or sched.t_wall >= cfg.kl_freeze_at
        ):
            return self.m
        m = self.m
        if probe_kl < cfg.kl_low:
            m *= cfg.kl_mult
        elif probe_kl > cfg.kl_high:
            m /= cfg.kl_mult
        self.m = min(cfg.kl_m_max, max(cfg.kl_m_min, m))
        return self.m

    def to_dict(self) -> dict[str, Any]:
        return {"m": float(self.m)}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> KLControl:
        return cls(float(d["m"]))


class EntropyCollapse:
    """按决策类型维护熵坍缩计数器与增益次数（§6 Entropy）。

    若某决策类型的平均原始熵（单位 nats，仅统计 student 决策行）在连续
    ``collapse_iters`` 次*有数据*的迭代中均低于 ``collapse_nats``，则判定发生坍缩：
    打开其熵门控，并将其 β 增益乘以 ``collapse_boost``，最多触发 ``collapse_max`` 次。
    若设置 ``collapse_decay_nats > 0`` 且当前 ``boosts > 0``，当平均原始熵连续
    ``collapse_decay_iters`` 次有数据的迭代不低于 ``collapse_decay_nats`` 时，
    ``boosts`` 逐级回落 1（滞回衰减）。
    若某次迭代不含该类型的行，则计数器保持不变。
    """

    def __init__(self, n_types: int = 256) -> None:
        self.low = np.zeros(n_types, np.int64)
        self.high = np.zeros(n_types, np.int64)
        self.boosts = np.zeros(n_types, np.int64)
        self.lifted = np.zeros(n_types, bool)

    def gain(self, cfg: ScheduleCfg = DEFAULT) -> np.ndarray:
        eff = np.minimum(self.boosts, int(cfg.collapse_max))
        return cfg.collapse_boost ** eff.astype(np.float64)

    def update(
        self, ent_mean: np.ndarray | None, sched: IterSchedule, cfg: ScheduleCfg = DEFAULT
    ) -> np.ndarray:
        """统计一次迭代中按类型的平均原始熵（NaN 表示无数据）；返回本次触发坍缩的类型索引。

        仅在策略网络参与训练时运行（V-warm 期间不运行）。
        """
        if ent_mean is None or not sched.policy_on:
            return np.zeros(0, np.int64)
        e = np.asarray(ent_mean, np.float64)
        if e.shape != self.low.shape:
            raise ValueError(f"entropy per type has shape {e.shape}, want {self.low.shape}")
        # 若 resume 时下调了 collapse_max，立即钳制历史 boosts，避免后续需多次衰减才生效。
        np.minimum(self.boosts, int(cfg.collapse_max), out=self.boosts)
        seen = np.isfinite(e)
        low = seen & (e < cfg.collapse_nats)
        self.low[seen & ~low] = 0
        self.low[low] += 1
        fire = self.low >= cfg.collapse_iters
        self.low[fire] = 0
        self.boosts[fire & (self.boosts < cfg.collapse_max)] += 1
        self.lifted[fire] = True
        if cfg.collapse_decay_nats > 0.0 and cfg.collapse_decay_iters > 0:
            self.high[fire] = 0
            above = seen & ~fire & (self.boosts > 0) & (e >= cfg.collapse_decay_nats)
            self.high[(seen & ~above) | (self.boosts <= 0)] = 0
            self.high[above] += 1
            decay = self.high >= cfg.collapse_decay_iters
            if np.any(decay):
                self.high[decay] = 0
                self.boosts[decay] = np.maximum(self.boosts[decay] - 1, 0)
        return np.flatnonzero(fire)

    def to_dict(self) -> dict[str, Any]:
        return {
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "boosts": self.boosts.tolist(),
            "lifted": self.lifted.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> EntropyCollapse:
        c = cls(len(d["low"]))
        c.low[:] = d["low"]
        if "high" in d:
            c.high[:] = d["high"]
        c.boosts[:] = d["boosts"]
        c.lifted[:] = d["lifted"]
        return c


def schedule_for(
    clocks: Clocks,
    t_wall: float,
    m: float,
    collapse: EntropyCollapse,
    cfg: ScheduleCfg = DEFAULT,
    teacher_types: np.ndarray | None = None,
) -> IterSchedule:
    """计算在 ``clocks.decisions`` 时，索引为 ``clocks.it`` 的更新所对应的调度对象。

    ``teacher_types[d]`` 指示决策类型 d 是否存在 teacher；无 teacher 的类型其 λ_KS 为 0，
    因此其熵门控自始即打开。默认所有类型均存在 teacher。
    """
    n_types = len(collapse.low)
    has_t = np.ones(n_types, bool) if teacher_types is None else np.asarray(teacher_types, bool)
    if has_t.shape != (n_types,):
        raise ValueError(f"teacher_types has shape {has_t.shape}, want ({n_types},)")
    d, it = int(clocks.decisions), int(clocks.it)
    hold, off = bool(clocks.ks_hold), int(clocks.ks_offset)
    ph = phase(it, d, cfg, hold=hold, offset=off)
    lam = lam_ks(d, cfg, hold=hold, offset=off)
    ks_types = np.where(has_t, lam, 0.0)
    # 某类型的 λ_KS 降至不超过 ent_gate 时打开其熵门控。1e-9 容差（约 0.4 次决策）
    # 用于吸收恰好落在 374M 处的浮点舍入误差。
    gate_open = (ks_types <= cfg.ent_gate + 1e-9) | collapse.lifted
    ent_gain = np.where(gate_open, collapse.gain(cfg), 0.0)
    a, w = anneal(t_wall, cfg), warmup(it, cfg)
    held = lr_hold(d, cfg)
    return IterSchedule(
        it=it,
        decisions=d,
        ks_decisions=d - off,
        t_wall=float(t_wall),
        phase=ph,
        policy_on=policy_on(it, cfg),
        kl_control=kl_control_on(ph),
        kl_m=float(m),
        anneal=a,
        warmup=w,
        lr_frac=0.0 if held else float(m) * a * w,
        lr_hold=held,
        lr_base_trunk=cfg.lr_trunk,
        lr_base_value=cfg.lr_value,
        lr_base_input=cfg.lr_input,
        lam_ks=lam,
        ks_hold=hold,
        ks_offset=off,
        ks_passed=bool(clocks.ks_passed),
        beta_act=beta_act(d, cfg),
        beta_combat=entropy_beta(d, True, cfg, offset=off),
        beta_ooc=entropy_beta(d, False, cfg, offset=off),
        ks_types=ks_types,
        ent_gain=ent_gain,
        floor_coef=floor_coef_at(d, cfg),
        floor_p=float(cfg.floor_p),
        floor_on=floor_mask(cfg.floor_types, n_types),
        floor_share=float(cfg.floor_share),
        floor_start=int(cfg.floor_start),
        floor_ramp=int(cfg.floor_ramp),
    )


def floor_coef_at(decisions: int, cfg: ScheduleCfg = DEFAULT) -> float:
    """计算 `decisions` 处的概率下界系数：floor_start 之前为 0，随后在 floor_ramp 次
    决策内线性升至 floor_coef（floor_ramp 为 0 时阶跃生效）。"""
    if cfg.floor_coef <= 0.0:
        return 0.0
    if cfg.floor_ramp > 0 and cfg.floor_start <= 0:
        # 断点续训的 lane 早已远超决策 0：若从 0 开始斜坡，将退化为阶跃。
        raise ValueError(
            "floor_coef > 0 with a floor_ramp needs floor_start: the decision count the "
            "ramp starts at (the lane's current one; 1 for a fresh lane)"
        )
    if decisions < cfg.floor_start:
        return 0.0
    if cfg.floor_ramp <= 0:
        return float(cfg.floor_coef)
    return float(cfg.floor_coef) * _clamp01((decisions - cfg.floor_start) / cfg.floor_ramp)


def floor_mask(names: Iterable[str], n_types: int) -> np.ndarray:
    """按决策类型返回布尔掩码：判断是否在 `names`（`contracts.DT` 名称；遇到未知名称报错）中。"""
    from .contracts import DT

    out = np.zeros(n_types, bool)
    for name in names:
        if name not in DT:
            raise ValueError(f"floor_types: unknown decision type {name!r}")
        out[DT[name]] = True
    return out


# ── 运维 watchdog 的闭式学习率校验 ───────────────────────────────────────

#: `check_lr_row` 读取的统计行键名（由 `IterSchedule.log_fields` 写入）。
LR_LOG_KEYS = (
    "it",
    "t_wall",
    "kl_m",
    "anneal",
    "warmup",
    "lr_frac",
    "lr_base_trunk",
    "lr_base_value",
    "lr_trunk",
    "lr_value",
)


def check_lr_row(
    row: Mapping[str, Any], cfg: ScheduleCfg = DEFAULT, tol: float = 1e-6
) -> list[str]:
    """检查单条日志统计行的 lr 是否异常；返回空列表表示符合闭式公式。

    重新计算 anneal(t_wall)、warmup(it) 与 lr_frac = kl_m · anneal · warmup。各项系数
    误差须在 ``tol`` 以内；每个参数组的 lr 须在 ``tol · base`` 误差内等于
    ``base · lr_frac``，其中 base 取自 ``cfg``（`ScheduleCfg.base_lrs`：仅当设置了
    lr_input 时包含 "input" 组，此时统计行中必须包含对应键；base 为 0 时记录值必须严格
    为 0）。此外 m 须位于 [kl_m_min, kl_m_max] 区间内。
    """
    groups = cfg.base_lrs()
    need = LR_LOG_KEYS + (("lr_base_input", "lr_input") if "input" in groups else ())
    missing = [k for k in need if k not in row]
    if missing:
        return [f"missing keys {missing}"]
    errs: list[str] = []
    a = anneal(float(row["t_wall"]), cfg)
    w = warmup(int(row["it"]), cfg)
    m = float(row["kl_m"])
    held = lr_hold(int(row.get("decisions", cfg.lr_hold_decisions)), cfg)
    frac = 0.0 if held else m * a * w
    for key, want in (("anneal", a), ("warmup", w), ("lr_frac", frac)):
        got = float(row[key])
        if not abs(got - want) <= tol:
            errs.append(f"{key} {got!r} != closed form {want!r}")
    for g, base in groups.items():
        got_base = float(row[f"lr_base_{g}"])
        if not abs(got_base - base) <= tol * base:
            errs.append(f"lr_base_{g} {got_base!r} != cfg {base!r}")
        got = float(row[f"lr_{g}"])
        if not abs(got - base * frac) <= tol * base:
            errs.append(f"lr_{g} {got!r} != closed form {base * frac!r}")
    if not (cfg.kl_m_min - tol <= m <= cfg.kl_m_max + tol):
        errs.append(f"kl_m {m!r} outside [{cfg.kl_m_min}, {cfg.kl_m_max}]")
    return errs


class LrWatch:
    """在连续统计行上运行 `check_lr_row`，并额外校验 KL 因子的冻结约束。

    m 仅允许在 t_wall 早于 kl_freeze_at 的迭代结束后更新，因此紧跟在冻结时刻及之后
    统计行后面的行，其 kl_m 必须与前一行保持一致。
    """

    def __init__(self, cfg: ScheduleCfg = DEFAULT, tol: float = 1e-6) -> None:
        self.cfg, self.tol = cfg, tol
        self.prev: Mapping[str, Any] | None = None

    def check(self, row: Mapping[str, Any]) -> list[str]:
        errs = check_lr_row(row, self.cfg, self.tol)
        p = self.prev
        if (
            not errs
            and p is not None
            and int(row["it"]) == int(p["it"]) + 1
            and float(p["t_wall"]) >= self.cfg.kl_freeze_at
            and abs(float(row["kl_m"]) - float(p["kl_m"])) > self.tol
        ):
            errs.append(f"kl_m changed {p['kl_m']!r} -> {row['kl_m']!r} after the freeze")
        self.prev = row
        return errs

    def check_all(self, rows: Iterable[Mapping[str, Any]]) -> list[tuple[int, list[str]]]:
        """返回每条存在问题的统计行对应的 (行索引, 问题列表)。"""
        out = []
        for i, r in enumerate(rows):
            e = self.check(r)
            if e:
                out.append((i, e))
        return out
