"""基于 WP4a 算法核心的数据并行更新（plan §6，§8 L1）。

每个 rank 都持有完全一致的网络、AdamW 优化器以及 `ppo.e2e.algo.AlgoState`
副本（包含时钟、KL 因子、熵坍塌计数器、advantage 矩以及 hold-back 队列）。
一次更新遵循 `ppo.e2e.algo` 的协议：

1. ``algo.hold.drop(出错的 segments)``、``sched = algo.begin(n, t_wall)``、
   ``table = algo.join(fresh)``。learner 在其自身副本上执行相同的 join，
   并按该顺序将所有 table 行作为一个 `contracts` row batch 放入共享内存
   （`rowstore`）；rank 会校验顺序（通过 ``ref`` 列）。每次前向传播使用
   WP4b 的 `net.to_batch` 对行进行 padding。
2. 掩码（trained、student-acted、held、dormant）不依赖于价值，因此先用
   `length_strata` 对训练行切分 strata。随后 pre-pass 以无梯度模式对每个
   stratum（归属：stratum 索引 mod world）以及其余所有非休眠行执行一次
   前向传播：计算每行的 V、所选类别的 log π_prox、student 执行的训练行的
   按类型原始熵，以及 probe strata（`probe_strata`）的 π_prox logits。
   通过一次 all-reduce 汇总结果。
3. ``ret = algo.returns(table, values)``、``adv = algo.normalize(table, ret)``、
   ``set_lr(opt, sched.lr_frac)``。
4. 执行 E 个 epoch 的 `epoch_minibatches`（每个 minibatch 24 个 strata，每个
   rank 分得 `24 / world` 个，每个 epoch 重新抽取）。每个 stratum 作为一个
   micro-chunk 单独 padding：执行前向传播、以该 minibatch 的全局训练行数为
   分母计算 `ppo_losses`，然后反向传播。接着对展平后的梯度执行一次
   all-reduce 并调用一次 `clip_and_step`。每个 epoch 结束后计算精确的
   probe KL；``algo.kl.stop`` 会跳过剩余 epoch（仅 U1 和 U2）。
5. ``algo.end(table, ret, probe_kl, entropy_per_type)``，然后更新 EMA（rank 0）。
6. 对于 learner 的任务（``pack_held``），rank 0 将 hold-back 本轮保留的行
   从 row block 中复制到独立的共享内存块（`rowstore.take_to_shm`），并在
   结果中给出其标识（``held``：块名、布局及这些行在 table 中的位置）。
   learner 映射该块、移除其名称并将暂存行指向此处，这样就不会保活其他行，
   且 learner 的 serving 循环无需复制它们（避免 WP4c 的每次迭代 2-5 秒卡顿）。
   若更新出现非有限值（non-finite），则跳过此步：此时 learner 不会保存任何内容。

Rank 0 返回 ``("done", 0, result)``，附带新权重、AlgoState 和统计数据。
其余 rank 仅在出错时回复。遇到非有限梯度时会跳过该 step（所有 rank 行为一致：
梯度先经过 all-reduce）并在结果中记录（``nonfinite``）；随后 learner 不保存
任何状态并退出（ops contract 第 6 条）。Rank 0 收到 ``("save", job)`` 消息时
通过 `ppo.e2e.ckpt`（`save`）写出状态。`Rank` 也支持进程内运行（`world == 1`）。
"""

from __future__ import annotations

import dataclasses
import math
import os
import queue
import signal
import threading
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from . import algo as A
from . import ckpt, rowstore
from . import contracts as C
from . import ops_contract as OC
from . import schedules as S
from .net import (
    INPUT_ROOTS,
    E2ENet,
    NetConfig,
    check_prior,
    file_sha256,
    load_checkpoint,
    net_from_state,
    net_state,
    save_checkpoint,
    to_batch,
    to_packed,
)
from .rowstore import Chunk, axis_rows, batch_from_shm, take, take_to_shm

#: 更新阶段的 micro-chunk 各自按自身各轴最大值进行 padding（不使用分桶：
#: 更新过程未编译，且按长度排序的 stratum 的 padding 开销仅约 1%）。
NO_BUCKETS = {
    "len_buckets": None,
    "opt_buckets": None,
    "priv_buckets": None,
    "pool_buckets": None,
    "ppool_buckets": None,
}
LEARNER_FORMATS = ("ppo.e2e.learner/3",)


class LossScale:
    """用于 fp16 更新（`Cfg.update_amp`）的动态 loss scaling：fp16 的动态范围
    （最大值 65504，正规数下界约 6e-5）容易导致小梯度下溢，因此在反向传播前
    将 loss 乘以 `scale`，并对汇总后的梯度除以 `scale`。若汇总梯度出现非有限值，
    则跳过该 step 并将 `scale` 减半；连续 `GROW_EVERY` 次正常 step 后将其加倍。
    各 rank 在 `unscale` 之前先执行 all-reduce，从而每个 rank 看到的汇总梯度
    完全一致并做出相同决策。bf16 和 fp32 更新不需要此机制（`Rank.loss_scale` 为 None）。"""

    INIT = 2.0**16
    GROW_EVERY = 200
    MIN, MAX = 1.0, 2.0**24

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.scale, self.clean, self.skipped = self.INIT, 0, 0
        if state is not None:  # 由 fp16 更新保存的状态
            self.scale = float(state["scale"])
            self.clean, self.skipped = int(state["clean"]), int(state["skipped"])

    def unscale(self, g: torch.Tensor) -> torch.Tensor | None:
        """从缩放后的汇总梯度 `g` 还原真实梯度；若溢出则返回 None（跳过该 step）。"""
        if not bool(torch.isfinite(g).all()):
            self.scale = max(self.scale / 2.0, self.MIN)
            self.clean = 0
            self.skipped += 1
            return None
        self.clean += 1
        out = g / self.scale
        if self.clean >= self.GROW_EVERY:
            self.scale = min(self.scale * 2.0, self.MAX)
            self.clean = 0
        return out

    def state(self) -> dict[str, float | int]:
        return {"scale": float(self.scale), "clean": int(self.clean), "skipped": int(self.skipped)}


def ahead(make: Callable[[Any], Any], items: Iterable[Any], depth: int = 2) -> Iterator[Any]:
    """按顺序对 `items` 中的每一项调用 `make(item)`，由单个后台线程提前构建最多
    `depth` 个结果（#1550）：更新步骤在等待设备计算时，主机端可并行构造接下来的
    micro-batch，而非在步骤间隙串行构建。`make` 中抛出的异常会在对应结果到达
    消费处时重新抛出。关闭或销毁该迭代器会终止后台线程。"""
    out: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=max(1, depth))
    stop = threading.Event()
    done = object()

    def put(x: tuple[bool, Any]) -> bool:
        while not stop.is_set():
            try:
                out.put(x, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def run() -> None:
        try:
            for it in items:
                if not put((True, make(it))):
                    return
            put((True, done))
        except BaseException as e:  # 传递给消费者处理
            put((False, e))

    t = threading.Thread(target=run, name="e2e-batch-ahead", daemon=True)
    t.start()
    try:
        while True:
            ok, x = out.get()
            if not ok:
                raise x
            if x is done:
                return
            yield x
    finally:
        stop.set()
        t.join()


def upload(x: np.ndarray, dev: torch.device) -> torch.Tensor:
    """在不触发主机同步的情况下将 `x` 传输到 `dev`：CUDA 拷贝经由可复用 pinned stage
    异步执行，不会阻塞，从而允许主机在设备运算时构建下一个 batch（普通 pageable
    拷贝会等待所有已排队的 kernel 完成）。两种方式得到的数值完全相同。"""
    if dev.type != "cuda":
        return torch.from_numpy(np.ascontiguousarray(x)).to(dev)
    from .net import pin_upload

    return pin_upload(x, dev, pinned=True, reuse_stage=True)


#: `ppo_losses` 的统计项（先标量，后按类型向量），在各 chunk 与各 rank 之间求和。
STAT_SCALARS = (
    "n_v",
    "vloss",
    "n_pi",
    "ploss",
    "ent",
    "ent_n",
    "ent_bonus",
    "kl",
    "clipfrac",
    "dualfrac",
    "isw",
    "is_clamped",
    "n_ks",
    "n_ks_missing",
    "ks_kl",
    "ks_ce",
    "ks_loss",
    "n_fl",
    "fl_loss",
    "fl_below",
)
STAT_VECTORS = ("n_pi_t", "ent_t", "kl_t", "n_v_t", "vloss_t", "n_ks_t", "ks_kl_t")
#: 更新阶段按 (character, type) 分桶统计各类指标，桶索引为 `char * n_types + type`
#: （角色取自每行的 X_CHAR，见 `rowstore.row_chars`），随后折叠回按类型汇总：
#: 既提供按类型合并的结果，也提供按角色拆分的统计（GH #1197）。
N_CHARS = len(C.CHARACTERS)
#: 价值模块的参数名前缀（`E2ENet.value`）：对应 3e-4 的 AdamW 参数组。
VALUE_PREFIXES = ("value.",)


def loss_cfg(cfg: Any) -> A.LossCfg:
    return A.LossCfg(
        clip=float(cfg.clip),
        is_clamp=float(cfg.is_cap),
        dual_clip=float(cfg.dual_clip),
        vf_coef=float(cfg.vf_coef),
        vf_coef_run=None if float(cfg.vf_coef_run) < 0 else float(cfg.vf_coef_run),
        ooc_pi_weight=float(getattr(cfg, "ooc_pi_weight", 1.0)),
    )


def fold_chars(v: Any, n_types: int) -> np.ndarray:
    """将 (character, type) 分桶沿角色维度求和，得到按类型的总和。"""
    return np.asarray(v, np.float64).reshape(-1, n_types).sum(0)


def char_type_means(
    s: Any, n: Any, dtypes: tuple[str, ...], n_types: int | None = None
) -> dict[str, dict[str, float]]:
    """根据 (character, type) 分桶之和 `s` 与计数 `n`（每个角色含 `n_types` 种类型，
    默认为 `len(dtypes)`）计算 {character: {type: s / n}}；仅包含存在样本的分桶，
    无任何样本的角色会被省略。"""
    nt = int(n_types or len(dtypes))
    s2 = np.asarray(s, np.float64).reshape(-1, nt)
    n2 = np.asarray(n, np.float64).reshape(-1, nt)
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for c in range(len(s2)):
            d = type_dict(np.where(n2[c] > 0, s2[c] / n2[c], np.nan), dtypes)
            if d:
                out[C.CHARACTERS[c]] = d
    return out


def distill_char_ids(names: Any) -> np.ndarray:
    """将 `ScheduleCfg.distill_chars` 转换为 `contracts.CHARACTERS` 的索引数组
    （与 `rowstore.row_chars` 返回值一致）；遇到无效角色名时抛出 ValueError。"""
    bad = [c for c in names if c not in C.CHARACTERS]
    if bad or not len(names):
        raise ValueError(f"distill_chars {list(names)!r}: each must be one of {C.CHARACTERS}")
    return np.array([C.CHARACTERS.index(c) for c in names], np.int64)


def checkpoint_filled(path: str) -> tuple[str, ...]:
    """返回 checkpoint 中网络训练时启用的 fill 事件列表（即其 `stamps["filled"]`）。"""
    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    return tuple(sorted((ck.get("cfg") or {}).get("stamps", {}).get("filled") or ()))


def check_distill_teacher_inputs(
    teacher_filled: Any, lane_filled: Any, source: str, where: str = "distill_ckpt"
) -> None:
    """拒绝向 teacher 喂入其训练时未见过的输入格式（GH #1197，即 791 -> 728 案例）。

    "chars" fill 事件不仅会新增输入：在 Ironclad 行上还会改写已有输入（实时伤害
    预览、战术列），因此未开启该事件训练的 teacher 绝不能直接读取开启了 "chars"
    的 lane 行。`source` 为 "update" 时直接喂入 lane 自身的行，因此其 "chars" 必须
    与 lane 一致；为 "acting" 时喂入的是 worker 生成的 chars-off 影子行（shadow rows），
    因此 teacher 必须未启用 "chars"。"""
    t_chars = C.FILL_CHARS in set(teacher_filled or ())
    l_chars = C.FILL_CHARS in set(lane_filled or ())
    if source == "acting":
        if t_chars:
            raise ValueError(
                f'{where}: it was trained with "{C.FILL_CHARS}"; distill_source "acting" '
                'scores chars-off shadow rows: use distill_source "update"'
            )
        return
    if t_chars != l_chars:
        if l_chars:
            raise ValueError(
                f'{where}: it was trained without "{C.FILL_CHARS}" (filled '
                f"{sorted(teacher_filled or ())}) but this lane's rows carry it: use "
                'distill_source "acting" (it scores chars-off shadow rows)'
            )
        raise ValueError(
            f'{where}: it reads "{C.FILL_CHARS}", which this lane\'s rows do not carry'
        )


def check_distill_cfg(cfg: S.ScheduleCfg, lane_filled: Any = None) -> None:
    """对错误的蒸馏配置快速失败（learner 在启动任何 worker 之前调用）：
    校验角色存在、checkpoint 文件的 sha256 与声明一致，以及在提供 `lane_filled`
    （lane 的 `--filled`）时，其输入与 distill source 匹配
    （`check_distill_teacher_inputs`）。"""
    if cfg.distill_ckpt is None:
        return
    distill_char_ids(cfg.distill_chars)
    got = file_sha256(cfg.distill_ckpt)
    if got != cfg.distill_sha256:
        raise ValueError(
            f"distill_ckpt {cfg.distill_ckpt}: sha256 {got} != distill_sha256 {cfg.distill_sha256}"
        )
    if lane_filled is not None:
        check_distill_teacher_inputs(
            checkpoint_filled(cfg.distill_ckpt),
            lane_filled,
            cfg.distill_source,
            f"distill_ckpt {cfg.distill_ckpt}",
        )


def load_distill_rare(cfg: S.ScheduleCfg) -> Any:
    """加载影子行应用的 RareMap JSON（`ScheduleCfg.distill_rare`：#1081 combat
    checkpoint 的 `ck["rare"]`），未配置时返回 None。若映射的 `teachers.rare_sha256`
    与 `distill_rare_sha256` 不符则拒绝加载。"""
    if cfg.distill_rare is None:
        return None
    from .teachers import rare_sha256

    ck = torch.load(str(cfg.distill_rare), map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or "rare" not in ck:
        raise ValueError(f"distill_rare {cfg.distill_rare}: no RareMap (ck['rare'])")
    got = rare_sha256(ck["rare"])
    if got != cfg.distill_rare_sha256:
        raise ValueError(
            f"distill_rare {cfg.distill_rare}: rare_sha256 {got} != distill_rare_sha256"
            f" {cfg.distill_rare_sha256}"
        )
    return ck["rare"]


def load_distill_teacher(
    cfg: S.ScheduleCfg,
    device: torch.device | str,
    *,
    schema_sha256: str,
    vocab_sha256: str,
    student: E2ENet | None = None,
    lane_filled: Any = None,
) -> E2ENet:
    """在 `device` 上加载 `cfg` 指定的冻结蒸馏 teacher（`ScheduleCfg.distill_ckpt`），
    置为 eval 模式且所有参数不计算梯度。拒绝 sha256 不等于 `distill_sha256` 的文件、
    不匹配的 schema 或 vocab、（当提供 `student` 时）不同的 `NetConfig` 或 content prior，
    以及（当提供 `lane_filled` 时）与 distill source 不兼容的输入
    （`check_distill_teacher_inputs`）。"""
    check_distill_cfg(cfg, lane_filled)
    net, _ = load_checkpoint(
        str(cfg.distill_ckpt), schema_sha256=schema_sha256, vocab_sha256=vocab_sha256
    )
    if student is not None:
        if net.cfg.to_dict() != student.cfg.to_dict():
            raise ValueError(
                f"distill_ckpt {cfg.distill_ckpt}: net {net.cfg.to_dict()} != the student's "
                f"{student.cfg.to_dict()}"
            )
        if net.prior_sha256 != student.prior_sha256:
            raise ValueError(
                f"distill_ckpt {cfg.distill_ckpt}: content prior {net.prior_sha256} != the "
                f"student's {student.prior_sha256}"
            )
    net = net.to(device)
    net.eval()
    net.requires_grad_(False)
    return net


def distill_teacher_probs(
    t_logits: torch.Tensor, n_classes: torch.Tensor, sel: torch.Tensor, width: int
) -> torch.Tensor:
    """构造用于 `ppo_losses` teacher 项的 [B, width] fp32 teacher 概率矩阵：
    被选中的行 `sel[j]` 填入 `t_logits[j]`（按顺序对应选中行的 teacher logits）
    在其 `n_classes` 个合并类别上的 softmax，掩码方式与 student 的 log-softmax
    完全一致（`algo.class_mask`、`algo.NEG`）；其余行填充 NaN（无 teacher）。
    `n_classes` 对应全部 B 行；`t_logits` 的宽度可以小于或大于 `width`
    （其按自身子 batch padding），只要能覆盖所有有效类别即可。"""
    b = int(sel.shape[0])
    out = torch.full((b, width), math.nan, dtype=torch.float32, device=t_logits.device)
    if not int(t_logits.shape[0]):
        return out
    nc = n_classes[sel].long()
    lg = torch.full(
        (int(t_logits.shape[0]), width), A.NEG, dtype=torch.float32, device=t_logits.device
    )
    w = min(width, int(t_logits.shape[1]))
    lg[:, :w] = t_logits[:, :w].float()
    cm = A.class_mask(nc, width)
    out[sel] = torch.softmax(lg.masked_fill(~cm, A.NEG), dim=-1)
    return out


def type_dict(v: np.ndarray, dtypes: tuple[str, ...]) -> dict[str, float]:
    """将按类型向量转换为仅包含有效（有样本）类型的 {类型名: 数值} 字典。"""
    out = {}
    for i, x in enumerate(np.asarray(v, np.float64)):
        if math.isfinite(x):
            out[dtypes[i] if i < len(dtypes) else str(i)] = float(x)
    return out


#: `_adv_diag` 的候选过滤阈值，表示为本轮迭代最大 |advantage| 的比例。
ADV_DIAG_FRACS = (0.001, 0.003, 0.01, 0.03, 0.1)


def _adv_diag(
    a: A.AlgoState,
    table: dict[str, np.ndarray],
    ret: A.Returns,
    values: np.ndarray,
    v_behav: np.ndarray,
    it: int,
    dtype: np.ndarray,
    dtypes: tuple[str, ...],
) -> dict[str, Any]:
    """`Cfg.adv_diag`（仅统计，GH #1538 / #1550）：在不实际启用的前提下，评估
    advantage 过滤器与 pre-pass 复用对本次迭代的影响。

    - ``below``：对每个最大 |advantage| 的候选比例，统计低于该阈值的训练行占比
      （总体及按决策类型）；``q``：|advantage| 的各分位数。
    - ``reuse``：将本次迭代新行的价值替换为 ``v_behav`` 后重新计算回报，并在
      student 行上对比两组 advantage（相关性、符号一致率、平均绝对差），同时
      给出价值差异本身的统计。
    """
    tr = ret.trained
    out: dict[str, Any] = {}
    if not tr.any():
        return out
    aa = np.abs(ret.adv[tr])
    top = float(aa.max())
    dt = dtype[tr]
    n_t = len(dtypes)
    cnt = np.maximum(np.bincount(dt, minlength=n_t), 1)
    out["a_max"] = top
    out["q"] = {f"p{q}": float(np.quantile(aa, q / 100)) for q in (10, 25, 50, 75, 90, 99)}
    out["below"] = {
        str(f): {
            "all": float((aa < f * top).mean()),
            "t": type_dict(np.bincount(dt[aa < f * top], minlength=n_t) / cnt, dtypes),
        }
        for f in ADV_DIAG_FRACS
    }
    fresh = np.asarray(table["iter"], np.int64) == it
    v_mix = np.where(fresh, v_behav.astype(np.float64), values)
    ret_b = a.returns(table, v_mix)
    m = ret.pi & fresh
    if int(m.sum()) > 2:
        x, y = ret.adv[m], ret_b.adv[m]
        dv = v_behav[m].astype(np.float64) - values[m]
        out["reuse"] = {
            "rows": int(m.sum()),
            "v_gap_mean": float(dv.mean()),
            "v_gap_abs": float(np.abs(dv).mean()),
            "v_gap_p99": float(np.quantile(np.abs(dv), 0.99)),
            "adv_corr": float(np.corrcoef(x, y)[0, 1]),
            "adv_sign": float((np.sign(x) == np.sign(y)).mean()),
            "adv_gap_abs": float(np.abs(x - y).mean()),
            "adv_abs": float(np.abs(x).mean()),
        }
    return out


class Rank:
    """单个更新 rank。`world == 1` 时无需 torch.distributed。"""

    def __init__(
        self, rank: int, world: int, device: str, cfg: SimpleNamespace, init: dict[str, Any]
    ) -> None:
        self.rank, self.world = rank, world
        self.dev = torch.device(device)
        self.cfg = cfg
        self.schema_sha256 = init["schema_sha256"]
        self.vocab_sha256 = init["vocab_sha256"]
        self.dtypes = tuple(init["dtypes"])
        self.net = net_from_state(
            init["net"], schema_sha256=self.schema_sha256, vocab_sha256=self.vocab_sha256
        ).to(self.dev)
        amp = getattr(cfg, "update_amp", "") or ("bf16" if cfg.bf16 else "fp32")
        self.net.bf16 = amp != "fp32" and self.dev.type == "cuda"
        self.net.amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
        # fp16 更新会对 loss 进行缩放；不含 scale 的旧状态将从初始值重新开始。
        self.loss_scale = (
            LossScale(init.get("loss_scale")) if amp == "fp16" and self.net.bf16 else None
        )
        self.net.train()
        self.algo = A.AlgoState.from_dict(init["algo"])
        self.opt = A.make_optimizer(
            self.net,
            VALUE_PREFIXES,
            cfg=self.algo.cfg,
            input_roots=INPUT_ROOTS,
            weight_decay=float(cfg.weight_decay),
            fused=(self.dev.type == "cuda"),
        )
        if init.get("opt") is not None:
            # 无论保存时是否包含 "input" 参数组（lr_input），均可兼容加载。
            A.load_opt_state(
                self.opt, init["opt"], self.net, VALUE_PREFIXES, input_roots=INPUT_ROOTS
            )
            # 恢复时仅还原优化器矩，不沿用保存的超参数：以当前 cfg 的 base lr
            # （LrWatch 校验目标）和 weight decay 为准（review finding LRN-4）。
            base = self.algo.cfg.base_lrs()
            for g in self.opt.param_groups:
                g["base_lr"] = float(base[g["name"]])
                g["weight_decay"] = float(cfg.weight_decay)
        self.ema: A.Ema | None = None
        if rank == 0:
            # Buffer（冻结的 prior）直接复制到影子权重中，不参与滑动平均。
            state = self.net.state_dict()
            buffers = {k for k, _ in self.net.named_buffers() if k in state}
            self.ema = A.Ema(state, tuple(cfg.ema_decays), copy=buffers)
            if init.get("ema") is not None:
                saved = init["ema"]
                self.ema.load_state_dict(saved)
                # 若 resume 时新增了衰减率（例如追加 ema0.990 缩短盲测滞后），保留已有影子
                # 并用现有最短半衰期影子（或当前权重）初始化新衰减率，而非静默丢弃。
                want_decays = tuple(float(x) for x in cfg.ema_decays)
                missing = [d for d in want_decays if A.Ema.key(d) not in self.ema.shadows]
                if missing:
                    for d in missing:
                        if self.ema.decays:
                            faster = [x for x in self.ema.decays if x <= d]
                            src_d = max(faster) if faster else min(self.ema.decays)
                            seed_src = self.ema.shadows[A.Ema.key(src_d)]
                        else:
                            seed_src = state
                        self.ema.shadows[A.Ema.key(d)] = {
                            k: v.detach().clone() for k, v in seed_src.items()
                        }
                    self.ema.decays = tuple(sorted(set(self.ema.decays) | set(want_decays)))
                    print(
                        f"[e2e] ema resume merged decays -> {list(self.ema.decays)}",
                        flush=True,
                    )
                self.ema.copy_from(state)
        self.loss_cfg = loss_cfg(cfg)
        self._packed: Any = None  # `_fwd_packed` 对应的 pre-pass 前向函数
        self._packed_train: Any = None  # `compile_update` 对应的训练前向/反向函数
        self._packed_train_vhs: Any = None  # 启用训练期辅助头时的训练前向/反向函数（附带 v_hs）
        self._policy_packed: Any = None  # `_probe_kl` 对应的纯策略前向函数（跳过 PRIV 与 Value）
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        # 蒸馏 teacher（`ScheduleCfg.distill_ckpt`）：作为普通属性挂载，绝不作为
        # `net` 的子模块，从而优化器、EMA、同步校验和所有保存逻辑都会自动忽略它。
        # 当指定 checkpoint 且 distill_source 为 "update" 时即加载（即使 lambda 为 0
        # 也会校验 sha）；但仅在 lambda > 0 时运行。使用 "acting" 时，learner 在
        # serving 阶段已对行打分（`tprob`），因此 rank 无需加载 teacher。
        self._run_meta: dict[int, tuple[int, ...]] = {}
        self._run_aux_coef = float(getattr(cfg, "run_aux_coef", 0.0))
        self._aux_mode = str(getattr(cfg, "run_aux_mode", "legacy"))
        if self._aux_mode not in ("legacy", "a3"):
            raise ValueError(f"run_aux_mode {self._aux_mode!r}: expected 'legacy' or 'a3'")
        self._resumed_cold = bool(init.get("opt") is not None)
        self.aux_head: torch.nn.Linear | None = None
        self.aux_opt: torch.optim.AdamW | None = None
        if self._run_aux_coef > 0.0:
            self.aux_head = torch.nn.Linear(int(self.net.cfg.dim), 3).to(self.dev)
            torch.nn.init.zeros_(self.aux_head.weight)
            torch.nn.init.zeros_(self.aux_head.bias)
            saved_aux_mode = str(init.get("run_aux_mode", "legacy"))
            same_mode = saved_aux_mode == self._aux_mode
            if init.get("aux_head") is not None and same_mode:
                self.aux_head.load_state_dict(init["aux_head"])
            elif init.get("aux_head") is not None and not same_mode and rank == 0:
                print(
                    f"[e2e] run_aux_mode changed ({saved_aux_mode} -> {self._aux_mode}); "
                    "resetting aux_head to zeros",
                    flush=True,
                )
            self.aux_opt = torch.optim.AdamW(
                self.aux_head.parameters(),
                lr=float(self.algo.cfg.base_lrs()["value"]),
                weight_decay=float(cfg.weight_decay),
                fused=(self.dev.type == "cuda"),
            )
            if init.get("aux_opt") is not None and same_mode:
                self.aux_opt.load_state_dict(init["aux_opt"])
                for g in self.aux_opt.param_groups:
                    g["weight_decay"] = float(cfg.weight_decay)
        self.distill: E2ENet | None = None
        self.distill_ids = np.zeros(0, np.int64)
        dc = self.algo.cfg
        if dc.distill_ckpt is not None:
            self.distill_ids = distill_char_ids(dc.distill_chars)
            if dc.distill_source == "update":
                self.distill = load_distill_teacher(
                    dc,
                    self.dev,
                    schema_sha256=self.schema_sha256,
                    vocab_sha256=self.vocab_sha256,
                    student=self.net,
                    lane_filled=getattr(cfg, "filled", None),
                )
                self.distill.bf16 = self.net.bf16

    # ── 集合通信 ────────────────────────────────────────────────────────

    def _sum(self, x: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            import torch.distributed as dist

            dist.all_reduce(x)
        return x

    def _flat_grads(self) -> torch.Tensor:
        return torch.cat(
            [
                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                for p in self.params
            ]
        )

    def _set_grads(self, flat: torch.Tensor) -> None:
        o = 0
        for p in self.params:
            k = p.numel()
            p.grad = flat[o : o + k].view_as(p).clone()
            o += k

    def _check_in_sync(self) -> None:
        """校验每个 rank 持有按位一致的权重（若 all-reduce 异常则权重会漂移）。"""
        if self.world == 1:
            return
        import torch.distributed as dist

        with torch.no_grad():
            s = torch.stack([p.double().sum() for p in self.params]).sum().reshape(1)
            got = [torch.zeros_like(s) for _ in range(self.world)]
            dist.all_gather(got, s)
        vals = [float(x) for x in got]
        if len(set(vals)) != 1:
            raise RuntimeError(f"update ranks out of sync: weight checksums {vals}")

    # ── 单次更新 ────────────────────────────────────────────────────────

    def _batch(self, rows: Chunk, idx: np.ndarray) -> Any:
        return to_batch(take(rows, idx), self.dev, pin=True, **NO_BUCKETS)

    def _fwd(self, rows: Chunk, idx: np.ndarray) -> Any:
        return self.net(self._batch(rows, idx))

    def _distill_logits(self, rows: Chunk, idx: np.ndarray) -> torch.Tensor:
        """计算蒸馏 teacher 在行 `idx` 上的策略 logits（无梯度，复用 student 的 autocast）。
        走 serving 路径：不运行 teacher 的价值模块。"""
        assert self.distill is not None
        with torch.no_grad():
            b = to_batch(take(rows, idx), self.dev, pin=True, **NO_BUCKETS)
            return self.distill.policy(b)

    def _run_packed(self, batch: Any) -> Any:
        """在已构建的 `PackedBatch` 上执行 pre-pass 前向，CUDA 上每个 rank 仅编译一次。"""
        if self._packed is None:
            self._packed = self.net.forward_packed_nologp
            if self.dev.type == "cuda":
                self._packed = torch.compile(self.net.forward_packed_nologp, dynamic=True)
        return self._packed(batch)

    def _run_policy_packed(self, batch: Any) -> torch.Tensor:
        """在已构建的 `PackedBatch` 上执行纯策略前向（跳过 PRIV 与 ValueModule）。"""
        if self._policy_packed is None:
            self._policy_packed = self.net.policy_packed
            if self.dev.type == "cuda":
                self._policy_packed = torch.compile(self.net.policy_packed, dynamic=True)
        return self._policy_packed(batch, query_last=True)

    def _fwd_packed(self, rows: Chunk, idx: np.ndarray) -> Any:
        """在 packed（无 padding）路径上执行 `idx` 的 pre-pass 前向传播，
        在 CUDA 上每个 rank 仅编译一次，方式与 learner 的 serving 一致（`Cfg.compile_serve`）。"""
        return self._run_packed(self._packed_batch(rows, idx))

    def _packed_batch(self, rows: Chunk, idx: np.ndarray, *, policy_only: bool = False) -> Any:
        return to_packed(take(rows, idx), self.dev, pin=True, policy_only=policy_only)

    def update(self, job: dict[str, Any]) -> dict[str, Any]:
        a = self.algo
        t0 = time.time()
        it = int(job["it"])
        if a.clocks.it != it:
            raise RuntimeError(f"rank {self.rank}: AlgoState at iteration {a.clocks.it}, job {it}")
        if job.get("run_meta"):
            self._run_meta.update(job["run_meta"])
        dropped = a.hold.drop(job["drop_uids"]) if len(job["drop_uids"]) else 0
        if len(job["drop_uids"]):
            for du in job["drop_uids"].tolist():
                self._run_meta.pop(int(du), None)
        sched = a.begin(int(job["n_collected"]), float(job["t_wall"]))
        table = a.join(job["fresh"])
        if not np.array_equal(table["ref"], job["refs"]):
            raise RuntimeError(
                f"rank {self.rank}: the joined table's order differs from the learner's"
            )
        shm = shared_memory.SharedMemory(name=job["shm"], track=False)
        try:
            rows = Chunk(batch_from_shm(shm, job["layout"]))
            if rows.n != len(table["ref"]):
                raise RuntimeError(f"shm holds {rows.n} rows, the table {len(table['ref'])}")
            res = self._update(sched, table, rows, it, t0, dropped)
            if job.get("pack_held") and self.rank == 0 and not res.get("nonfinite"):
                res["held"], res["stats"]["held_pack_s"] = self._pack_held(
                    table, rows, job.get("owner")
                )
            # 清理已离开 HoldBack 的 run 元数据，避免内存增长。
            if self._run_meta:
                alive_uids = (
                    set(np.unique(a.hold.cols["run_uid"]).tolist()) if len(a.hold) else set()
                )
                for uid in list(self._run_meta):
                    if uid not in alive_uids:
                        del self._run_meta[uid]
            del rows
        finally:
            try:
                shm.close()
            except BufferError:  # 异常导致某个 view 仍存活；映射会随进程退出自动释放
                pass
        return res

    @staticmethod
    def _run_aux_loss(
        v_hs: torch.Tensor,
        aux_head: torch.nn.Linear,
        mask: torch.Tensor,
        targets: torch.Tensor,
        *,
        cnt: int | None = None,
    ) -> tuple[torch.Tensor, int]:
        """局外稠密辅助头损失（floor/48 MSE + reach_a2/reach_a3 BCE），返回 `(sum_loss, count)`。
        使用掩码乘积替代布尔索引，避免每 micro-chunk 触发 GPU->CPU 流同步。"""
        n_valid = int(mask.sum().item()) if cnt is None else int(cnt)
        if n_valid == 0:
            return v_hs.new_zeros(()), 0
        pred = aux_head(v_hs.float())
        mf = mask.float()
        tgt = torch.where(mask[:, None], targets, torch.zeros_like(targets))
        l_floor = 0.5 * ((pred[:, 0] - tgt[:, 0]) ** 2)
        l_a2 = F.binary_cross_entropy_with_logits(pred[:, 1], tgt[:, 1], reduction="none")
        l_a3 = F.binary_cross_entropy_with_logits(pred[:, 2], tgt[:, 2], reduction="none")
        return ((l_floor + 0.25 * l_a2 + 0.25 * l_a3) * mf).sum(), n_valid

    def _pack_held(
        self, table: dict[str, np.ndarray], rows: Chunk, owner: int | None = None
    ) -> tuple[dict[str, Any] | None, float]:
        """将 hold-back 保留的行（`HoldBack.carry`）从 row block 复制到独立共享内存块
        供 learner 使用（第 6 步），并返回该拷贝的耗时。无保留行时返回 None。块名携带
        `owner`（learner 的 pid，见 `rowstore.shm_name`）：由 learner 负责 unlink。"""
        t0 = time.time()
        hold = self.algo.hold
        if not len(hold):
            return None, time.time() - t0
        pos = np.flatnonzero(np.isin(table["ref"], hold.cols["ref"]))
        if len(pos) != len(hold):
            raise RuntimeError(f"{len(hold)} held rows, {len(pos)} of them in the table")
        shm, layout = take_to_shm(rows, pos, owner=owner)
        shm.close()  # 随后由 learner 按名称映射并接管其所有权
        return {"shm": shm.name, "layout": layout, "pos": pos}, time.time() - t0

    def _update(
        self,
        sched: S.IterSchedule,
        table: dict[str, np.ndarray],
        rows: Chunk,
        it: int,
        t0: float,
        dropped: int,
    ) -> dict[str, Any]:
        cfg, a, dev = self.cfg, self.algo, self.dev
        n = len(table["ref"])
        world, rank = self.world, self.rank
        seed_group = max(1, int(getattr(cfg, "seed_group", 1)))
        run_uids = np.asarray(table["run_uid"], np.int64)
        run_seeds = np.zeros(n, np.int64)
        aux_valid = np.zeros(n, bool)
        aux_tgt = np.zeros((n, 3), np.float32)
        if self._run_meta and n:
            u_uniq, u_inv = np.unique(run_uids, return_inverse=True)
            s_u = np.zeros(len(u_uniq), np.int64)
            v_u = np.zeros(len(u_uniq), bool)
            t_u = np.zeros((len(u_uniq), 3), np.float32)
            meta = self._run_meta
            for ui, uid in enumerate(u_uniq.tolist()):
                m = meta.get(uid)
                if m is not None:
                    if len(m) >= 6:
                        sd, fl, ac, bs, rb2, wn = m[:6]
                    else:
                        sd, fl, ac = m[:3]
                        bs, rb2, wn = 0, 0, 0
                    s_u[ui] = sd
                    v_u[ui] = True
                    if self._aux_mode == "a3":
                        t_u[ui, 0] = min(float(bs), 4.0) / 4.0
                        t_u[ui, 1] = 1.0 if rb2 else 0.0
                        t_u[ui, 2] = 1.0 if wn else 0.0
                    else:
                        t_u[ui, 0] = min(float(fl), 48.0) / 48.0
                        t_u[ui, 1] = 1.0 if ac >= 2 else 0.0
                        t_u[ui, 2] = 1.0 if ac >= 3 else 0.0
            run_seeds = s_u[u_inv]
            aux_valid = v_u[u_inv]
            aux_tgt = t_u[u_inv]
        masks = a.returns(
            table,
            np.zeros(n),
            seed_group=seed_group,
            run_seeds=run_seeds if seed_group > 1 else None,
        )
        trained_idx = np.flatnonzero(masks.trained)
        n_tok = np.asarray(table["n_tok"], np.int64)
        per_mb = int(cfg.strata_per_mb)
        n_mb = max(1, round(len(trained_idx) / max(1, int(cfg.minibatch))))
        n_strata = per_mb * n_mb
        strata = [trained_idx[s] for s in A.length_strata(n_tok[trained_idx], n_strata)]
        probe = {int(j) for j in A.probe_strata(n_strata, seed=cfg.seed, it=it, k=cfg.probe_strata)}
        nc_all = np.asarray(table["n_classes"], np.int64)
        act_all = np.asarray(table["action"], np.int64)
        dt_all = np.asarray(table["dtype"], np.int64)
        comb_all = np.asarray(table["is_combat"], bool)
        n_types = a.n_types
        # GH #1197：按 (character, type) 划分的统计分桶（见 N_CHARS）。
        n_ct = N_CHARS * n_types
        if not getattr(cfg, "mix", None):
            char_i = C.CHARACTERS.index(getattr(cfg, "character", C.CHARACTERS[0]))
            ct_all = dt_all if char_i == 0 else char_i * n_types + dt_all
        else:
            ct_all = rowstore.row_chars(rows.rb) * n_types + dt_all

        # ── pre-pass ──
        tp = time.time()
        values = torch.zeros(n, dtype=torch.float32, device=dev)
        lp_prox = torch.zeros(n, dtype=torch.float32, device=dev)
        ent_s = torch.zeros(n_types, device=dev)
        ent_c = torch.zeros(n_types, device=dev)
        ent_n = torch.zeros(n_types, device=dev)  # 归一化熵（仅统计）
        ent_n_ct = torch.zeros(n_ct, device=dev)  # 按 (character, type) 的归一化熵
        probe_prox: dict[int, tuple[np.ndarray, torch.Tensor]] = {}
        # 剪枝数学上永远不会被任何训练行读取的 held 行（bit-exact 等价）：
        # `algo.returns()` 仅对训练战斗行的直接后继（`masks.succ`）及与已训练 OOC 行共享
        # `run_uid` 的局部释放行读取非训练行价值；其余 ~50k held 行写回 NaN，无需前向。
        need_other = np.zeros(n, bool)
        c_succ = masks.succ[masks.trained & comb_all]
        c_succ_ok = c_succ[c_succ >= 0]
        if len(c_succ_ok):
            need_other[c_succ_ok] = True
        tr_r_uids = np.unique(run_uids[masks.trained & ~comb_all])
        if len(tr_r_uids):
            need_other |= np.isin(run_uids, tr_r_uids)
        other = np.flatnonzero(need_other & ~masks.trained & ~masks.dormant)
        other = other[np.argsort(n_tok[other], kind="stable")]
        step = max(1, int(cfg.fwd_chunk))
        chunks = [other[i : i + step] for i in range(0, len(other), step)]
        # `packed_prepass`（#1550）：训练行按长度排序切分为 `fwd_chunk` 大小的块走
        # packed 前向，取代每个 stratum（约 340 行）一次 padded 前向：将 lane 更新的
        # pre-pass 从 20 s 降至 11 s。仅 probe strata 保留 padded 前向，供 `_probe_kl`
        # 在 epoch 结束后以相同路径对比 logits。
        packed = bool(getattr(cfg, "packed_prepass", False))
        fwd = self._fwd_packed if packed else self._fwd
        # `prepass_reuse`（GH #1550）：本次迭代的新行直接复用 serving 网络写出的值，
        # 仅对暂存行和 teacher 执行的行做前向。此时 probe strata 单独做一次前向
        # （与 `packed_prepass` 相同），同时也作为熵估计样本：从训练行中随机抽取的 24 个 strata。
        reuse = bool(getattr(cfg, "prepass_reuse", False))
        v_behav = np.asarray(table["v_behav"], np.float32)
        lp_behav = np.asarray(table["logp_behav"], np.float32)
        served = np.zeros(n, bool)  # 直接采用 serving 网络的价值与对数概率的行
        if reuse:
            fresh_rows = np.asarray(table["iter"], np.int64) == it
            student = np.asarray(table["actor"], np.int64) == A.ACTOR_STUDENT
            served = fresh_rows & (student | ~masks.trained)
            other = other[~served[other]]
            chunks = [other[i : i + step] for i in range(0, len(other), step)]
        own_probe = packed or reuse  # probe strata 单独执行前向
        # 当 `packed and not reuse` 时，probe strata 也是 `trained_idx` 的子集：将其从 `tr`
        # 中扣除并在 probe 循环里只前向一次（同时写入 values/lp_prox/ent 与 probe_prox），
        # 避免对 24 个 probe strata（约 6% 训练行）重复执行第二遍前向。
        dedup_probe = packed and not reuse
        if own_probe:
            if dedup_probe and probe:
                in_probe = np.zeros(n, bool)
                for j in probe:
                    in_probe[strata[j]] = True
                tr = trained_idx[~served[trained_idx] & ~in_probe[trained_idx]]
            else:
                tr = trained_idx[~served[trained_idx]]
            tr = tr[np.argsort(n_tok[tr], kind="stable")]
            if packed and len(tr) > step:
                k_pre = -(-len(tr) // step)
                pre = [tr[i::k_pre] for i in range(k_pre)]
            else:
                pre = [tr[i : i + step] for i in range(0, len(tr), step)]
        else:
            pre = strata
        if own_probe and probe:
            # Packed 前向无跨行交互，`probe_kl` 按行求和完全可加：合并 24 个碎 probe
            # strata 并按 `fwd_chunk` 交错分块，均衡各 chunk 的 token 峰并压成 ~4 次大前向。
            if packed:
                p_parts = [strata[j] for j in sorted(probe) if len(strata[j])]
                if p_parts:
                    p_all = np.concatenate(p_parts)
                    p_all = p_all[np.argsort(n_tok[p_all], kind="stable")]
                    if len(p_all) > step:
                        k_pr = -(-len(p_all) // step)
                        probe_list = [(c, p_all[c::k_pr]) for c in range(k_pr)]
                    else:
                        probe_list = [(0, p_all)]
                else:
                    probe_list = []
            else:
                probe_list = [(j, strata[j]) for j in sorted(probe) if len(strata[j])]
        else:
            probe_list = []
        n_fwd = int(
            sum(len(x) for x in pre)
            + (sum(len(x) for _, x in probe_list) if dedup_probe else 0)
            + sum(len(x) for x in chunks)
        )

        def absorb(idx: np.ndarray, out: Any, *, store: bool = True, ent: bool = True) -> None:
            nonlocal ent_s, ent_c, ent_n, ent_n_ct
            # 合并为单次 int64 H2D 传输（替代每 chunk 6 次独立 pin_memory + 拷贝）。
            meta_t = upload(
                np.stack(
                    (
                        nc_all[idx],
                        idx,
                        act_all[idx],
                        masks.pi[idx].astype(np.int64),
                        dt_all[idx],
                        ct_all[idx],
                    ),
                    axis=0,
                ),
                dev,
            )
            nc, ti, act, m_i, dt_raw, ct_raw = meta_t
            m = m_i.bool()
            lg = out.logits.float()
            cm = A.class_mask(nc, lg.shape[-1])
            if not store and ent:
                # 仅算熵（reuse probe）：非 pi 行置 0，与 algo.entropy_by_type 防御一致
                lg = torch.where(m[:, None], lg, torch.zeros_like(lg))
                lp = torch.log_softmax(lg.masked_fill(~cm, A.NEG), dim=-1)
            else:
                lp = torch.log_softmax(lg.masked_fill(~cm, A.NEG), dim=-1)
                if store:
                    values[ti] = out.value.float()
                    lp_prox[ti] = lp.gather(1, act[:, None]).squeeze(1)
                if not ent:
                    return
            mf = m.float()
            h = -(torch.where(cm, lp.exp() * lp, torch.zeros_like(lp))).sum(-1) * mf
            nc_safe = torch.where(m, nc, torch.full_like(nc, 2))
            hn = h / torch.log(nc_safe.float().clamp(min=2.0))
            dt = torch.where(m, dt_raw, torch.zeros_like(nc))
            ct = torch.where(m, ct_raw, torch.zeros_like(nc))
            ent_s.index_add_(0, dt, h)
            ent_c.index_add_(0, dt, mf)
            ent_n.index_add_(0, dt, hn)
            ent_n_ct.index_add_(0, ct, hn)

        pre_jobs: list[tuple[str, int, np.ndarray]] = []
        for j, idx in enumerate(pre):
            if j % world == rank and len(idx):
                pre_jobs.append(("pre", j, idx))
        if own_probe:
            for j, idx in probe_list:
                if j % world == rank:
                    pre_jobs.append(("probe", j, idx))
        for c, idx in enumerate(chunks):
            if c % world == rank and len(idx):
                pre_jobs.append(("chunk", c, idx))

        pre_build = self._packed_batch if packed else self._batch
        pre_run = self._run_packed if packed else self.net
        self.net.eval()
        self.net.refresh_serve_cache()
        with torch.no_grad():
            pre_batches = ahead(lambda job: pre_build(rows, job[2]), pre_jobs)
            try:
                for kind, j, idx in pre_jobs:
                    out = pre_run(next(pre_batches))
                    if kind == "pre":
                        absorb(idx, out, ent=not reuse)
                        if not own_probe and j in probe:
                            probe_prox[j] = (idx, out.logits.float())
                    elif kind == "probe":
                        probe_prox[j] = (idx, out.logits.float())
                        if dedup_probe:
                            absorb(idx, out, store=True, ent=True)
                        elif reuse:
                            absorb(idx, out, store=False, ent=True)
                    else:
                        values[upload(idx, dev)] = out.value.float()
            finally:
                pre_batches.close()
        self.net.train()
        flat = self._sum(torch.cat([values, lp_prox, ent_s, ent_c, ent_n, ent_n_ct]))
        values_np = flat[:n].double().cpu().numpy()
        lp_prox_np = flat[n : 2 * n].cpu().numpy()
        o = 2 * n
        ent_s_np = flat[o : o + n_types].double().cpu().numpy()
        ent_c_np = flat[o + n_types : o + 2 * n_types].double().cpu().numpy()
        ent_n_np = flat[o + 2 * n_types : o + 3 * n_types].double().cpu().numpy()
        ent_n_ct_np = flat[o + 3 * n_types :].double().cpu().numpy()
        if reuse:
            values_np[served] = v_behav[served]
            lp_prox_np[served] = lp_behav[served]
        # pre-pass 覆盖所有 strata（即所有训练行），此处统计每个分桶的行数。
        # （启用 `prepass_reuse` 时，熵样本为 probe strata 中的行。）
        ent_rows = (
            np.concatenate([strata[j] for j in sorted(probe)] or [trained_idx[:0]])
            if reuse
            else trained_idx
        )
        pi_tr = ent_rows[masks.pi[ent_rows]]
        ent_c_ct_np = np.bincount(ct_all[pi_tr], minlength=n_ct).astype(np.float64)
        prepass_s = time.time() - tp
        nonfinite: list[str] = []
        live = ~masks.dormant
        if not np.isfinite(values_np[live]).all():
            nonfinite.append(f"values (it {it})")
        if not np.isfinite(lp_prox_np[masks.pi]).all():
            nonfinite.append(f"log pi_prox (it {it})")

        # ── 回报、advantage 与学习率 ──
        ret = a.returns(
            table,
            values_np,
            seed_group=seed_group,
            run_seeds=run_seeds if seed_group > 1 else None,
        )
        if not (np.array_equal(ret.trained, masks.trained) and np.array_equal(ret.pi, masks.pi)):
            raise RuntimeError("the loss masks moved with the values")
        sg_stats: dict[str, Any] | None = None
        adv_rloo: np.ndarray | None = None
        if seed_group > 1:
            adv_rloo, sg_stats = A.seed_group_rloo(
                table,
                ret,
                run_seeds,
                alpha=float(getattr(cfg, "seed_group_alpha", -1.0)),
            )
        cold_ooc_skip = False
        if self._resumed_cold:
            self._resumed_cold = False
            ooc_tr = ret.trained & ~comb_all
            n_ooc_tr = int(ooc_tr.sum())
            age_col = np.asarray(table["age"], np.int64) if "age" in table else None
            max_ooc_age = (
                int(age_col[ooc_tr].max()) if (age_col is not None and n_ooc_tr > 0) else 0
            )
            # 冷启续训首轮仅捕获少量全早死一幕局（<5% 训练行且 age==0），跳过该轮 OOC
            # AdvNorm/策略/V_run/aux_head 更新，避免早死选择偏差冲击 Critic 与优势矩
            # （战斗 Critic 与策略仍照常更新）。
            if (
                n_ooc_tr > 0
                and n_ooc_tr < max(1, int(0.05 * len(trained_idx)))
                and max_ooc_age == 0
            ):
                cold_ooc_skip = True
                if rank == 0:
                    print(
                        f"[e2e] cold-resume iter {it}: skipping OOC AdvNorm/pi/V_run/aux shock "
                        f"({n_ooc_tr}/{len(trained_idx)} early-death OOC rows, age=0)",
                        flush=True,
                    )
        base_pi = (ret.pi & comb_all) if cold_ooc_skip else ret.pi
        adv = a.normalize(
            table,
            ret,
            adv_override=adv_rloo,
            mask_override=base_pi if cold_ooc_skip else None,
        )
        # `adv_filter`（GH #1538），在更新矩之后执行：低于阈值的行将去掉策略项
        # （"pi"）或整个移出 minibatch（"pi+v"）。`ret` 本身保持完整，供 hold-back、
        # probe 与统计使用。
        flt = str(getattr(cfg, "adv_filter", "off"))
        if flt not in A.ADV_FILTER_MODES:
            raise ValueError(f"adv_filter {flt!r}: one of {A.ADV_FILTER_MODES}")
        pi_rows, train_strata = base_pi, strata
        flt_stats: dict[str, Any] | None = None
        if flt != "off":
            keep, eta = a.filter_rows(ret, float(cfg.adv_filter_frac))
            n_tr = max(1, len(trained_idx))
            flt_stats = {
                "mode": flt,
                "eta": eta,
                "a_max": a.adv_max,
                "keep": float(keep.sum()) / n_tr,
                "rows_kept": int(keep.sum()),
                "keep_t": type_dict(
                    np.bincount(dt_all[keep], minlength=n_types)
                    / np.maximum(np.bincount(dt_all[ret.trained], minlength=n_types), 1),
                    self.dtypes,
                ),
            }
            if flt == "pi":
                pi_rows = base_pi & keep
            else:
                kept = trained_idx[keep[trained_idx]]
                n_mb_k = max(1, round(len(kept) / max(1, int(cfg.minibatch))))
                train_strata = [kept[s] for s in A.length_strata(n_tok[kept], per_mb * n_mb_k)]
        diag = (
            _adv_diag(a, table, ret, values_np, v_behav, it, dt_all, self.dtypes)
            if (rank == 0 and bool(getattr(cfg, "adv_diag", False)))
            else None
        )
        applied = A.set_lr(self.opt, sched.lr_frac)
        if self.aux_opt is not None:
            for g in self.aux_opt.param_groups:
                g["lr"] = float(applied["value"])
        has_t = np.asarray(table["has_t"], bool)
        beta = sched.beta_rows(dt_all, comb_all)
        # `adv_filter_beta_rescale`：过滤会连同丢弃的行一并拿走其熵奖励（筛选实验中的
        # arm C 损失了四分之一的战斗熵）。此处按决策类型将保留行的熵系数乘以
        # (策略行数 / 保留策略行数)，使每种类型的总熵系数与未过滤时保持一致。
        if flt_stats is not None and bool(getattr(cfg, "adv_filter_beta_rescale", False)):
            n_pi_t = np.bincount(dt_all[base_pi], minlength=n_types).astype(np.float64)
            n_kept_t = np.bincount(dt_all[base_pi & keep], minlength=n_types).astype(np.float64)
            cap = max(1.0, float(getattr(cfg, "adv_filter_beta_cap", A.ADV_FILTER_BETA_CAP)))
            scale_t = np.minimum(n_pi_t / np.maximum(n_kept_t, 1.0), cap)
            scale_t[n_pi_t == 0] = 1.0
            beta = (beta * scale_t[dt_all]).astype(beta.dtype)
            flt_stats["beta_scale_t"] = type_dict(
                np.where(n_pi_t > 0, scale_t, np.nan), self.dtypes
            )
        ks = sched.ks_rows(dt_all, has_t)
        floor_p = sched.floor_rows(dt_all, nc_all)
        floor_w = None
        if floor_p.any():
            floor_w = np.full(n, sched.floor_coef, np.float32)
        else:
            floor_p = None
        target = ret.target
        use_teacher = bool(np.any(sched.ks_types > 0))
        # learner 侧蒸馏（ScheduleCfg.distill_*）：通过相同的 teacher 项，在蒸馏角色
        # 的训练行上施加冻结 teacher 的概率分布约束。
        dcfg = a.cfg
        # "acting"：概率直接取自行自带的 `tprob`（在 serving 时对 chars-off 影子行
        # 打分得到）；缺失该概率的蒸馏行（影子丢失）不计算该项并计入缺失统计。
        acting = bool(dcfg.distill_acting)
        distill_live = bool(
            dcfg.distill_on and sched.policy_on and (acting or self.distill is not None)
        )
        if dcfg.distill_on and use_teacher:
            raise RuntimeError(
                "distillation (distill_lambda > 0) and the stored-row KS teacher (lambda_KS > 0)"
                " are both on: they share the teacher term; turn one off"
            )
        d_sel_all = np.zeros(n, bool)
        distill_missing = 0
        if distill_live:
            d_sel_all = ret.trained & np.isin(rowstore.row_chars(rows.rb), self.distill_ids)
            if acting:
                distill_missing = int((d_sel_all & ~has_t).sum())
                d_sel_all &= has_t
        d_lam = float(dcfg.distill_lambda)
        distill_s = 0.0
        distill_rows = 0
        v_train_mask = (ret.trained & comb_all) if cold_ooc_skip else ret.trained

        def loss_rows(idx: np.ndarray, width: int) -> A.LossRows:
            nonlocal distill_s, distill_rows
            teacher = None
            ks_i = ks[idx]
            if use_teacher and has_t[idx].any():
                flat_t = axis_rows(rows, "tprob", idx)
                teacher = A.pad_ragged(flat_t, nc_all[idx], width=width)
            sel = d_sel_all[idx]
            d_teacher = None
            if distill_live and acting and sel.any():
                flat_t = axis_rows(rows, "tprob", idx)
                teacher = A.pad_ragged(flat_t, nc_all[idx], width=width)
                distill_rows += int(sel.sum())
                ks_i = np.where(sel, d_lam, 0.0)
            elif distill_live and sel.any():
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t1 = time.time()
                t_logits = self._distill_logits(rows, idx[sel])
                d_teacher = distill_teacher_probs(
                    t_logits, upload(nc_all[idx], dev), upload(sel, dev), width
                )
                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                distill_s += time.time() - t1
                distill_rows += int(sel.sum())
                ks_i = np.where(sel, d_lam, 0.0)
            lr_ = A.LossRows.from_numpy(
                dev,
                n_classes=nc_all[idx],
                action=act_all[idx],
                lp_prox=lp_prox_np[idx],
                lp_behav=lp_behav[idx],
                adv=adv[idx],
                target=target[idx],
                pi=pi_rows[idx],
                v=v_train_mask[idx],
                beta=beta[idx],
                ks=ks_i,
                dtype=ct_all[idx],  # 仅用于统计分桶；loss 本身不读取类型
                teacher=teacher,
                floor_p=None if floor_p is None else floor_p[idx],
                floor_w=None if floor_w is None else floor_w[idx],
            )
            if d_teacher is not None:  # 已在目标设备上（from_numpy 仅拷贝 numpy 数组）
                lr_ = dataclasses.replace(lr_, teacher=d_teacher)
            return lr_

        acc: dict[str, torch.Tensor] = {k: torch.zeros((), device=dev) for k in STAT_SCALARS}
        acc.update({k: torch.zeros(n_ct, device=dev) for k in STAT_VECTORS})
        gnorms: list[torch.Tensor] = []
        kls: list[float] = []
        steps = epochs_run = 0
        stopped = False
        tu = time.time()
        # 本 rank 在该 epoch 内的前向 batch，提前在后台构建。启用 `packed_update` 时，
        # 单个 step 的所有 strata 合并为一次 packed（无 padding）前向，而非每个 stratum
        # 单独执行 padded 前向（#1550）：lane 的 micro-batch（约 340 行）太小，kernel
        # 启动开销高于计算本身，而若以 padded 方式合并则会把每行都填充到最长行。由于
        # loss 按行求和，合并后每步梯度在浮点舍入误差内完全一致。
        merged = bool(getattr(cfg, "packed_update", False))
        chunk = max(1, int(getattr(cfg, "update_chunk", 3072)))

        def groups(mb: list[list[np.ndarray]]) -> list[np.ndarray]:
            own = [idx for idx in mb[rank] if len(idx)]
            if not (merged and own):
                return own
            # 按 token 长度排序后跨 chunk 交错切分：packed 前向无 padding，交错分配可使
            # 同一 minibatch 内各 chunk 的总 token 数高度均衡，避免多条长局扎堆导致显存尖峰，
            # 同时保持 minibatch 梯度和完全等价。
            rows_ = np.concatenate(own)
            k = -(-len(rows_) // chunk)
            if k <= 1:
                return [rows_]
            rows_ = rows_[np.argsort(n_tok[rows_], kind="stable")]
            return [rows_[i::k] for i in range(k)]

        compile_upd = bool(getattr(cfg, "compile_update", False)) and merged and dev.type == "cuda"
        want_vhs = self.aux_head is not None
        if want_vhs:
            if compile_upd and self._packed_train_vhs is None:
                self._packed_train_vhs = torch.compile(
                    self.net.forward_packed_nologp_with_vhs, dynamic=True
                )
            upd_fwd = (
                self._packed_train_vhs
                if compile_upd
                else (
                    self.net.forward_packed_nologp_with_vhs if merged else self.net.forward_with_vhs
                )
            )
        else:
            if compile_upd and self._packed_train is None:
                self._packed_train = torch.compile(self.net.forward_packed_nologp, dynamic=True)
            upd_fwd = (
                self._packed_train
                if compile_upd
                else (self.net.forward_packed_nologp if merged else self.net)
            )
        build = self._packed_batch if merged else self._batch
        # 在 epoch 循环前于 CPU 端一次性校验全部训练行的 (n_classes, action)，
        # 彻底消除每个 micro-chunk 内 `ppo_losses` 的 `bool(bad.any())` CUDA 流同步。
        if sched.policy_on and trained_idx.size:
            bad_cpu = ret.trained & ((nc_all < 2) | (act_all < 0) | (act_all >= nc_all))
            if bool(bad_cpu.any()):
                bi = int(np.flatnonzero(bad_cpu)[0])
                raise ValueError(
                    f"row {bi}: n_classes {int(nc_all[bi])}, action {int(act_all[bi])}"
                    " (a stored row needs 2 or more classes and an action among them)"
                )
        prefetch_lr = not use_teacher and not (distill_live and bool(d_sel_all.any()))
        aux_loss_acc = torch.zeros((), device=dev)
        aux_rows_tot = 0
        aux_ooc_mask = np.zeros(n, bool) if cold_ooc_skip else (ret.trained & ~comb_all & aux_valid)
        for epoch in range(int(cfg.epochs)):
            if not trained_idx.size or nonfinite:
                break
            mbs = A.epoch_minibatches(
                train_strata, seed=cfg.seed, it=it, epoch=epoch, per_mb=per_mb, world=world
            )
            mb_groups = [groups(mb) for mb in mbs]
            mine = [idx for gs in mb_groups for idx in gs]
            if prefetch_lr:
                batches = ahead(lambda idx: (build(rows, idx), loss_rows(idx, 0)), mine)
            else:
                batches = ahead(lambda idx: (build(rows, idx), None), mine)
            for mb, gs in zip(mbs, mb_groups, strict=True):
                denom = float(sum(len(s) for rr in mb for s in rr))
                if denom == 0:
                    continue
                mb_aux_rows = 0
                for idx in gs:
                    batch, lr_pre = next(batches)
                    if want_vhs:
                        out, v_hs = upd_fwd(batch)
                    else:
                        out = upd_fwd(batch)
                        v_hs = None
                    lr_in = (
                        lr_pre if lr_pre is not None else loss_rows(idx, int(out.logits.shape[1]))
                    )
                    lo = A.ppo_losses(
                        out.logits,
                        out.value,
                        lr_in,
                        policy_on=sched.policy_on,
                        denom=denom,
                        cfg=self.loss_cfg,
                        n_types=n_ct,
                        check_actions=False,
                    )
                    tot_loss = lo.loss
                    if self.aux_head is not None and v_hs is not None:
                        am_np = aux_ooc_mask[idx]
                        al_c_cpu = int(am_np.sum())
                        if al_c_cpu:
                            al_sum, al_cnt = self._run_aux_loss(
                                v_hs,
                                self.aux_head,
                                upload(am_np, dev).bool(),
                                upload(aux_tgt[idx], dev),
                                cnt=al_c_cpu,
                            )
                            tot_loss = tot_loss + (self._run_aux_coef / denom) * al_sum
                            aux_loss_acc = aux_loss_acc + al_sum.detach()
                            aux_rows_tot += al_cnt
                            mb_aux_rows += al_cnt
                    ls = self.loss_scale
                    (tot_loss if ls is None else tot_loss * ls.scale).backward()
                    for k, v in lo.stats.items():
                        acc[k] = acc[k] + v
                if self.world == 1 and self.loss_scale is None:
                    gparams = [p for p in self.params if p.grad is not None]
                    if self.aux_head is not None:
                        gparams.extend(p for p in self.aux_head.parameters() if p.grad is not None)
                    gn = (
                        torch.nn.utils.clip_grad_norm_(gparams, float(cfg.grad_clip))
                        if gparams
                        else torch.zeros((), device=dev)
                    )
                    if not bool(torch.isfinite(gn)):
                        nonfinite.append(f"gradient (it {it}, epoch {epoch})")
                        self.opt.zero_grad(set_to_none=True)
                        if self.aux_opt is not None:
                            self.aux_opt.zero_grad(set_to_none=True)
                        continue
                    self.opt.step()
                    if self.aux_opt is not None and mb_aux_rows > 0:
                        self.aux_opt.step()
                    if self.aux_opt is not None:
                        self.aux_opt.zero_grad(set_to_none=True)
                    gnorms.append(gn.detach())
                    self.opt.zero_grad(set_to_none=True)
                    steps += 1
                else:
                    g_main = self._flat_grads()
                    n_main = g_main.numel()
                    aux_params = (
                        list(self.aux_head.parameters()) if self.aux_head is not None else []
                    )
                    if aux_params:
                        aux_raw = torch.cat(
                            [
                                (p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1)
                                for p in aux_params
                            ]
                        )
                        g_all = self._sum(torch.cat([g_main, aux_raw]))
                        has_aux_mb = bool(
                            float(self._sum(torch.tensor(float(mb_aux_rows), device=dev)).item())
                            > 0
                        )
                    else:
                        g_all = self._sum(g_main)
                        has_aux_mb = False
                    if self.loss_scale is not None:
                        unscaled = self.loss_scale.unscale(g_all)
                        if unscaled is None:  # fp16 溢出：跳过本步，不触发 NaN 中止
                            self.opt.zero_grad(set_to_none=True)
                            if self.aux_opt is not None:
                                self.aux_opt.zero_grad(set_to_none=True)
                            continue
                        g_all = unscaled
                    if not bool(torch.isfinite(g_all).all()):
                        nonfinite.append(f"gradient (it {it}, epoch {epoch})")
                        self.opt.zero_grad(set_to_none=True)
                        if self.aux_opt is not None:
                            self.aux_opt.zero_grad(set_to_none=True)
                        continue
                    self._set_grads(g_all[:n_main])
                    gparams = [p for p in self.params if p.grad is not None]
                    if aux_params and has_aux_mb:
                        ao = n_main
                        for p in aux_params:
                            ak = p.numel()
                            p.grad = g_all[ao : ao + ak].view_as(p).clone()
                            ao += ak
                        gparams.extend(aux_params)
                    elif self.aux_opt is not None:
                        self.aux_opt.zero_grad(set_to_none=True)
                    gn = (
                        torch.nn.utils.clip_grad_norm_(gparams, float(cfg.grad_clip))
                        if gparams
                        else torch.zeros((), device=dev)
                    )
                    self.opt.step()
                    if self.aux_opt is not None and has_aux_mb:
                        self.aux_opt.step()
                    if self.aux_opt is not None:
                        self.aux_opt.zero_grad(set_to_none=True)
                    gnorms.append(gn.detach())
                    self.opt.zero_grad(set_to_none=True)
                    steps += 1
            batches.close()
            epochs_run += 1
            kl = self._probe_kl(rows, probe_prox, nc_all, masks.pi, packed=packed)
            kls.append(kl)
            if a.kl.stop(kl, sched, a.cfg):
                stopped = True
                break
        if self.aux_head is not None and self.world > 1:
            aux_pair = self._sum(
                torch.stack([aux_loss_acc, torch.tensor(float(aux_rows_tot), device=dev)])
            )
            aux_loss_sum = float(aux_pair[0].item())
            aux_rows_tot = round(float(aux_pair[1].item()))
        else:
            aux_loss_sum = float(aux_loss_acc.item())

        # ── 轻量双锚定 OOC PPG 阶段（局外 Critic/Aux + 局外/战斗双侧 KL 锚定）──
        ppg_stats: dict[str, Any] | None = None
        ppg_every = int(getattr(cfg, "ppg_every", 0))
        if (
            ppg_every > 0
            and it > 0
            and (it % ppg_every == 0)
            and sched.policy_on
            and not nonfinite
            and self.world == 1
            and self.loss_scale is None
        ):
            ooc_idx = trained_idx[~comb_all[trained_idx]]
            if len(ooc_idx) >= 256:
                t_ppg = time.time()
                ppg_ep = max(1, int(getattr(cfg, "ppg_epochs", 2)))
                ppg_beta = float(getattr(cfg, "ppg_beta_clone", 1.0))
                ppg_lr_scale = float(getattr(cfg, "ppg_lr_scale", 0.5))
                ppg_mb = max(256, int(getattr(cfg, "ppg_minibatch", 8192)))
                ppg_c_anchor = max(0, int(getattr(cfg, "ppg_combat_anchor", 12288)))
                rng_ppg = np.random.default_rng(int(cfg.seed) * 1_000_003 + it)
                comb_idx = trained_idx[comb_all[trained_idx]]
                if ppg_c_anchor > 0 and len(comb_idx) > 0:
                    k_ca = min(ppg_c_anchor, len(comb_idx))
                    comb_anchor = rng_ppg.choice(comb_idx, size=k_ca, replace=False)
                    ppg_idx = np.concatenate([ooc_idx, comb_anchor])
                else:
                    comb_anchor = comb_idx[:0]
                    ppg_idx = ooc_idx
                is_ooc_ppg = ~comb_all[ppg_idx]
                max_nc = int(nc_all[ppg_idx].max())
                old_lp_ppg = torch.zeros((len(ppg_idx), max_nc), device=dev, dtype=torch.float32)
                self.net.eval()
                self.net.refresh_serve_cache()
                with torch.no_grad():
                    k_snap = max(1, -(-len(ppg_idx) // step))
                    snap_pos = np.array_split(np.arange(len(ppg_idx)), k_snap)
                    for sp in snap_pos:
                        if not len(sp):
                            continue
                        ci = ppg_idx[sp]
                        if packed:
                            lg_raw = self._run_policy_packed(
                                self._packed_batch(rows, ci, policy_only=True)
                            )
                        else:
                            lg_raw = self.net(self._batch(rows, ci)).logits
                        w_p = int(nc_all[ci].max())
                        lg_p = lg_raw[:, :w_p].float()
                        cm_p = A.class_mask(upload(nc_all[ci], dev), w_p)
                        lp_p = torch.log_softmax(lg_p.masked_fill(~cm_p, A.NEG), dim=-1)
                        old_lp_ppg[sp[0] : sp[-1] + 1, :w_p] = torch.where(
                            cm_p, lp_p, torch.zeros_like(lp_p)
                        )
                self.net.train()
                ppg_applied = A.set_lr(self.opt, sched.lr_frac * ppg_lr_scale)
                if self.aux_opt is not None:
                    for g in self.aux_opt.param_groups:
                        g["lr"] = float(ppg_applied["value"])
                pv_acc = torch.zeros((), device=dev)
                pkl_ooc_acc = torch.zeros((), device=dev)
                pkl_comb_acc = torch.zeros((), device=dev)
                paux_acc = torch.zeros((), device=dev)
                p_ooc_rows = p_comb_rows = p_aux_rows = p_steps = 0
                k_mb = max(1, round(len(ppg_idx) / ppg_mb))
                for _pe in range(ppg_ep):
                    perm = rng_ppg.permutation(len(ppg_idx))
                    for loc in np.array_split(perm, k_mb):
                        mb_len = float(len(loc))
                        ooc_mb = max(1.0, float(is_ooc_ppg[loc].sum()))
                        k_c = -(-len(loc) // chunk)
                        loc_sorted = loc[np.argsort(n_tok[ppg_idx[loc]], kind="stable")]
                        sub_locs = [loc_sorted[i::k_c] for i in range(k_c)] if k_c > 1 else [loc]
                        for sl in sub_locs:
                            ci = ppg_idx[sl]
                            ooc_sl = is_ooc_ppg[sl]
                            n_ooc_sl = int(ooc_sl.sum())
                            n_comb_sl = len(sl) - n_ooc_sl
                            if want_vhs:
                                out_p, v_hs_p = upd_fwd(build(rows, ci))
                            else:
                                out_p = upd_fwd(build(rows, ci))
                                v_hs_p = None
                            ooc_m = upload(ooc_sl, dev).float()
                            tgt_t = upload(target[ci], dev).float()
                            vl_t = (0.5 * ((out_p.v_run.float() - tgt_t) ** 2) * ooc_m).sum()
                            w_t = int(nc_all[ci].max())
                            lg_t = out_p.logits[:, :w_t].float()
                            cm_t = A.class_mask(upload(nc_all[ci], dev), w_t)
                            new_lp = torch.log_softmax(lg_t.masked_fill(~cm_t, A.NEG), dim=-1)
                            new_lp_safe = torch.where(cm_t, new_lp, torch.zeros_like(new_lp))
                            old_lp = torch.where(
                                cm_t, old_lp_ppg[upload(sl, dev), :w_t], torch.zeros_like(new_lp)
                            )
                            old_p = torch.where(cm_t, old_lp.exp(), torch.zeros_like(old_lp))
                            kl_row = (old_p * (old_lp - new_lp_safe)).sum(-1)
                            kl_t = kl_row.sum()
                            loss_p = vl_t / ooc_mb + ppg_beta * (kl_t / mb_len)
                            if self.aux_head is not None and v_hs_p is not None and n_ooc_sl:
                                am_p = aux_ooc_mask[ci]
                                al_c_cpu = int(am_p.sum())
                                if al_c_cpu:
                                    al_s, al_c = self._run_aux_loss(
                                        v_hs_p,
                                        self.aux_head,
                                        upload(am_p, dev).bool(),
                                        upload(aux_tgt[ci], dev),
                                        cnt=al_c_cpu,
                                    )
                                    loss_p = loss_p + (self._run_aux_coef / ooc_mb) * al_s
                                    paux_acc = paux_acc + al_s.detach()
                                    p_aux_rows += al_c
                            loss_p.backward()
                            pv_acc = pv_acc + vl_t.detach()
                            pkl_ooc_acc = pkl_ooc_acc + (kl_row.detach() * ooc_m).sum()
                            pkl_comb_acc = pkl_comb_acc + (kl_row.detach() * (1.0 - ooc_m)).sum()
                            p_ooc_rows += n_ooc_sl
                            p_comb_rows += n_comb_sl
                        gparams = [p for p in self.params if p.grad is not None]
                        if self.aux_head is not None:
                            gparams.extend(
                                p for p in self.aux_head.parameters() if p.grad is not None
                            )
                        gn_p = (
                            torch.nn.utils.clip_grad_norm_(gparams, float(cfg.grad_clip))
                            if gparams
                            else torch.zeros((), device=dev)
                        )
                        if bool(torch.isfinite(gn_p)):
                            self.opt.step()
                            if self.aux_opt is not None:
                                self.aux_opt.step()
                            p_steps += 1
                        self.opt.zero_grad(set_to_none=True)
                        if self.aux_opt is not None:
                            self.aux_opt.zero_grad(set_to_none=True)
                A.set_lr(self.opt, sched.lr_frac)
                if self.aux_opt is not None:
                    for g in self.aux_opt.param_groups:
                        g["lr"] = float(applied["value"])
                kl_after = self._probe_kl(rows, probe_prox, nc_all, masks.pi, packed=packed)
                pv_sum = float(pv_acc.item())
                pkl_ooc_sum = float(pkl_ooc_acc.item())
                pkl_comb_sum = float(pkl_comb_acc.item())
                paux_sum = float(paux_acc.item())
                ppg_stats = {
                    "s": time.time() - t_ppg,
                    "rows": len(ooc_idx),
                    "combat_rows": len(comb_anchor),
                    "epochs": ppg_ep,
                    "steps": p_steps,
                    "vloss": pv_sum / max(1, p_ooc_rows),
                    "kl": (pkl_ooc_sum + pkl_comb_sum) / max(1, p_ooc_rows + p_comb_rows),
                    "kl_ooc": pkl_ooc_sum / max(1, p_ooc_rows),
                    "kl_combat": pkl_comb_sum / max(1, p_comb_rows) if p_comb_rows else 0.0,
                    "probe_kl_after": kl_after,
                    "aux": paux_sum / max(1, p_aux_rows) if p_aux_rows else 0.0,
                }
        update_s = time.time() - tu
        ent_mean = np.where(ent_c_np > 0, ent_s_np / np.maximum(ent_c_np, 1.0), np.nan)
        info = a.end(table, ret, probe_kl=kls[-1] if kls else None, entropy_per_type=ent_mean)
        if self.ema is not None and not nonfinite:
            self.ema.update(self.net.state_dict())
        self._check_in_sync()

        keys = list(acc)
        flat_s = self._sum(torch.cat([acc[k].reshape(-1).float() for k in keys]))
        if not bool(torch.isfinite(flat_s).all()):
            nonfinite.append("loss statistics")
        sums: dict[str, Any] = {}
        o = 0
        for k in keys:
            m = acc[k].numel()
            sums[k] = flat_s[o : o + m].reshape(acc[k].shape).cpu()
            o += m
        sums_ct = {k: sums[k].numpy() for k in STAT_VECTORS}
        for k in STAT_VECTORS:
            sums[k] = fold_chars(sums_ct[k], n_types)
        means = A.stats_means(sums)
        if rank != 0:
            return {"nonfinite": nonfinite}

        stats: dict[str, Any] = sched.log_fields(applied)
        stats.update(
            {
                "kl_m_next": info["kl_m"],
                "collapsed_types": info["collapsed_types"],
                "probe_kl": kls[-1] if kls else math.nan,
                "probe_kl_epochs": kls,
                "kl_stopped": stopped,
                "epochs_run": epochs_run,
                "steps": steps,
                "gradnorm_mean": float(torch.stack(gnorms).mean()) if gnorms else math.nan,
                "gradnorm_max": float(torch.stack(gnorms).max()) if gnorms else math.nan,
                "loss_scale": None if self.loss_scale is None else self.loss_scale.scale,
                "skipped_steps": 0 if self.loss_scale is None else self.loss_scale.skipped,
                "n_table": n,
                "n_strata": n_strata,
                "n_probe_strata": len(probe),
                "padding": A.padding_ratio(n_tok, strata),
                "held_dropped": dropped,
                "prepass_s": prepass_s,
                "prepass_rows_fwd": n_fwd,
                "update_s": update_s,
                "rank_s": time.time() - t0,
                "nonfinite": nonfinite,
            }
        )
        stats.update(ret.stats(table))
        if flt_stats is not None:
            stats["adv_filter"] = flt_stats
        if reuse:
            stats["prepass_rows_served"] = int(served.sum())
        if diag is not None:
            stats["adv_diag"] = diag
        if sg_stats is not None:
            stats["seed_group"] = sg_stats
        if self.aux_head is not None:
            stats["run_aux"] = {
                "loss": aux_loss_sum / max(1, aux_rows_tot) if aux_rows_tot else 0.0,
                "rows": aux_rows_tot,
                "coef": self._run_aux_coef,
            }
        if ppg_stats is not None:
            stats["ppg"] = ppg_stats
        for k, v in means.items():
            if isinstance(v, np.ndarray):
                if k not in ("n_pi_t", "n_v_t", "n_ks_t"):
                    stats[k] = type_dict(v, self.dtypes)
            else:
                stats[k] = v
        stats["ent_prox_t"] = type_dict(ent_mean, self.dtypes)
        ent_norm = np.where(ent_c_np > 0, ent_n_np / np.maximum(ent_c_np, 1.0), np.nan)
        stats["ent_norm_t"] = type_dict(ent_norm, self.dtypes)
        # GH #1197，按角色统计：同样的按类型归一化熵与 k3 KL，以及所有类型合并的
        # 价值损失（对应 learner 的 `by_char`）。
        dts = self.dtypes
        stats["ent_norm_ct"] = char_type_means(ent_n_ct_np, ent_c_ct_np, dts, n_types)
        stats["kl_ct"] = char_type_means(sums_ct["kl_t"], sums_ct["n_pi_t"], dts, n_types)
        vl_c = sums_ct["vloss_t"].reshape(N_CHARS, n_types).sum(1)
        nv_c = sums_ct["n_v_t"].reshape(N_CHARS, n_types).sum(1)
        stats["vloss_c"] = {
            C.CHARACTERS[c]: float(vl_c[c] / nv_c[c]) for c in range(N_CHARS) if nv_c[c] > 0
        }
        if dcfg.distill_on:
            # learner 侧蒸馏（其损失走 teacher 项，因此也记入 ks_kl / ks_loss）。
            n_v_all = float(sums["n_v"])
            stats.update(
                {
                    "distill_lambda": d_lam,
                    "distill_source": dcfg.distill_source,
                    # 跨 epoch 的 teacher 行数：前向推理（"update"）或已存储概率（"acting"）。
                    "distill_rows": distill_rows,
                    # "acting"：table 参与训练但缺少概率的蒸馏行数（影子丢失）。
                    "distill_rows_missing": distill_missing,
                    "distill_fwd_s": distill_s,
                    "distill_kl": means.get("ks_kl", math.nan),
                    "distill_loss": means.get("ks_loss", math.nan),
                    # 在 minibatch 平均损失中的占比（按所有训练行摊分）。
                    "distill_loss_per_row": (
                        float(sums["ks_loss"]) / n_v_all if n_v_all > 0 else math.nan
                    ),
                    "distill_kl_t": type_dict(means.get("ks_kl_t", np.zeros(0)), dts),
                    "distill_kl_ct": char_type_means(
                        sums_ct["ks_kl_t"], sums_ct["n_ks_t"], dts, n_types
                    ),
                }
            )
        stats["is_tails"] = is_tails(lp_prox_np, lp_behav, ret.pi, float(cfg.is_cap))
        stats["loss_total"] = float(
            np.nansum([stats.get(k, math.nan) for k in ("vloss", "ploss", "ks_loss")])
            - (stats.get("ent_bonus") if math.isfinite(stats.get("ent_bonus", math.nan)) else 0.0)
        )
        tr = ret.trained
        for name, m in (("combat", tr & comb_all), ("run", tr & ~comb_all)):
            stats[f"ev_{name}"] = A.explained_variance(target, values_np, m)
            stats[f"v_mean_{name}"] = float(values_np[m].mean()) if m.any() else math.nan
            stats[f"target_mean_{name}"] = float(target[m].mean()) if m.any() else math.nan
        if tr.any():
            stale = it - np.asarray(table["version"], np.int64)[tr]
            stats["staleness_mean"] = float(stale.mean())
            stats["staleness_max"] = int(stale.max())
            age = it - np.asarray(table["iter"], np.int64)[tr]
            stats["row_age_mean"] = float(age.mean())
            stats["row_age_max"] = int(age.max())
            # 本次迭代自身的新行：反映异步循环的 serving 延迟（按构造至多为 1），
            # 与暂存 run 行的龄期区分开（review LRN-3）。
            fresh = age == 0
            if fresh.any():
                stats["staleness_fresh_mean"] = float(stale[fresh].mean())
                stats["staleness_fresh_max"] = int(stale[fresh].max())
        return {
            "net": {k: v.detach().cpu().numpy() for k, v in self.net.state_dict().items()},
            "algo": a.to_dict(),
            "stats": stats,
            "nonfinite": nonfinite,
        }

    def _probe_kl(
        self,
        rows: Chunk,
        probe_prox: dict[int, tuple[np.ndarray, torch.Tensor]],
        nc_all: np.ndarray,
        pi: np.ndarray,
        *,
        packed: bool = False,
    ) -> float:
        s = torch.zeros(2, device=self.dev)
        items = list(probe_prox.values())
        self.net.eval()
        self.net.refresh_serve_cache()
        with torch.no_grad():
            if packed:
                batches = ahead(
                    lambda item: self._packed_batch(rows, item[0], policy_only=True), items
                )
                for idx, lg_prox in items:
                    lg = self._run_policy_packed(next(batches))
                    ks, kc = A.probe_kl(
                        lg,
                        lg_prox,
                        upload(nc_all[idx], self.dev),
                        upload(pi[idx], self.dev),
                    )
                    s[0] += ks
                    s[1] += kc
            else:
                for idx, lg_prox in items:
                    ks, kc = A.probe_kl(
                        self._fwd(rows, idx).logits,
                        lg_prox,
                        upload(nc_all[idx], self.dev),
                        upload(pi[idx], self.dev),
                    )
                    s[0] += ks
                    s[1] += kc
        self.net.train()
        s = self._sum(s)
        return float(s[0] / s[1]) if float(s[1]) > 0 else math.nan

    # ── 检查点（rank 0） ────────────────────────────────────────────────

    def full_state(self, job: dict[str, Any]) -> dict[str, Any]:
        """组装恢复训练所需的全部状态（对应 learner 的 `STATE_FORMAT`）。"""
        stamps = dict(job["stamps"])
        return {
            "format": job["format"],
            "net": net_state(
                self.net,
                schema_sha256=self.schema_sha256,
                vocab_sha256=self.vocab_sha256,
                stamps=stamps,
            ),
            "opt": self.opt.state_dict(),
            "ema": None if self.ema is None else self.ema.state_dict(),
            # 仅用于 fp16（`update_amp`）；bf16 或 fp32 恢复时忽略该项，
            # 而 fp16 恢复不含该项的状态时会从初始 scale 重新开始。
            "loss_scale": None if self.loss_scale is None else self.loss_scale.state(),
            "aux_head": None if self.aux_head is None else self.aux_head.state_dict(),
            "aux_opt": None if self.aux_opt is None else self.aux_opt.state_dict(),
            "run_aux_mode": self._aux_mode,
            "algo": self.algo.to_dict(),
            "learner": job["learner_state"],
            "held": held_blob(job.get("held")),
            "stamps": stamps,
        }

    def slim_state(self, job: dict[str, Any]) -> dict[str, Any]:
        """仅包含模型权重与所有 EMA（ops contract 中的 slim state）。"""
        kw = {
            "schema_sha256": self.schema_sha256,
            "vocab_sha256": self.vocab_sha256,
            "stamps": dict(job["stamps"]),
        }
        return {
            "format": SLIM_FORMAT,
            "net": net_state(self.net, **kw),
            "ema": None if self.ema is None else self.ema.state_dict(),
            "learner": job["learner_state"],
            "stamps": dict(job["stamps"]),
        }

    def save(self, job: dict[str, Any]) -> list[str]:
        """按 `job` 要求通过 `ppo.e2e.ckpt` 写出状态文件：state.pt、滚动全量状态、
        固定保留状态（pinned states，按原因各一份）以及 slim 状态。"""
        sd = ckpt.SaveDir(job["save_dir"])
        d = int(job["learner_state"]["decisions"])
        it = int(job["learner_state"]["it"])
        written: list[str] = []
        if job.get("state") or job.get("full") or job.get("pins"):
            full = self.full_state(job)

            def writer(p: Any) -> None:
                torch.save(full, p)

            if job.get("state"):
                written.append(str(ckpt.save_state(sd, writer, decisions=d, it=it)))
            if job.get("full"):
                path = ckpt.save_full(sd, writer, decisions=d, keep=int(job["full_keep"]))
                written.append(str(path))
            for reason in job.get("pins") or []:
                written.append(str(ckpt.pin(sd, decisions=d, reason=reason, data=writer)))
        if job.get("slim"):
            slim = self.slim_state(job)
            written.append(str(ckpt.save_slim(sd, lambda p: torch.save(slim, p), decisions=d)))
        return written


SLIM_FORMAT = "ppo.e2e.slim/1"


def normalized_entropy_by_type(
    logits: torch.Tensor,
    n_classes: torch.Tensor,
    dtype: np.ndarray,
    mask: np.ndarray,
    n_types: int,
) -> torch.Tensor:
    """按决策类型累加 ``mask`` 行的归一化熵 Entropy / log(n_classes)（仅用于统计）。"""
    dev = logits.device
    m = upload(np.asarray(mask, bool), dev)
    nc = torch.where(m, n_classes.long(), torch.full_like(n_classes.long(), 2))
    cm = A.class_mask(nc, logits.shape[-1])
    lg = torch.where(m[:, None], logits.float(), torch.zeros_like(logits, dtype=torch.float32))
    lp = torch.log_softmax(lg.masked_fill(~cm, A.NEG), dim=-1)
    h = -(torch.where(cm, lp.exp() * lp, torch.zeros_like(lp))).sum(-1)
    hn = h / torch.log(nc.float().clamp(min=2.0))
    dt = upload(np.asarray(dtype, np.int64), dev)
    dt = torch.where(m, dt, torch.zeros_like(dt))
    return torch.zeros(n_types, device=dev).index_add(0, dt, hn * m.float())


def is_tails(
    lp_prox: np.ndarray, lp_behav: np.ndarray, pi: np.ndarray, cap: float
) -> dict[str, float]:
    """统计 student 执行的训练行上 IS weight（pi_prox / pi_behav）的尾部指标：
    p01、p99、最大值以及超过截断上限的比例（ops contract 中的 `is_tails`）。"""
    m = np.asarray(pi, bool)
    if not m.any():
        return {"p01": math.nan, "p99": math.nan, "max": math.nan, "frac_clamped": math.nan}
    w = np.exp(np.asarray(lp_prox, np.float64)[m] - np.asarray(lp_behav, np.float64)[m])
    return {
        "p01": float(np.quantile(w, 0.01)),
        "p99": float(np.quantile(w, 0.99)),
        "max": float(w.max()),
        "frac_clamped": float((w > cap).mean()),
    }


def held_blob(h: dict[str, Any] | None) -> dict[str, Any] | None:
    """从 learner 的共享内存中读取暂存行（一个 `contracts` row batch：包含 Token、
    teacher 概率与行动时字段），转为可供 `weights_only` 加载读回的张量字典
    （见 `learner.held_from_state`）。"""
    if not h:
        return None
    shm = shared_memory.SharedMemory(name=h["shm"], track=False)
    try:
        views = batch_from_shm(shm, h["layout"])
        rows = {k: torch.from_numpy(np.array(v, copy=True)) for k, v in views.items()}
        del views
    finally:
        try:
            shm.close()
        except BufferError:
            pass
    return {"refs": torch.from_numpy(np.asarray(h["refs"], np.int64)), "rows": rows}


def variant_decay(variant: str) -> float | None:
    """将评估变体名解析为衰减率："raw" -> None；"ema0996" -> 0.996（ops contract 约定）。"""
    if variant == "raw":
        return None
    digits = variant.removeprefix("ema")
    if not digits.isdigit() or not digits.startswith("0"):
        raise ValueError(f"eval variant {variant!r}: raw or ema<digits> (ema0996)")
    return float("0." + digits[1:])


def export_variant(state_path: str, variant: str, out: str) -> str:
    """从全量或 slim 状态中导出一个变体（原始权重或某个 EMA）为 WP4b 网络 checkpoint
    （`net.save_checkpoint`，供评估器加载）；返回导出文件的 sha256。"""
    st = torch.load(state_path, map_location="cpu", weights_only=True)
    if st.get("format") not in (*LEARNER_FORMATS, SLIM_FORMAT):
        raise ValueError(f"{state_path}: not an e2e learner or slim state")
    cfg = st["net"]["cfg"]
    net = E2ENet(NetConfig.from_dict(cfg["net"]))
    decay = variant_decay(variant)
    if decay is None:
        net.load_state_dict(st["net"]["state_dict"])
    else:
        ema = st.get("ema")
        key = A.Ema.key(decay)
        if not ema or key not in ema["shadows"]:
            raise ValueError(f"{state_path}: no EMA {key}")
        net.load_state_dict({k: v.float() for k, v in ema["shadows"][key].items()})
    net.prior_sha256 = cfg.get("prior_sha256")
    check_prior(net, f"{state_path} {variant}")
    stamps = {
        **cfg.get("stamps", {}),
        "variant": variant,
        "from_state": os.path.basename(state_path),
    }
    return save_checkpoint(
        out,
        net,
        schema_sha256=cfg["schema_sha256"],
        vocab_sha256=cfg["vocab_sha256"],
        stamps=stamps,
    )


def rank_main(
    rank: int,
    world: int,
    device: str,
    store: str,
    cfg: SimpleNamespace,
    init_path: str,
    inq: Any,
    outq: Any,
) -> None:
    """子进程更新 rank 的入口：处理 ``("update", job)``、``("save", job)`` 或 ``("stop",)``。

    该进程忽略 SIGINT 和 SIGTERM：发送到整个进程组的信号（如 Ctrl-C、`timeout`）
    由 learner 接收，learner 完成当前在途更新并让 rank 0 保存状态后，再通知各 rank 停止。
    若所属 learner 异常退出，rank 会自动退出。
    """
    import faulthandler

    faulthandler.enable()
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    parent = os.getppid()
    dist = None
    try:
        torch.set_num_threads(max(1, int(cfg.rank_threads)))
        if device.startswith("cuda") and os.environ.get("STS2_TF32") == "1":
            torch.set_float32_matmul_precision("high")
        cuda_sync = OC.configure_cuda_sync(device)
        if cuda_sync:
            print(f"[e2e] rank {rank} cuda_sync: {cuda_sync}", flush=True)
        if world > 1:
            import torch.distributed as dist

            backend = "nccl" if device.startswith("cuda") else "gloo"
            if device.startswith("cuda"):
                torch.cuda.set_device(torch.device(device))
            dist.init_process_group(
                backend, init_method=f"file://{store}", rank=rank, world_size=world
            )
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        r = Rank(rank, world, device, cfg, init)
        del init
        outq.put(("ready", rank, None))
        while True:
            try:
                msg = inq.get(timeout=5.0)
            except queue.Empty:
                if os.getppid() != parent:  # learner 未发送 stop 即已退出
                    break
                continue
            if msg[0] == "stop":
                break
            kind, job = msg
            if kind == "update":
                res = r.update(job)
                if rank == 0:
                    outq.put(("done", rank, res))
            elif kind == "save" and rank == 0:
                outq.put(("saved", rank, r.save(job)))
    except BaseException:
        outq.put(("error", rank, traceback.format_exc()))
        raise
    finally:
        if dist is not None and dist.is_initialized():
            dist.destroy_process_group()
