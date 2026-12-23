"""端到端（e2e）完整战役 Learner（plan §6-§8）：为 worker 提供推理服务、切分迭代并执行更新。

    PYTHONPATH=python python -u -m ppo.e2e.learner train --save-dir DIR \\
        --sampler-seed-offset N [--resume PATH] [lane args]

命令行参数、save-dir 目录下的文件、触发周期、退出码和日志行均遵循
`ppo.e2e.ops_contract`（WP7）；所有状态读写均通过 `ppo.e2e.ckpt` 进行。

**推理服务（S0）。** Learner 进程独占推理设备。每一轮（round）它从所有就绪的
worker（`actors.py`）收集每个环境槽位的一条已存储决策：每个 worker 提供一个
`contracts` 行批次，合并为一个 `rowstore.Chunk`。它在单个批次中运行 student
（在 `net.to_batch` 上调用 `E2ENet.forward`：计算动作时的 logits 和 value），
并在 teacher 启用期间一并运行 teacher（`teachers.py`：combat teacher 从行中读取
其 S_ctx tokens，X-C），为每行采样一个合并动作类别并将类别发回 worker。每行的
actor 按 teacher 决策单元（战斗行以一场战斗为单位，OOC 行以一个 Act 为单位）
以概率 β_act（plan §7）抽取一次，依据 segment 与单元的哈希值确定，因此重放时
抽取结果一致。每行均保留其行为策略 log-prob、actor、value、teacher 类别概率以及
执行动作时的网络版本（已加载的更新次数）。每行的 reward 随该 segment 的下一行
（或 segment 结束事件）到达。

**迭代切分（Iterations）**（plan §6，WP4a 的 `ppo.e2e.algo` 协议）。每收集
`iter_decisions` 条新决策后，Learner 切分出 *fresh* 表：包含所有已结束 segment
的全部行（最后一行标记 `done`；practice segment 仅含 value 的结束行是一条同时
置位 `done` 的 `bootstrap` 行），以及每个本迭代有新行入库的未结束 segment 中
已知 reward 的所有行加上最新一行作为 bootstrap 行（该最新行会在下一迭代再次作为
普通行入库）。本迭代未产生新行的 segment 不参与本次切分，因此其 held 行保持休眠。
发生错误的 segment 会被丢弃（其 held 行通过 `HoldBack.drop` 清除），resume 丢失
的 segment 亦然（见下文“状态”）。Learner 本地的 `AlgoState` 副本（每次更新后来自
rank 0）会将 held run 行拼接在前面；拼接后的整张表作为一个行批次存入单个
`SharedMemory` 块（`rowstore`）并发送给各个 rank 执行更新（`update.py`）。切分
逻辑全部内联决定；而将各行输入拷贝进共享内存块（`pack_rows`、`rowstore.gather_to_shm`：
运行中段每张表约 5 GB）则在后台线程中与推理服务并发执行（`async_pack`，S1-cut），
拷贝完成后再提交更新，因此每次更新收到的行不依赖线程调度。已发出的行随后指向该
共享内存块（`rowstore.ShmChunk`；未结束 segment 的最新行仍留在其所属 round 中，
以便下次随其再次发出），从而释放其原推理 round 和上一个 held 块。rank 0 在更新
结束时会把 hold-back 保留的行从该块拷贝到独立块中（`update.py` 第 6 步）；更新
返回后，Learner 映射该独立块并将 held 行指向其中（`_land_held`，并与新的 hold-back
核对），从而仅维持这些 held 行本身存活，且推理服务循环无需拷贝任何行。本次更新的
大块则随切分的其余行一同释放。Learner 在更新期间继续用当前策略采集数据，并在两次
推理批次之间切换为新权重；同一时刻最多有一个更新在途（`sync_updates` 会等待每次
更新完成，用于确定性测试）。

**热启动（Warm start）**（plan §7）由 WP4a 的 `schedules` 控制：V-warm、U0
（teacher 以概率 β_act 执行动作；对所有参与训练的行施加 KS）、U1（λ_KS 在 500M
前线性退火至 0）、U2。没有 teacher 的决策类型（药水交换）其 λ_KS = 0。学习检查
（`--mode learning_check`）不使用 teacher；其判定结果文件通过 `--lc-verdict`
传入战役训练，用于启动 λ_KS 退火（pass）或将 λ_KS 锁定为 1（fail）。若通过后的
复检失败（K2，重启），则不改变退火进度（`Clocks.hold_ks`）并触发 OPERATOR 级别的
`LC_RECHECK_FAIL` 告警。

**状态保存（States）**（plan §8，ops contract 第 3 条）。rank 0 在更新完成后通过
save 任务写出各类状态：每 `state_every` 条决策写一次 `state.pt`，每 `full_every`
写一次滚动完整状态（保留最新的 `full_keep` 份），在每个 `pin_every` 里程碑、每个
K-gate、收到 `PIN_REQUEST` 以及结束时写一份 pinned 状态，每 `slim_every` 写一次
精简状态（原始权重及所有 EMA）。完整状态包含网络、优化器、EMA、`AlgoState`
（时钟、KL 系数、熵门控、advantage 统计矩及 hold-back 队列）和 Learner 计数器。
由于未结束的 segment 会随旧 worker 一起丢失，丢失的 run 不会再产生新行，其 held
行会在后续每张表中一直休眠（既不老化也不训练）：因此 resume 会在各 rank 加载状态前
将其丢弃（`HoldBack.resume`），并计入首次迭代的 `assembly.held_lost`。故状态文件
不包含 held 行的输入数据（`held` 为 None；但若加载旧格式包含该字段的状态，resume
仍会校验其输入）。（`lost_uids` 通过任务的 `drop_uids` 在下次更新时同时在 Learner
和各 rank 上丢弃指定 run。）动作采样器的随机数生成器在每次采集开始时都会按
`(seed, sampler seed offset, iteration)` 重新设种，从而保证 resume 绝不会重放第 0
轮迭代的采样结果（#1081 中 learner.py:172-180 的 bug）。

**停止条件（Stops）**（第 5-7 条）。收到 `DONE` 或 SIGTERM/SIGINT：等待在途更新
完成，写出 `state.pt`，以退出码 0 退出。耗尽预算（budget）：写出 `state.pt`、
最终 pin 及原因为 `budget` 的 `DONE`，以退出码 0 退出。出现非有限（non-finite）
更新：不保存任何状态，写出 `NAN.json`，以退出码 86 退出。出现 wheel 或源码不匹配
（来自 worker 消息或 segment 结束记录的 stamps；在批次训练前捕获）、lr 偏离闭式解
或触发 F9 不变量告警：写出 `ALARM_<name>`，以退出码 87 退出。

行结构遵循 `ppo.e2e.contracts`（SCHEMA.md section 9）。发出的行批次携带算法标志
（`algo.join`，自 SCHEMA.md 9.1 revision 2 起）：切分边界行标记 `bootstrap`，
practice segment 的结束行同时标记 `bootstrap` 与 `done`；普通终止行仅标记 `done`。
stamps（section 10）包含 `contracts.schema_sha256()`、内容 ID 表的 `vocab_sha256`、
加载 combat teacher 时的 `teacher_stamp` 以及行中包含的填充事件 `--filled`；resume
时还会以 `restart=True` 运行 `contracts.check_stamps`。`cfg.json` 另附加各 teacher
自身的 `stamps()`。

评测（Evals，第 8 条）：Learner 认领队列中的每个评测请求，并运行 `ppo.e2e.eval_runner`
（`eval_cmd`），由其导出所请求 pinned 状态的对应变体，结合 WP6 的 `ppo.e2e.evaluate`
与 WP4b 的 `make_student` 进行对局，并将 `wins` 和 `runs` 写入 `evals/done/<id>.json`。

临时替代（直至对应包落地）：推理服务路径（此处为 S0；WP5b 的 S1b 将通过热切换替换之）。
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
import os
import queue
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context, shared_memory
from multiprocessing.connection import wait
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import numpy as np
import torch

from . import actors, ckpt
from . import algo as A
from . import contracts as C
from . import ops_contract as OC
from . import schedules as S
from .actors import M as MC
from .net import (
    E2ENet,
    NetConfig,
    current_vocab_sha256,
    load_checkpoint,
    net_from_state,
    net_state,
    to_batch,
    to_packed,
)
from .roundshm import RoundMaps, is_ref
from .rowstore import (
    ROW_OF,
    Chunk,
    RowRefs,
    ShmChunk,
    batch_from_shm,
    concat,
    drain_closes,
    gather_to_shm,
    place_to_shm,
    pool_close,
    pool_open,
    row_chars,
    take,
)
from .rowstore import dense as dense_batch
from .rowstore import sweep as rowstore_sweep
from .update import Rank, check_distill_cfg, load_distill_rare, rank_main

#: 行布局的校验摘要（`contracts.schema_sha256()`）。
SCHEMA_SHA256 = C.schema_sha256()
STATE_FORMAT = "ppo.e2e.learner/3"
#: 已通过学习检查后复检失败时的告警名（`Clocks.hold_ks` 返回 False；WP4a 评审修复）。
#: `ops_contract.ALARMS` 中对应条目决定了告警文件的严重级别（OPERATOR）及责任人。
LC_RECHECK_FAIL = "LC_RECHECK_FAIL"
#: run teacher 未覆盖的决策类型（λ_KS = 0，plan §7）：run 网络在规则侧解决满药水栏的
#: 药水交换，从未对其打分。
RUN_TEACHERLESS = frozenset({C.DT["POTION_SWAP"]})
#: 按 `contracts.DT` id 索引的决策类型名称。
DTYPE_NAMES = tuple(d.name for d in C.DECISION_TYPES)
FIGHT_CAPS = frozenset({"turns", "fight_decisions"})
RUN_CAPS = frozenset({"run_decisions", "steps"})


def _f9_hung(e: Mapping[str, Any]) -> bool:
    """判断一个已结束的 segment 是否属于不触发停机的 F9 命中（PREREG Amendment 9）：
    它死循环触及环境的步数上限（`OC.F9_HANG_CAP`），因此以 `capped` 结束且未计入胜场。
    卡死属于需从 `ops/f9_hits.jsonl` 复现的引擎 bug，而非策略可获利的漏洞利用；
    以其他任何方式结束的 segment 若触发 F9 命中，仍会停止当前 lane。"""
    return (
        int(e.get("f9_violations", 0)) > 0
        and e.get("outcome") == "capped"
        and e.get("cap") == OC.F9_HANG_CAP
    )


def lc_combat_ev(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """统计学习检查中各 stats 行的战斗 value EV（GH #1153）。

    取携带有效 combat EV 的后半段行（至少最后 5 行）的中位数。由于解释方差下界无界，
    单个炸掉的 batch 曾把旧的 last-5 均值拉低到门槛以下，误判正常学习的运行；使用中位数
    则需半数窗口都异常才会触发。`last5_mean`（旧统计量）仅作上报，不作为门控条件。"""
    evs = [(r.get("value_ev") or {}).get("combat") for r in rows]
    evs = [float(x) for x in evs if isinstance(x, (int, float)) and math.isfinite(x)]
    tail = evs[-max(5, len(evs) // 2) :]
    return {
        "median": float(np.median(tail)) if tail else math.nan,
        "rows": len(tail),
        "last5_mean": float(np.mean(evs[-5:])) if evs else math.nan,
    }


class UsageError(RuntimeError):
    """Learner 拒绝启动（ops contract 退出码 2）。"""


class NanStop(RuntimeError):
    """检测到非有限（non-finite）更新（退出码 86）：此后不保存任何状态。"""


class GuardStop(RuntimeError):
    """安全守卫（guard）拒绝继续运行（退出码 87）；`name` 为告警名称。"""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"ALARM_{name}: {reason[:2000]}")
        self.name = name


def vocab_sha256() -> str:
    """内容 ID 表的 sha256（`ppo.e2e.vocab`），即各行使用的 ID 空间。"""
    return current_vocab_sha256()


@dataclass
class Cfg:
    save_dir: str
    mode: str = "train"  # "train" | "learning_check"
    seed: int = 0
    sampler_seed_offset: int = 0
    resume: str = ""  # 要恢复的完整状态路径（"" = 从头开始）
    # Trainer run 种子（plan §3.1 "Other seeds"，PREREG P1）：完整战役 lane（mode 为 train 且无
    # max_iters）从 panels.STUDENT_TRAINER_SEEDS（1e9）抽取，其余所有 lane（烟测、
    # learning_check、B-T0）从 THROWAWAY_TRAINER_SEEDS（1.3e9）抽取。0 表示该号段起点；
    # 若任一 run 种子超出所属 lane 号段，则拒绝启动。
    run_seed_base: int = 0
    practice: bool = True
    # 覆盖 practice 调度配置（`practice.check_practice_mix`）：{"share": 槽位占比,
    # "boss": practice 起始局中 boss 占比, "boss_mix" / "elite_mix": 各 cell 权重,
    # "characters": 由哪些角色的 run 供给队列}；{} 表示使用默认调度。任意重启均可修改
    # 该项（它仅影响 segment 选取）。
    practice_mix: dict[str, Any] = field(default_factory=dict)
    # F9（FIDELITY.md）：环境检查器容忍的 `invariants.KNOWN_ISSUES` 键列表
    # （例如 G1 在存在引擎故障 E1 时传入 ["crossbow_hand_cap"]）；[] 表示严格模式。
    f9_tolerate: list[str] = field(default_factory=list)
    # 行中包含的填充事件（`contracts.FILL_EVENTS`）：对应 stamps 中的 `filled`
    # （SCHEMA.md 10）。新初始化的网络会启用这些预留输入位；resume 允许追加新事件
    # （恒等规则：checkpoint 中的零权重保持不变），但绝不允许删减。
    filled: list[str] = field(default_factory=list)
    # 当前战役的角色：即本进程游玩的角色（`factory.CHARACTER`，来自 `STS2_E2E_CHARACTER`，
    # 会由 worker 继承）。记录于此以标明该次运行训练的角色；与进程环境不符时拒绝启动。
    # 除 Ironclad 外的任意角色均需在 `filled` 中声明 "chars"（GH #1373）。Ironclad 也可
    # 声明该项：其行数据随之包含 orbs 与 Doom（Learner 会为 worker 设置 `STS2_E2E_CHARS`）。
    character: str = "Ironclad"
    # 全角色混训 lane（GH #1197，JSON 格式的 `mix.MixCfg`：characters, settle_end,
    # ramp_end, target_new）：每局新 run 的角色由其 seed 与决策时钟决定
    # （`mix.draw_character`）。需在 `filled` 中声明 "chars"；此时跳过 `character` 及
    # 进程角色一致性检查。{} 表示单角色模式（同原先行为）。状态文件会保存该配置：
    # resume 时传入空字典保留已保存的 mix，传入非空字典则替换之（与 `sched` 规则一致）。
    mix: dict[str, Any] = field(default_factory=dict)
    # 强制卡组包含（GH #1541，JSON 格式的 `forced.ForcedCfg`：p, cards）：按比例 p
    # 让完整 run 开局携带一张该角色从未抓取过的卡牌（默认取 `forced_cards.toml` 中的列表，
    # 除非由 `cards` 覆盖）。{} 表示关闭。保存规则同 `mix`：resume 时空字典保留原配置，
    # 非空字典替换之。
    forced: dict[str, Any] = field(default_factory=dict)
    # 人类玩家开局（JSON 格式的 `human.HumanCfg`：p, bank）：按比例 p 让完整 run 从
    # 真实玩家语料库（`python -m ppo.e2e.human build`）中的中局状态（牌组、遗物、药水、
    # 血量、金币）开始。{} 表示关闭。保存规则同 `forced`。
    human: dict[str, Any] = field(default_factory=dict)
    # 动作日志（plan §3.2）：worker 会将 boss-2、capped、error segment 以及 2% 的 run
    # 保存在 <save_dir>/actions 下（`actionlog.LogSink`，总量上限 10 GB）。
    action_logs: bool = True
    # worker 使用 Rust 训练环境（`rsenv.RsE2EEnv`：环境主循环、状态记账与 tokenizer
    # 均在 Rust 中实现，与 `env.E2EEnv` 逐步等价）。需关闭 run teacher：后者的特征
    # 依赖 Python 环境的 `run_obs`。
    rust_env: bool = False
    # 根据 `filled` 校验每次启动后的首张表（`fillcheck.check`，若结论未定则重复检查）；
    # 若不匹配则在训练前触发 FILL_MISMATCH 并以退出码 87 退出。仅对测试用的脚本化
    # rollout 源关闭（其行数据非真实环境产出）。
    fill_check: bool = True
    # 进程与设备分配（L1：GPU0 负责推理服务，GPU1-3 负责更新）。
    workers: int = 32
    n_envs: int = 32
    infer_device: str = "cuda:0"
    update_devices: str = "cuda:1,cuda:2,cuda:3"
    bf16: bool = True
    # 推理侧与更新侧各自精度："fp32"、"bf16" 或 "fp16"（"" 表示沿用 `bf16` 设置）。
    # fp16 面向 Ampere 之前的 GPU（有 fp16 tensor core 但无原生 bf16）；fp16 更新
    # 会启用动态 loss scaling（`update.Rank`）。无论哪种精度，checkpoint 均以 fp32
    # 保存，因此状态可在任意精度的主机间迁移。
    serve_amp: str = ""
    update_amp: str = ""
    rank_threads: int = 2
    learner_threads: int = (
        0  # >0: cap Learner main process torch.set_num_threads (avoids worker CPU contention)
    )
    sync_rounds: bool = False  # 每轮按 worker 顺序等待所有 worker 就绪
    sync_updates: bool = False  # 每次更新完成后再采集下一批次
    # 在后台线程中接收 worker 消息（`ProcessSource` 的 `reader`），使管道读取与推理
    # 服务循环的工作重叠。本轮具体服务哪些行本身就取决于时序。
    pipe_reader: bool = True
    # 推理服务分组：student 与 combat teacher 将每轮拆成该数量的前向计算，各行按
    # token 数量排序，每组各自 pad 到自身长度。1 表示单个 padded batch，数值与 S0
    # 按位一致。增多分组可省设备算力，但会增加每组前向的宿主开销并因浮点舍入改变
    # logits：在设备瓶颈主机上划算（笔记本上 4 组比 1 组快 1.65x），但在宿主瓶颈的
    # a4000 上反而得不偿失（S1-lean，#1097）。
    serve_groups: int = 1
    # 无 padding 推理服务（#1097 S1-pad）：student 走 `net.to_packed` 与
    # `E2ENet.forward_packed`，combat teacher 走 `CombatTeacher.packed`。各行首尾相接
    # （bf16 下使用 flash varlen attention），不计算任何填充 token、PRIV 槽位或选项；
    # 每个模型仅需一次前向，因此 `serve_groups` 不再起作用。关闭时走 padded 路径，
    # 数值与 S1 按位一致；开启时在浮点舍入误差内等价。
    packed_serve: bool = False
    # 编译 packed student 前向（`torch.compile(dynamic=True)`，#1550；仅 CUDA 且开启
    # `packed_serve` 时生效）。a4000 lane 的推理服务受限于宿主端：减少 kernel 启动次数
    # 使单迭代前向耗时从 ~47 s 降至 ~40 s。其 bf16 舍入与更新侧 eager 路径的偏差略大于
    # eager 推理：lr 为 0 时，重要性采样比值的 p01/p99 从 0.986/1.014 放宽至 0.975/1.025
    # （相比之下，三分之一基础 lr 下的真实策略变化范围为 0.87/1.10）。
    compile_serve: bool = True
    # 推理服务仅计算策略 logits（跳过 PRIV token embedding 与 ValueModule，v_behav 写 0）：
    # 当 `prepass_reuse=False` 且 `adv_diag=False` 时 `v_behav` 不参与任何更新计算，
    # 开启后可省去推理服务与更新争抢单卡 GPU 时的 Value 前向开销。
    serve_policy_only: bool = False
    # 覆盖循环深度网络（n_core > 0）的训练/评估思考轮数；<= 0 表示沿用 checkpoint 默认值。
    train_loops_min: int = 0
    train_loops_max: int = 0
    eval_loops: int = 0
    # worker 通过复用的共享内存块而非管道发送每轮行数据（#1550，`roundshm`）：
    # Learner 的 reader 线程不再需要在 GIL 下拼接和反序列化每条 ~0.6 MB 的消息。
    shm_rounds: bool = True
    # 当本轮无 teacher 打分时，先将前向计算与动作采样入队，再执行本轮记账，
    # 设备计算完成后立即回复 worker，随后再回填本轮的动作时字段（`collect`）。
    serve_overlap: bool = True
    # 推理微批合包（Plan A.2）：异步采集时至少等待 `serve_min_workers` 个 worker 就绪
    # （最长等待 `serve_coalesce_ms` 毫秒，防止慢 worker 拖尾），将碎小推理批合并成
    # 大批送 GPU，显著降低 kernel 启动与 D2H 同步次数；默认 (1, 0.0) 保持原行为。
    serve_min_workers: int = 1
    serve_coalesce_ms: float = 0.0
    # worker 以紧凑行布局发送行数据（#1550，`contracts.compact_rows`：仅保留每个 token
    # 的有效列），Learner 也以紧凑格式存储、发往各 rank 及 hold-back：内存占用约为
    # 稠密行格式的十分之一（1,048,576 条决策的表从 40 GB 降至 ~4 GB，且同时存在采集表
    # 与训练表两份）。推理服务与更新前向直接上传紧凑数组，并在设备上构建稠密 token 矩阵
    # （`net.dense_tokens`），计算结果完全一致。
    compact_rows: bool = True
    # 更新落地后的行共享内存块不解除映射，而是复用给下一次切分（#1550，`rowstore._Pool`）：
    # 其物理页已分配就绪，拷贝时无需重新分配或清零。两次更新之间会在 /dev/shm 中保留
    # 一个以当前 Learner 命名的块（`rowstore.sweep` 会清理已死亡 Learner 遗留的块）。
    recycle_blocks: bool = True
    # 关闭自动循环垃圾回收，改为在每次迭代切分移交后手动执行一次（#1550）。推理服务
    # 循环同时持有 ~1M+ 行对象，自动 GC 每迭代会在推理主线程触发 5-6 次全量扫描
    # （每次 ~1.6 s，总计 8-12 s）。每迭代手动回收一次能释放相同的垃圾，最多延迟一轮。
    manual_gc: bool = True
    # `manual_gc` 每隔多少次迭代执行一次全量回收。全量回收会遍历当轮的百万条已存储行，
    # 而在实际 lane 中通常一无所获（每条 stats 行的 `gc_found` 均为 0），却会阻塞推理
    # 循环 1.2 s（#1550）。其间产生的引用循环会等待此次回收；行数据本身则在其 chunk
    # 释放时通过引用计数即时回收。
    gc_every: int = 16
    # 切分优化（S1-cut，#1097）：在后台线程中将待发送行的输入拷贝进更新行块，同时主线程
    # 继续推理服务，拷贝完成后提交更新。切分内容（行集合、标志位、join 结果、迭代标记）
    # 仍在同一位置内联决定，因此每次更新拿到的数据完全相同，仅拷贝及更新启动时机延后。
    # 设为 False 时内联拷贝（S0 时序）。
    async_pack: bool = True
    # 上述拷贝的线程数（`rowstore.gather_to_shm`，按 chunk 切分；任意线程数产出字节完全一致）。
    # 在 a4000 上拷贝 4.6 GB 表：1 线程 4.6 s，2 线程 2.7 s，4 线程 2.0 s；运行期间
    # 每增加一个线程使推理服务变慢约 ~1%（笔记本实测）。
    pack_threads: int = 2
    # 更新行块按原样依次放置本次切分涉及的 chunk（各推理 round），并附带一张表行号到
    # 块内行号的映射表（`rowstore.place_to_shm`），而不再按表顺序重排拷贝
    # （`gather_to_shm`）。由于表按 segment 排序，单个 round 的行在表中高度分散，按表顺序
    # 拷贝需要数万次细粒度索引 gather，会反复与推理循环争抢 GIL：紧凑行下 8 线程拷贝
    # 一张 lane 表需 8.5 s，并使采集多花 3 s（#1550）。直接放置则对每个字段仅做一次
    # concatenate，各 rank 通过映射表读取完全相同的行。
    place_rows: bool = True
    # 网络结构覆盖项（`NetConfig`；{} 表示 plan §5 的 6 x 256）及其初始化权重。
    net: dict[str, Any] = field(default_factory=dict)
    init: str = ""  # WP4b checkpoint 路径（"" = 按 `seed` 随机初始化）
    # Teachers（plan §7）：预设组合名（"R2"、"R3m"）或显式指定 checkpoint 路径。
    teacher_pair: str = ""
    combat_teacher: str = ""
    run_teacher: str = ""
    # SCHEMA.md open question 15 的回退开关：让 run teacher（及 worker 为其提取的特征）
    # 读取 `contracts.honest_obs` 而非原始 obs。关闭时对应 R2/R3 评测时的输入；开启前
    # 须先重新评估 teacher。
    run_teacher_honest: bool = False
    # 批次与超参设置（plan §6）。
    iter_decisions: int = 131_072
    epochs: int = 2
    minibatch: int = 8192
    strata_per_mb: int = 24
    probe_strata: int = 24
    fwd_chunk: int = 2048
    # 更新 pre-pass 使用 packed（无 padding）前向，按 `fwd_chunk` 行分块，并在 CUDA 上
    # 编译（#1550）：使 lane 的更新阶段耗时从 20 s 降至 11 s。其 value 与 log pi_prox
    # 与 padded 前向仅存在浮点舍入差异，与 packed 推理同理。
    packed_prepass: bool = True
    # 单个 rank 在一步更新中的多个 strata 合并为一次 packed 前向，而非每个 stratum 单独
    # 跑一次 padded 前向（#1550，`update.Rank._update`）：空闲 GPU 上处理 340 行从 25 ms
    # 降至 17 ms。梯度在浮点舍入误差内一致。
    packed_update: bool = True
    # 编译 packed 更新前向/反向（`torch.compile(dynamic=True)`，仅 CUDA 且开启 `packed_update`
    # 时生效）：融合 RMSNorm、QK-Norm、G1 门控与 SwiGLU 等逐元素算子，缓解显存带宽瓶颈。
    compile_update: bool = False
    # 单次 packed 更新前向的最大行数：每个 rank 单步负责的行会近似均分为不超过该上限的
    # 若干块。3 rank 的 lane 每步每卡约 ~2,730 行；单 rank 时整步 8,192 行无法一次塞进
    # 24 GB 显存。
    update_chunk: int = 3072
    # Gigaflow 的 advantage 过滤（GH #1538，`algo.adv_filter_keep`）：原始 |advantage|
    # 低于运行最大值 `adv_filter_frac` 倍的行退出更新。
    # "pi"：保留其 value loss，仅去掉策略相关项（PPO、熵奖励）。
    # "pi+v"：直接移出 minibatch，从而缩小梯度回传计算量（minibatch 大小不变，每迭代
    # 步数减少）。无论哪种模式，pre-pass、advantage 统计矩、KL probe 和 hold-back
    # 仍会看到全部行。
    adv_filter: str = "off"
    adv_filter_frac: float = 0.01
    # 按决策类型将丢弃行的熵系数补偿给保留行（乘以 策略总行数 / 保留策略行数，
    # 上限为 `adv_filter_beta_cap`）。
    adv_filter_beta_rescale: bool = False
    # 上述重缩放的最大倍率（GH #1538：战斗行约 2.0 倍曾将 allchar-main 的战斗熵提升
    # 15%；1.0 表示不缩放）。
    adv_filter_beta_cap: float = 4.0
    # pre-pass 直接复用推理网络写入的本迭代行 value 与 log pi_prox（`v_behav`、
    # `logp_behav`），跳过前向重算（GH #1550 的最后一条优化线索）。跨轮保留的 run 行、
    # teacher 执行动作的行以及 KL probe 的 strata 仍执行前向；开启该标志时，KL probe
    # strata 也兼作熵估计样本。由于推理网络滞后一次更新（`staleness_fresh_mean`），
    # advantage 来自略旧一版的 critic，PPO 比值相对行为策略计算（这些行上 IS 权重为 1）。
    prepass_reuse: bool = False
    # 仅用于统计诊断：记录各候选过滤阈值下的训练行占比，以及复用 pre-pass 对 value
    # 和 advantage 的偏移幅度（`adv_diag`）。
    adv_diag: bool = False
    hold_iters: int = A.HOLD_ITERS
    lam_c: float = A.LAM_C
    lam_r: float = A.LAM_R
    clip: float = 0.2
    is_cap: float = 2.0
    dual_clip: float = 3.0
    vf_coef: float = 0.5
    # run（非战斗）行的 value loss 系数；负值表示沿用 `vf_coef`
    # （`algo.LossCfg.vf_coef_run`）。
    vf_coef_run: float = -1.0
    # run（非战斗）行的 PPO policy loss 权重；1.0 表示与战斗行等权
    # （`algo.LossCfg.ooc_pi_weight`）。
    ooc_pi_weight: float = 1.0
    # 同种子分组（RLOO/GRPO 控制变量，默认 1 = 关闭）：每 worker 将同一 run seed
    # 连续分发给 `seed_group` 个槽位，HoldBack 等待兄弟对局收齐后，从局外策略 advantage
    # 扣除留一法种子运气残差；`seed_group_alpha < 0` 时按批次最优 Cov/Var 自适应估计。
    seed_group: int = 1
    seed_group_alpha: float = -1.0
    # 局外稠密辅助头权重（0 = 关闭）：训练期外挂在 `ValueModule` 归一化隐藏态上的零初始化
    # 线性头（预测 final_floor/48、reach_a2、reach_a3），不改动 E2ENet 权重结构。
    run_aux_coef: float = 0.0
    # 辅助头目标模式："legacy"（floor/48, act>=2, act>=3）或 "a3"（bosses/4, reached_boss2, won）。
    run_aux_mode: str = "legacy"
    # 轻量 OOC PPG 阶段（0 = 关闭）：每隔 `ppg_every` 轮在局外行上额外执行 `ppg_epochs`
    # 轮 Critic + Aux + KL 锚定更新（`ppg_beta_clone`），提升 `ev_run` 且开销 < 2%。
    ppg_every: int = 0
    ppg_epochs: int = 2
    ppg_beta_clone: float = 1.0
    ppg_lr_scale: float = 0.5
    ppg_minibatch: int = 8192
    # PPG 阶段混入的战斗锚定行数（仅施加 KL 锚定，防止共享 trunk 更新导致战斗策略漂移；0 = 关闭）。
    ppg_combat_anchor: int = 12288
    grad_clip: float = 1.0
    weight_decay: float = 1e-4
    adv_decay: float = 5e-4
    ema_decays: list[float] = field(default_factory=lambda: [0.996, 0.999])
    # `ScheduleCfg` 覆盖项（lr、热启动、KL 与熵常数、总预算）。
    # resume 时空字典保留已保存的调度配置，非空字典则替换之。
    sched: dict[str, Any] = field(default_factory=dict)
    max_iters: int = 0  # 累计达到该迭代次数后停止（0 = 按 budget 运行）
    max_wall_s: float = 0.0  # 0 = 无墙钟时间限制（learning_check 会启用）
    # 以决策数计的持久化周期（ops contract 第 3 条）。
    state_every: int = OC.STATE_EVERY
    full_every: int = OC.FULL_EVERY
    full_keep: int = OC.FULL_KEEP
    pin_every: int = OC.PIN_EVERY
    slim_every: int = OC.SLIM_EVERY
    k_gates: list[list[Any]] = field(
        default_factory=lambda: [[g.name.lower(), g.at_decisions] for g in OC.K_GATES]
    )
    # 认领评测请求后以 nice 10 启动的评测命令："builtin" 表示调用 `ppo.e2e.eval_runner`
    # （用 WP6 的 evaluate 评测请求所指状态与变体的 WP4b student）并附加 `eval_args`；
    # "" 表示不执行而保留请求在队列中；其他字符串则作为命令模板，支持占位符
    # {request} {state} {variant} {panel} {n} {seed_start} {max_procs} {out}。
    # 若命令写出 {out}/result.json，其字段（`wins`、`runs` 等）会合并写入 evals/done/<id>.json。
    eval_cmd: str = "builtin"
    eval_args: str = ""
    heartbeat_s: float = 30.0
    throughput_s: float = OC.THROUGHPUT_EVERY_S
    # 学习检查参数（plan §7）：窗口大小按 `lc_window` 缩放。
    lc_window: int = 10_000
    lc_margin: float = 1.0
    lc_ev: float = 0.1
    lc_verdict: str = ""  # 要应用的 learning_check.json 路径：pass -> 启动退火，fail -> 锁定 λ_KS

    def __post_init__(self) -> None:
        for k in ("serve_amp", "update_amp"):
            if getattr(self, k) not in ("", "fp32", "bf16", "fp16"):
                raise ValueError(f"{k} {getattr(self, k)!r}")
        if self.mode not in ("train", "learning_check"):
            raise ValueError(f"mode {self.mode!r}")
        if self.mode == "learning_check":
            self.teacher_pair = self.combat_teacher = self.run_teacher = ""
            self.init = ""
        world = len([d for d in self.update_devices.split(",") if d])
        if world < 1 or self.strata_per_mb % world:
            raise ValueError(f"strata_per_mb {self.strata_per_mb} must split over {world} ranks")

    def schedule(self) -> S.ScheduleCfg:
        return S.ScheduleCfg.from_dict({**S.DEFAULT.to_dict(), **self.sched})


class Round(Chunk):
    """单轮推理服务的 chunk 及其各行共享的元信息：worker 发来的 `meta` 块
    （`actors.META_COLS`，每行一条）、采集批次 `it` 以及服务本轮的策略版本号
    `version`。`k` 为 round 编号。

    每条已存储行仅由其 `ref` 标识，Learner 不为单行创建 Python 对象（#1550：
    单次 lane 迭代会存储约一百万行）。`_store` 将一轮的行依次编号为 `ref0`、
    `ref0 + 1`、... 并记录 `r_prev`（每行为其所属 segment 前一行带来的 reward）；
    其余信息存于该轮的 `meta` 块与行批次中（`_serve` 将动作时字段写回批次）。
    `Learner.rounds` 用于按 ref 定位所属 round（`_locate`），切分阶段则整列读取。"""

    __slots__ = ("it", "k", "meta", "r_prev", "ref0", "version")

    def __init__(
        self, rb: Mapping[str, np.ndarray], meta: np.ndarray, it: int, version: int, k: int
    ) -> None:
        super().__init__(rb)
        self.meta, self.it, self.version, self.k = meta, it, version, k
        self.ref0 = -1
        self.r_prev = np.zeros(0, np.float64)


class Held:
    """held 行的输入索引：编号 `refs[j]` 对应 `chunk` 中的第 `at[j]` 行
    （来自 rank 0 对某次更新 held 行的拷贝块，或来自已保存状态）。"""

    __slots__ = ("at", "chunk", "refs")

    def __init__(
        self, chunk: Chunk | None = None, refs: Any = (), at: np.ndarray | None = None
    ) -> None:
        self.chunk = chunk
        self.refs = np.asarray(refs, np.int64)
        self.at = np.arange(len(self.refs), dtype=np.int64) if at is None else at

    def __len__(self) -> int:
        return len(self.refs)


#: `ProcessUpdater.stop` 发送给 reader 线程的消息结束哨兵。
_END = "_end"


def _drop_held(res: Any) -> None:
    """unlink 某次更新结果所指的 held 行共享内存块（`update.Rank._pack_held`），
    用于不会再有 Learner 去映射它的场景（例如停机时刚返回的在途更新）。"""
    held = res.get("held") if isinstance(res, dict) else None
    if held is not None:
        with contextlib.suppress(FileNotFoundError):
            shared_memory.SharedMemory(name=held["shm"], track=False).unlink()


def _map_held(held: Mapping[str, Any] | None) -> ShmChunk | None:
    """将 rank 0 产出的本次更新 held 行块（`update.Rank._pack_held`）映射到本进程。
    映射后立即 unlink 其名称：该块将在其中最后一行释放时自动销毁。"""
    if held is None:
        return None
    shm = shared_memory.SharedMemory(name=held["shm"], track=False)
    shm.unlink()
    try:
        return ShmChunk(shm, held["layout"])
    except BaseException:
        shm.close()
        raise


class Seg:
    """一个 segment（完整 run 或 practice segment），保存尚未作为普通行发出的行。"""

    __slots__ = (
        "actor",
        "boot_end",
        "cell",
        "ended",
        "error",
        "it",
        "kind",
        "last_boot",
        "next_t",
        "r_last",
        "r_sum",
        "refs",
        "uid",
    )

    def __init__(self, uid: int, kind: str, cell: int) -> None:
        self.uid = uid
        self.kind = kind
        self.cell = cell
        #: 尚未作为普通行发出的行（`Round` 中的 ref），按从旧到新排列；
        #: 同时记录最新一行的迭代号、bootstrap 标志，以及 segment 结束后的末行 reward
        #: （其余各行的 reward 随其下一行到达，存于 `Round.r_prev`）。
        self.refs: list[int] = []
        self.it = -1
        self.last_boot = False
        self.r_last: float | None = None
        self.next_t = 0
        self.r_sum = 0.0  # 分配给该 segment 各行的 reward 总和（T4：须等于环境总 reward）
        self.ended = False
        self.error = False
        self.boot_end = False
        self.actor: dict[tuple[int, int], int] = {}


#: `Learner.cut` 输出的各列，按表顺序排列。
CUT_COLS = (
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
    "ref",
    "n_tok",
    "has_t",
    "version",
)


def _round_cols(rounds: Sequence[Round], k: np.ndarray, i: np.ndarray) -> dict[str, np.ndarray]:
    """提取切分表中存放在各 round 里的列，对应 `rounds[k]` 的第 `i` 行：
    worker 元数据（`run_uid`、`t`、`is_combat`、`dtype`、`n_classes`、`cell`）、
    `_serve` 写入的字段（`actor`、`logp_behav`、`action`、`v_behav`、teacher 标记）、
    round 自身的 `iter` 与 `version`，以及 `r_prev`（`Round.r_prev`）。每列通过对
    合并后的 round 数组执行一次 gather 完成。"""
    n = len(k)
    kinds = {
        "run_uid": np.int64,
        "t": np.int32,
        "is_combat": bool,
        "dtype": np.uint8,
        "actor": np.uint8,
        "logp_behav": np.float32,
        "n_classes": np.uint16,
        "action": np.uint16,
        "iter": np.int32,
        "v_behav": np.float32,
        "cell": np.uint8,
        "n_tok": np.int32,
        "has_t": bool,
        "version": np.int32,
        "r_prev": np.float64,
    }
    if not n:
        return {name: np.zeros(0, dt) for name, dt in kinds.items()}
    ns = np.fromiter((len(r.meta) for r in rounds), np.int64, len(rounds))
    g = (np.cumsum(ns) - ns)[k] + i
    meta = np.concatenate([r.meta for r in rounds])[g]
    out: dict[str, np.ndarray] = {}
    for name, col in (
        ("run_uid", "uid"),
        ("t", "t"),
        ("is_combat", "is_combat"),
        ("dtype", "dtype"),
        ("n_classes", "n_classes"),
        ("cell", "cell"),
    ):
        out[name] = meta[:, MC[col]].astype(kinds[name])
    for name in ("actor", "logp_behav", "action", "v_behav", "n_tok"):
        out[name] = np.concatenate([r.rb[name] for r in rounds])[g].astype(kinds[name], copy=False)
    out["has_t"] = np.concatenate([r.rb["t_src"] for r in rounds])[g] != 0
    out["iter"] = np.fromiter((r.it for r in rounds), np.int32, len(rounds))[k]
    out["version"] = np.fromiter((r.version for r in rounds), np.int32, len(rounds))[k]
    out["r_prev"] = np.concatenate([r.r_prev for r in rounds])[g]
    return out


def _round_meta(parts: Sequence[Any]) -> np.ndarray:
    """将一轮中各条 worker 消息的 `meta` 块拼接为单个 int64 二维数组。"""
    blocks = [np.asarray(p, np.int64).reshape(-1, len(MC)) for p in parts]
    return np.concatenate(blocks) if blocks else np.zeros((0, len(MC)), np.int64)


def mix64(*parts: int) -> int:
    """对 `parts` 计算 splitmix64 哈希（用于 actor 抽取）。"""
    x = 0x9E3779B97F4A7C15
    for p in parts:
        x = (x ^ (int(p) & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        x = z ^ (z >> 31)
    return x


def sampler_seed(seed: int, offset: int, it: int) -> int:
    """第 `it` 次采集的动作采样器随机种子（plan §8：由 (seed + offset, iteration) 派生）。"""
    ss = np.random.SeedSequence([seed & 0xFFFFFFFF, offset & 0xFFFFFFFF, int(it)])
    return int(ss.generate_state(1, np.uint64)[0] >> 1)


WINDOWS = sys.platform == "win32"


def lock_file(f: Any) -> None:
    """对已打开的文件 `f` 加排他非阻塞锁（关闭时释放）：类 Unix 用 `fcntl.flock`，
    Windows 用 `msvcrt.locking`。已被其他进程持有时抛出 OSError。"""
    if WINDOWS:
        import msvcrt

        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)


def stop_group(p: subprocess.Popen, *, kill: bool) -> None:
    """向以 `start_new_session=True` 启动的 `p` 所在进程组发送 SIGTERM（`kill` 为 True 时
    发 SIGKILL）；Windows 无进程组概念，仅作用于 `p` 本身。"""
    with contextlib.suppress(OSError):
        if hasattr(os, "killpg"):
            os.killpg(p.pid, signal.SIGKILL if kill else signal.SIGTERM)
        elif kill:
            p.kill()
        else:
            p.terminate()


def eval_argv(cmd: list[str] | str, nice: int, extra: str = "") -> list[str] | str:
    """构造传给 `Popen` 的评测命令：将 `cmd`（argv 列表或命令行字符串）与附加参数
    `extra` 按 POSIX 规则拆分，若系统存在 `nice` 则以 `nice -n` 降权运行。在 Windows
    下保持单字符串交由 CreateProcess 解析（POSIX 拆分会吞掉路径反斜杠），且不做降权。"""
    if WINDOWS:
        line = cmd if isinstance(cmd, str) else subprocess.list2cmdline(cmd)
        return f"{line} {extra}".strip()
    argv = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    argv += shlex.split(extra)
    return (["nice", "-n", str(nice)] if shutil.which("nice") else []) + argv


def make_stamps(
    *, teacher: Mapping[str, str] | None = None, filled: Sequence[str] = ()
) -> dict[str, Any]:
    """组合 WP1 的 `stamps.stamps`（游戏版本、py_src、py_client、wheel、vocab、schema）
    以及其余 `contracts.STAMP_KEYS`：`teacher`（加载 combat teacher 时的
    `contracts.teacher_stamp`，行中 S_ctx 内容槽位使用其 RareMap）、`filled`，以及
    当 `filled` 包含 "content-prior" 时的已提交内容先验哈希 `prior_sha256`
    （`content_prior.sha256()`，Learner 会据此填充网络先验，评审意见 NT-1）。
    若进程选中的游戏版本非 v0.111.0 则抛异常；若遇到未知填充事件则抛
    `contracts.SchemaError`。"""
    from . import stamps as ST

    base = ST.stamps(vocab_sha256=vocab_sha256(), schema_sha256=SCHEMA_SHA256)
    prior = None
    if "content-prior" in filled:
        from . import content_prior as CP

        prior = CP.sha256()
    return {
        **base,
        **C.stamps(
            vocab_sha256=base["vocab_sha256"],
            prior_sha256=prior,
            wheel=base["wheel"],
            source_digest=base["py_src"],
            teacher=teacher,
            filled=filled,
        ),
        "torch": str(torch.__version__),
    }


def teacher_types(combat: bool, run: bool) -> np.ndarray:
    """按决策类型 id 标记是否有 teacher 为其打分（即是否可能存在 λ_KS > 0）。"""
    t = np.zeros(A.N_TYPES, bool)
    for d in C.DECISION_TYPES:
        if d.status != "live" or not d.id:
            continue
        if d.id in C.COMBAT_DTYPES:
            t[d.id] = combat
        else:
            t[d.id] = run and d.id not in RUN_TEACHERLESS
    return t


def closed_form_lr(row: dict[str, Any], cfg: S.ScheduleCfg) -> dict[str, float]:
    """根据调度的闭式公式计算各参数组的 lr（ops contract `lr_closed_form`）。"""
    frac = float(row["kl_m"]) * S.anneal(float(row["t_wall"]), cfg) * S.warmup(int(row["it"]), cfg)
    if S.lr_hold(int(row["decisions"]), cfg):  # lr hold 阶段实际学习率为 0
        frac = 0.0
    return {g: base * frac for g, base in cfg.base_lrs().items()}


# ── Rollout 采集源 ──────────────────────────────────────────────────────


class ProcessSource:
    """基于双工管道派生的 `workers` 个 `actors.worker_main` 进程，每个进程都在
    `ops_contract.WORKER_THREAD_ENV` 环境下启动。

    启用 `reader`（且未启用 `sync`）时，单个守护线程（`_read`）会在消息到达时立即
    接收，使管道读取（期间会释放 GIL）与推理服务循环自身的工作重叠，而不是阻塞在主循环内。
    worker 仅在收到回复后才发送下一条消息，因此每条管道最多有一条在途消息，`ready`
    取出已到达的全部消息，语义与 `wait` 一致。该线程会将错误转交主线程而非静默崩溃：
    管道结束或断开、或者消息无法反序列化时，会作为错误条目入队并由 `ready` 抛出（注明
    对应 worker），任何导致线程终止的异常同理；`ready` 绝不会无限等待已退出的线程。
    它在 `stop` 期间仍持续读取，使阻塞在发送大消息上的 worker 能够发完消息、读到停止
    指令并优雅退出，而不至于拖到超时被强杀（#1151 对更新 rank 的处理同理）。"""

    def __init__(
        self,
        n: int,
        wcfg: dict[str, Any],
        sync: bool,
        reader: bool = False,
        *,
        min_workers: int = 1,
        coalesce_ms: float = 0.0,
    ) -> None:
        ctx = get_context("spawn")
        self.sync = sync
        self.min_workers = max(1, min(int(min_workers), max(1, n)))
        self.coalesce_s = max(0.0, float(coalesce_ms)) * 1e-3
        self.conns: list[Any] = []
        self.procs: list[Any] = []
        with OC.worker_thread_env():  # 使每个 worker 从 exec 起就继承该线程环境变量
            for wid in range(n):
                a, b = ctx.Pipe(duplex=True)
                p = ctx.Process(target=actors.worker_main, args=(wid, b, wcfg), daemon=True)
                p.start()
                b.close()
                self.conns.append(a)
                self.procs.append(p)
        #: reader 线程在 `Connection.recv`（管道读取加反序列化）中累计耗费的秒数，
        #: 该耗时不计入推理循环的 `wait_s`；未启用 reader 时为 0。
        self.recv_s = 0.0
        #: 各 worker 的 round 共享内存块映射表，以及 `recv` 是否返回了其中的视图。
        self.maps = RoundMaps()
        self.borrowed = False
        self._got: dict[int, Any] = {}
        self._inbox: queue.Queue[tuple[int, Any, BaseException | None]] | None = None
        self._halt = threading.Event()
        self._reader: threading.Thread | None = None
        if reader and not sync:
            self._inbox = queue.Queue()
            self._reader = threading.Thread(
                target=self._read, args=(list(self.conns),), name="e2e-pipe-reader", daemon=True
            )
            self._reader.start()

    def _read(self, conns: list[Any]) -> None:
        """将各 worker 的消息以 (wid, msg, None) 放入 `_inbox`，异常则放入
        (wid, None, exc)；置位 halt 后收到的消息会被直接丢弃。在所有管道都结束时
        退出，若线程自身出错则以 (-1, None, exc) 上报并退出。"""
        inbox = self._inbox
        assert inbox is not None
        sel = selectors.DefaultSelector()
        try:
            for i, c in enumerate(conns):
                sel.register(c, selectors.EVENT_READ, (i, c))
            while sel.get_map():
                for key, _ev in sel.select(timeout=0.5):
                    i, c = key.data
                    t = time.perf_counter()
                    try:
                        msg = c.recv()
                    except BaseException as e:  # EOF、截断或无法反序列化的消息
                        sel.unregister(c)  # 该通道的数据流已不可信
                        if not self._halt.is_set():
                            inbox.put((i, None, e))
                        continue
                    self.recv_s += time.perf_counter() - t
                    if not self._halt.is_set():
                        inbox.put((i, msg, None))
        except BaseException as e:  # 转交主线程：由 `ready` 抛出
            inbox.put((-1, None, e))
        finally:
            sel.close()

    def _take(self, block: bool) -> tuple[int, Any, BaseException | None] | None:
        assert self._inbox is not None and self._reader is not None
        while True:
            try:
                return self._inbox.get(timeout=5.0) if block else self._inbox.get_nowait()
            except queue.Empty:
                if not block:
                    return None
                if not self._reader.is_alive():  # 所有管道均已结束且无错误条目
                    raise RuntimeError("the pipe reader ended") from None

    def _take_until(self, timeout: float) -> tuple[int, Any, BaseException | None] | None:
        assert self._inbox is not None
        if timeout <= 0.0:
            return None
        try:
            return self._inbox.get(timeout=timeout)
        except queue.Empty:
            return None

    def _accept(self, item: tuple[int, Any, BaseException | None]) -> None:
        i, msg, err = item
        if err is not None:
            raise self._dead(i, err)
        if i in self._got:
            raise RuntimeError(f"rollout worker {i}: a second message before its reply")
        self._got[i] = msg

    def ready(self) -> list[int]:
        if self.sync:
            return list(range(len(self.conns)))
        if self._inbox is None:
            got = wait(self.conns)
            return sorted(self.conns.index(c) for c in got)
        item = self._take(block=True)
        while item is not None:
            self._accept(item)
            item = self._take(block=False)
        if len(self._got) < self.min_workers and self.coalesce_s > 0.0:
            deadline = time.perf_counter() + self.coalesce_s
            while len(self._got) < self.min_workers:
                rem = deadline - time.perf_counter()
                item = self._take_until(rem)
                if item is None:
                    break
                while item is not None:
                    self._accept(item)
                    item = self._take(block=False)
        return sorted(self._got)

    def _dead(self, wid: int, err: BaseException | None) -> RuntimeError:
        """构造 worker `wid` 管道因 `err` 失败时的异常；已死亡的 worker 通常此时已有
        退出码（可能略滞后于 EOF）。"""
        deadline = time.time() + 0.5
        while wid >= 0 and self.procs[wid].exitcode is None and time.time() < deadline:
            time.sleep(0.02)
        dead = [(w, p.pid, p.exitcode) for w, p in enumerate(self.procs) if p.exitcode is not None]
        who = "the pipe reader" if wid < 0 else f"rollout worker {wid}"
        e = RuntimeError(f"{who} failed: {err!r}; exited (wid, pid, exitcode): {dead}")
        e.__cause__ = err
        return e

    def recv(self, i: int) -> Any:
        if self._inbox is not None:
            return self._rows(i, self._got.pop(i))
        try:
            return self._rows(i, self.conns[i].recv())
        except EOFError as e:
            raise self._dead(i, e) from e

    def _rows(self, i: int, msg: Any) -> Any:
        """将按引用发送的行批次（`roundshm`，`Cfg.shm_rounds`）替换为 worker `i` 共享
        内存块的数组视图：在回复 worker `i` 之前有效。"""
        if isinstance(msg, tuple) and len(msg) > 4 and is_ref(msg[4]):
            self.borrowed = True
            return (*msg[:4], self.maps.rows(i, msg[4]), *msg[5:])
        return msg

    def send(self, i: int, msg: Any) -> None:
        try:
            self.conns[i].send(msg)
        except OSError as e:  # BrokenPipe：发完消息后已退出
            raise self._dead(i, e) from e

    def stop(self) -> None:
        self._halt.set()
        for c in self.conns:
            with contextlib.suppress(OSError):
                c.send(("stop",))
        deadline = time.time() + 30  # 期间 reader 持续排空管道，以便 worker 正常退出
        for p in self.procs:
            p.join(timeout=max(0.1, deadline - time.time()))
            if p.is_alive():
                p.kill()  # worker 忽略 SIGTERM
                p.join(timeout=10)
        if self._reader is not None:  # 所有管道均已关闭：reader 读完 EOF 后退出
            self._reader.join(timeout=10)
        for c in self.conns:
            c.close()
        self.maps.close()
        self.conns, self.procs = [], []
        self._got.clear()


# ── 更新执行器（Updaters） ───────────────────────────────────────────────


class ProcessUpdater:
    """每个更新设备派生一个 `update.rank_main` 进程（基于文件 store 的 torch.distributed）。

    单个守护线程（`_read`）将各 rank 的消息从跨进程队列搬运到本地队列，其余代码仅
    读取本地队列（#1151）。原因有二：其一，rank 只有在其队列的 feeder 线程写完所有待发
    数据后才会退出，若无人读取，持有未读大结果的 rank 在停机时无法退出，最终会在写入
    中途被强杀；其二，被强杀的 rank 遗留的半截消息会让 `Queue.get` 永久阻塞——它的
    timeout 仅覆盖等待消息开始的阶段，而不覆盖读取消息字节的过程（父进程同样持有管道
    写端，因此不会产生 EOF）。借助该线程，rank 总能刷出缓冲区，而截断消息最多只卡住
    守护线程：`_get` 依然能检测到死亡的 rank 并抛异常，`stop` 也能正常返回。"""

    def __init__(self, devices: list[str], rcfg: SimpleNamespace, init_path: str) -> None:
        ctx = get_context("spawn")
        self.store_dir = tempfile.mkdtemp(prefix="e2e_dist_")
        store = os.path.join(self.store_dir, "store")
        self.outq = ctx.Queue()
        self.inqs: list[Any] = []
        self.procs: list[Any] = []
        rank_mps = os.environ.get("STS2_RANK_MPS_THREADS", "").strip()
        old_mps = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
        with OC.worker_thread_env():
            if rank_mps:
                os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = rank_mps
                print(f"[e2e] rank mps_threads: {rank_mps}%", flush=True)
            try:
                for r, d in enumerate(devices):
                    q = ctx.Queue()
                    p = ctx.Process(
                        target=rank_main,
                        args=(r, len(devices), d, store, rcfg, init_path, q, self.outq),
                        daemon=True,
                    )
                    p.start()
                    self.inqs.append(q)
                    self.procs.append(p)
            finally:
                if rank_mps:
                    if old_mps is None:
                        os.environ.pop("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", None)
                    else:
                        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = old_mps
        self._inbox: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self._reader = threading.Thread(target=self._read, name="e2e-rank-reader", daemon=True)
        self._reader.start()
        for _ in devices:
            kind, r, _ = self._get(True)
            if kind != "ready":
                raise RuntimeError(f"update rank {r}: {kind!r} at start-up")

    def _read(self) -> None:
        """持续将各 rank 的消息转入 `_inbox`，直至收到 `_END`（`stop`）或队列损坏。"""
        while True:
            try:
                msg = self.outq.get()
            except (EOFError, OSError, ValueError):  # 底层队列已被关闭
                return
            if msg[0] == _END:
                return
            self._inbox.put(msg)

    def _get(self, block: bool) -> tuple[str, int, Any]:
        while True:
            try:
                if block:
                    kind, r, payload = self._inbox.get(timeout=10.0)
                else:
                    kind, r, payload = self._inbox.get_nowait()
            except queue.Empty:
                now = time.monotonic()
                if block or now - getattr(self, "_t_alive", 0.0) >= 1.0:
                    self._t_alive = now
                    dead = [(i, p.exitcode) for i, p in enumerate(self.procs) if not p.is_alive()]
                    if dead:
                        raise RuntimeError(
                            f"an update rank died: (rank, exitcode) {dead}"
                        ) from None
                if not block:
                    return ("none", -1, None)
                continue
            if kind == "error":
                raise RuntimeError(f"update rank {r} failed:\n{payload}")
            return kind, r, payload

    def submit(self, job: dict[str, Any]) -> None:
        for q in self.inqs:
            q.put(("update", job))

    def poll(self, block: bool) -> dict[str, Any] | None:
        kind, _r, res = self._get(block)
        if kind == "none":
            return None
        if kind != "done":
            raise RuntimeError(f"unexpected rank message {kind!r}")
        return res

    def save(self, job: dict[str, Any]) -> list[str]:
        self.inqs[0].put(("save", job))
        kind, _r, written = self._get(True)
        if kind != "saved":
            raise RuntimeError(f"unexpected rank message {kind!r}")
        return written

    def stop(self) -> None:
        for q in self.inqs:
            q.put(("stop",))
        deadline = time.time() + 60  # 期间 reader 持续排空队列，以便各 rank 刷出缓冲区
        killed = False
        for p in self.procs:
            p.join(timeout=max(0.1, deadline - time.time()))
            if p.is_alive():
                p.kill()  # rank 忽略 SIGTERM
                p.join(timeout=10)
                killed = True
        if not killed:  # 全部正常退出，说明已发消息均已进入管道：全部读完
            self.outq.put((_END, -1, None))
            self._reader.join(timeout=10)  # 仅当遇上截断消息才会超过该时长
        # 否则被强杀的 rank 可能留下了截断消息，卡住守护线程 reader：仅取走已收到的消息
        while True:  # 若有在途更新仍返回了结果：清理其 held 行共享内存块
            try:
                kind, _r, res = self._inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "done":
                _drop_held(res)
        for q in [*self.inqs, self.outq]:
            q.cancel_join_thread()
        shutil.rmtree(self.store_dir, ignore_errors=True)


class LocalUpdater:
    """进程内单 rank 的 `update.Rank`（world size 为 1）：用于测试与笔记本烟测。"""

    def __init__(self, device: str, rcfg: SimpleNamespace, init_path: str) -> None:
        if torch.device(device).type == "cpu":
            torch.set_num_threads(max(1, int(rcfg.rank_threads)))
        init = torch.load(init_path, map_location="cpu", weights_only=True)
        self.rank = Rank(0, 1, device, rcfg, init)
        self.res: dict[str, Any] | None = None

    def submit(self, job: dict[str, Any]) -> None:
        self.res = self.rank.update(job)

    def poll(self, block: bool) -> dict[str, Any] | None:
        res, self.res = self.res, None
        return res

    def save(self, job: dict[str, Any]) -> list[str]:
        return self.rank.save(job)

    def stop(self) -> None:
        res, self.res = self.res, None
        _drop_held(res)  # 清理尚未被 poll 的更新结果


# ── Learner 主体 ─────────────────────────────────────────────────────────


def _ready(x: Any) -> Callable[[], Any]:
    """将已就绪的结果包装为与 `teachers` 的 `..._start` 返回值相同的可调用对象。"""
    return lambda: x


#: `Learner.cut()`：返回 fresh 表、其行输入位置、被丢弃的 segment 以及切分统计。
#: `Learner.cut` 结果结构：fresh 表各列、行输入位置（各 round 以及每行所属 round 和行号）、
#: 被丢弃的 segment 列表、统计计数器。
CutLoc = tuple[list[Round], np.ndarray, np.ndarray]
CutResult = tuple[dict[str, np.ndarray], CutLoc, list[int], dict[str, Any]]


class Learner:
    def __init__(
        self,
        cfg: Cfg,
        *,
        source: Any = None,
        updater: str = "process",
        clock: Any = time.time,
        argv: list[str] | None = None,
    ) -> None:
        self.cfg = cfg
        self.now = clock
        self.updater_kind = updater
        self.source = source
        self.sd = ckpt.SaveDir(cfg.save_dir)
        self.sd.root.mkdir(parents=True, exist_ok=True)
        self._lock_f: Any = None
        self._lock()
        try:
            self._init(argv)
        except BaseException:
            self._unlock()
            raise

    # ── 启动初始化 ────────────────────────────────────────────────────────

    def _lock(self) -> None:
        f = open(self.sd.p(OC.LEARNER_LOCK), "a", encoding="utf-8")
        try:
            lock_file(f)
        except OSError:
            f.close()
            raise UsageError(f"{self.sd.p(OC.LEARNER_LOCK)} is held by another learner") from None
        self._lock_f = f

    def _unlock(self) -> None:
        if self._lock_f is not None:
            self._lock_f.close()
            self._lock_f = None

    def _init(self, argv: list[str] | None) -> None:
        cfg = self.cfg
        if not cfg.resume and self.sd.state.exists():
            raise UsageError(f"{self.sd.state} exists: pass --resume PATH or use a new --save-dir")
        from .invariants import KNOWN_ISSUES

        if unknown := sorted(set(cfg.f9_tolerate) - set(KNOWN_ISSUES)):
            raise UsageError(f"--f9-tolerate {unknown}: not in invariants.KNOWN_ISSUES")
        OC.atomic_write_text(self.sd.p(OC.LEARNER_PID), json.dumps(OC.pid_record(argv=argv)) + "\n")
        import sts2_client

        from . import factory

        if not cfg.mix and cfg.character != factory.CHARACTER:
            raise UsageError(
                f"--character {cfg.character}: this process plays {factory.CHARACTER}; set "
                f"{factory.CHARACTER_ENV}={cfg.character} before the learner starts"
            )
        if not cfg.mix and cfg.character != C.BASE_CHARACTER and C.FILL_CHARS not in cfg.filled:
            raise UsageError(
                f"--filled {sorted(cfg.filled)} with --character {cfg.character}: every "
                f'character but {C.BASE_CHARACTER} declares "chars"'
            )
        if cfg.mix:
            self._refuse_mix_with_teacher()  # 在加载任何 teacher 之前先做检查
        # 仅当声明了对应事件时，worker（及本进程）才在 Ironclad 行中启用该填充特征。
        factory.set_fill_chars(C.FILL_CHARS in cfg.filled)
        # 仅当声明该事件时，worker 的 run 才提供药水弹窗（GH #1606）。
        factory.set_fill_ooc_potion(C.FILL_OOC_POTION in cfg.filled)
        # ……以及奖励界面（GH #1620）。
        factory.set_fill_reward_screen(C.FILL_REWARD_SCREEN in cfg.filled)
        # ……以及选牌界面（GH #1790）。
        factory.set_fill_deck_select(C.FILL_DECK_SELECT in cfg.filled)
        # ……以及诚实局内历史（已遇怪/精英/事件与问号概率）。
        factory.set_fill_run_history(C.FILL_RUN_HISTORY in cfg.filled)
        # ……以及全界面前方路线摘要与局外遗物计数器。
        factory.set_fill_route_relic(C.FILL_ROUTE_RELIC in cfg.filled)
        try:
            from .practice import check_practice_mix

            cfg.practice_mix = check_practice_mix(dict(cfg.practice_mix))
        except ValueError as e:
            raise UsageError(f"--practice-mix {cfg.practice_mix}: {e}") from None
        try:
            self.stamps = make_stamps(filled=cfg.filled)
        except sts2_client.GameVersionMismatch as e:
            raise UsageError(str(e)) from None
        except C.SchemaError as e:
            raise UsageError(f"--filled: {e}") from None
        if int(cfg.learner_threads) > 0:
            torch.set_num_threads(int(cfg.learner_threads))
        cuda_sync = OC.configure_cuda_sync(cfg.infer_device)
        if cuda_sync:
            print(f"[e2e] learner cuda_sync: {cuda_sync}", flush=True)
        self.dev_i = torch.device(cfg.infer_device)
        self._serve_stream: torch.cuda.Stream | None = None
        if self.dev_i.type == "cuda":
            if os.environ.get("STS2_TF32") == "1":
                torch.set_float32_matmul_precision("high")
            if os.environ.get("STS2_SERVE_HI_PRIO") == "1":
                self._serve_stream = torch.cuda.Stream(device=self.dev_i, priority=-1)
                torch.cuda.set_stream(self._serve_stream)
                print(f"[e2e] learner cuda_stream: priority=-1 on {self.dev_i}", flush=True)
        self.teachers = self._load_teachers()
        combat = getattr(self.teachers, "combat", None)
        if getattr(combat, "teacher_stamp", None) is not None:
            self.stamps["teacher"] = dict(combat.teacher_stamp)
        self.version = 0
        self.decisions = 0
        self.runs_done = 0
        self.next_ref = 0
        self.n_rounds = 0  # 下一个 round 的 `Round.k`
        if cfg.recycle_blocks:
            pool_open()
        self.elapsed0 = 0.0
        self.lc_first: list[float] = []
        self.lc_last: deque[float] = deque(maxlen=max(1, cfg.lc_window))
        self.totals: Counter = Counter()
        self.resumed_from = ""
        self.held = Held()
        #: 仍有已存储行指向的 round 列表，按 `ref0` 递增排列（`_store`、`cut`）。
        self.rounds: list[Round] = []
        # 下次更新时需在 Learner 及所有 rank 上丢弃其 held 行的 run 列表。
        self.lost_uids: list[int] = []
        # resume 时丢弃的 held 行数（`HoldBack.resume`），计入下一条 stats 行。
        self.held_lost = 0
        opt_state = ema_state = loss_scale = aux_head = aux_opt = None
        saved_aux_mode = "legacy"
        saved_mix = None
        saved_forced = None
        saved_human = None
        if cfg.resume:
            st = torch.load(cfg.resume, map_location="cpu", weights_only=True)
            if st.get("format") != STATE_FORMAT:
                raise UsageError(f"{cfg.resume}: not an e2e learner state ({st.get('format')!r})")
            self._check_resume_stamps(st.get("stamps") or {})
            algo = A.AlgoState.from_dict(st["algo"], cfg=cfg.schedule() if cfg.sched else None)
            if any(
                a == "--lam-r" or a.startswith("--lam-r=") for a in (argv or ())
            ) or not math.isclose(float(cfg.lam_r), float(A.LAM_R)):
                if not math.isclose(float(algo.lam_r), float(cfg.lam_r)):
                    print(
                        f"[e2e] resume override lam_r: {algo.lam_r} -> {float(cfg.lam_r)}",
                        flush=True,
                    )
                algo.lam_r = float(cfg.lam_r)
            net_ck, opt_state, ema_state = st["net"], st["opt"], st["ema"]
            loss_scale = st.get("loss_scale")  # None：非 fp16 更新或更早版本的 state
            aux_head = st.get("aux_head")
            aux_opt = st.get("aux_opt")
            saved_aux_mode = str(st.get("run_aux_mode", "legacy"))
            ls = st["learner"]
            self.decisions, self.runs_done = int(ls["decisions"]), int(ls["runs_done"])
            self.version, self.next_ref = int(ls["version"]), int(ls["next_ref"])
            self.elapsed0 = float(ls["elapsed"])
            self.lc_first = [float(x) for x in ls["lc_first"]]
            self.lc_last.extend(float(x) for x in ls["lc_last"])
            self.totals.update(ls.get("totals", {}))
            if int(cfg.sampler_seed_offset) == 0 and int(ls.get("sampler_seed_offset", 0)) != 0:
                cfg = dataclasses.replace(cfg, sampler_seed_offset=int(ls["sampler_seed_offset"]))
                self.cfg = cfg
            saved_mix = ls.get("mix")  # None：单角色 lane 或更早版本的 state
            saved_forced = ls.get("forced")  # None：未开启强制卡组或更早版本的 state
            saved_human = ls.get("human")  # None：未开启人类开局或更早版本的 state
            if algo.clocks.it != self.version or algo.clocks.decisions != self.decisions:
                raise UsageError(f"{cfg.resume}: learner counters disagree with the AlgoState")
            if st.get("held") is not None:  # 兼容 Learner 省去 held 输入之前保存的旧 state
                held = held_from_state(st["held"], compact=bool(cfg.compact_rows))
                refs = set(algo.hold.cols["ref"].tolist()) if len(algo.hold) else set()
                if refs != set(held.refs.tolist()):
                    raise UsageError(f"{cfg.resume}: held-row inputs do not match the hold-back")
            # 所有 held 行均属于重启丢失的 run（WP4a）：在首次 join 及各 rank 获取状态前丢弃。
            self.held_lost = algo.hold.resume()
            self.resumed_from = cfg.resume
            # 该状态之后的迭代将被重放：将其对应 stats 行移出归档。
            parked = park_orphan_stats(
                self.sd.p(OC.STATS), self.sd.p(OC.STATS_ORPHAN), int(algo.clocks.it)
            )
            if parked:
                print(
                    f"[e2e] resume at it {algo.clocks.it}: moved {parked} stats rows past it"
                    f" to {OC.STATS_ORPHAN}",
                    flush=True,
                )
            if self.stamps["prior_sha256"] != net_ck["cfg"].get("prior_sha256"):
                # 重启时新增了内容先验（符合 check_stamps 的重启规则）。
                net = net_from_state(
                    net_ck, schema_sha256=SCHEMA_SHA256, vocab_sha256=self.stamps["vocab_sha256"]
                )
                self._fill_prior(net)
                net_ck = net_state(
                    net,
                    schema_sha256=SCHEMA_SHA256,
                    vocab_sha256=self.stamps["vocab_sha256"],
                    stamps=self.stamps,
                )
        else:
            if cfg.init:
                net, ck = load_checkpoint(cfg.init, schema_sha256=SCHEMA_SHA256)
                # 下文会为当前 lane 重新打上 stamps：先按重启规则校验（评审 LRN-2），
                # 确保曾读取已填充列的网络绝不会在对应列归零的环境中训练。
                try:
                    C.check_stamps(ck.get("stamps") or {}, self.stamps, restart=True)
                except C.SchemaError as e:
                    raise UsageError(f"--init {cfg.init}: {e}") from None
            else:
                # 新初始化网络会直接启用本次启动填充事件的预留输入位（`E2ENet(filled=...)`）；
                # `--init` 与 `--resume` 则保留 checkpoint 里的原有权重（恒等规则）。
                net = E2ENet(NetConfig.from_dict(cfg.net), seed=cfg.seed, filled=cfg.filled)
            self._fill_prior(net)
            net_ck = net_state(
                net,
                schema_sha256=SCHEMA_SHA256,
                vocab_sha256=self.stamps["vocab_sha256"],
                stamps=self.stamps,
            )
            algo = A.AlgoState(
                cfg.schedule(),
                n_types=A.N_TYPES,
                teacher_types=teacher_types(*self._teacher_flags()),
                hold_iters=cfg.hold_iters,
                adv_decay=cfg.adv_decay,
                lam_c=cfg.lam_c,
                lam_r=cfg.lam_r,
            )
        try:  # 在启动任何 worker 之前校验蒸馏 teacher 的文件、角色与输入配置
            check_distill_cfg(algo.cfg, lane_filled=cfg.filled)
            if algo.cfg.distill_acting and not cfg.rust_env:
                raise ValueError(
                    'distill_source "acting" needs --rust-env true (the chars-off shadow '
                    "env is the Rust env's)"
                )
            if algo.cfg.distill_acting and any(self._teacher_flags()):
                # 推理时蒸馏打分器与 combat/run teacher 会共用行中的 `tprob`/`t_src`/`has_t`：
                # 更新阶段将无法区分陈旧的 teacher 行与蒸馏目标行。
                raise ValueError(
                    'distill_source "acting" takes no --teacher-pair, --combat-teacher or'
                    " --run-teacher (they write the same rows' teacher probs)"
                )
            self.distill_rare = load_distill_rare(algo.cfg) if algo.cfg.distill_acting else None
        except (ValueError, OSError) as e:
            raise UsageError(f"distill: {e}") from None
        self._resolve_mix(saved_mix)
        self._resolve_forced(saved_forced)
        self._resolve_human(saved_human)
        self.lc_applied = None
        if cfg.lc_verdict:
            with open(cfg.lc_verdict, encoding="utf-8") as f:
                verdict = json.load(f)
            if verdict.get("pass"):
                algo.clocks.pass_learning_check(algo.cfg)
            elif not algo.clocks.hold_ks():
                # 已通过后的复检失败：退火进度保持不变，交由运维人员介入排查。
                OC.write_alarm(
                    self.sd.root,
                    LC_RECHECK_FAIL,
                    writer="learner",
                    reason=f"{cfg.lc_verdict}: the learning check failed after one passed",
                    verdict=cfg.lc_verdict,
                )
            self.lc_applied = bool(verdict.get("pass"))
        if self.decisions >= algo.cfg.budget_decisions:
            raise UsageError("the budget is already spent")
        if cfg.mode == "train" and algo.cfg.budget_decisions < 10_000_000_000 and not cfg.max_iters:
            raise UsageError("a campaign needs budget_decisions >= 1e10 (plan §6)")
        self.cfg = cfg = self._run_seeds(cfg, algo.cfg.budget_decisions)
        self.algo = algo
        if cfg.rust_env and self.teachers is not None and self.teachers.run is not None:
            # run teacher 的特征读取 `run_obs`，而 rsenv 行不携带该字段，
            # 因此一旦启用它 worker 就会在首轮抛错。若当前阶段已开启则在启动时拒绝；
            # 若已加载但调度已关闭（如 Ironclad lane：--teacher-pair R3 且 beta 与 lambda_KS 为 0）则允许。
            if self._teacher_on():
                raise UsageError(
                    "--rust-env cannot serve the run teacher, which is on at "
                    f"{self.decisions} decisions (its rows carry no run_obs); "
                    "run with --rust-env false until its schedule ends"
                )
        self.lr_watch = S.LrWatch(algo.cfg)
        if cfg.train_loops_min > 0 or cfg.train_loops_max > 0 or cfg.eval_loops > 0:
            ncfg = dict(net_ck["cfg"]["net"])
            if int(ncfg.get("n_core", 0)) <= 0:
                raise UsageError(
                    "train_loops/eval_loops override requires a recurrent net (n_core > 0)"
                )
            if cfg.train_loops_min > 0:
                ncfg["train_loops_min"] = int(cfg.train_loops_min)
            if cfg.train_loops_max > 0:
                ncfg["train_loops_max"] = int(cfg.train_loops_max)
            if cfg.eval_loops > 0:
                ncfg["eval_loops"] = int(cfg.eval_loops)
            try:
                NetConfig.from_dict(ncfg)
            except ValueError as e:
                raise UsageError(str(e)) from None
            net_ck = {**net_ck, "cfg": {**net_ck["cfg"], "net": ncfg}}
        self.net_inf = net_from_state(
            net_ck, schema_sha256=SCHEMA_SHA256, vocab_sha256=self.stamps["vocab_sha256"]
        ).to(self.dev_i)
        self.net_inf.eval()
        self.net_inf.refresh_serve_cache()
        amp = cfg.serve_amp or ("bf16" if cfg.bf16 else "fp32")
        self.net_inf.bf16 = amp != "fp32" and self.dev_i.type == "cuda"
        self.net_inf.amp_dtype = torch.float16 if amp == "fp16" else torch.bfloat16
        # GH #1197 distill_source "acting"：在推理服务侧用 teacher 对 worker 的 chars-off
        # shadow 行打分（`distill.DistillScorer`）。
        self.distill_scorer = None
        if algo.cfg.distill_acting:
            from .distill import DistillScorer
            from .update import load_distill_teacher

            try:
                teacher = load_distill_teacher(
                    algo.cfg,
                    self.dev_i,
                    schema_sha256=SCHEMA_SHA256,
                    vocab_sha256=self.stamps["vocab_sha256"],
                    student=self.net_inf,
                    lane_filled=cfg.filled,
                )
            except (ValueError, OSError) as e:
                raise UsageError(f"distill: {e}") from None
            teacher.bf16 = self.net_inf.bf16
            teacher.amp_dtype = self.net_inf.amp_dtype
            self.distill_scorer = DistillScorer(
                teacher, self.dev_i, int(algo.cfg.distill_flush_rows)
            )
        if cfg.serve_policy_only and (cfg.prepass_reuse or cfg.adv_diag):
            raise UsageError("serve_policy_only cannot be used with prepass_reuse or adv_diag")
        # 推理前向函数：仅编译一次，后续每次更新的 `load_state_dict` 原地覆写 `net_inf` 参数，
        # 编译产物会持续读取最新权重。
        self._fwd_packed = self.net_inf.forward_packed
        self._policy_packed = self.net_inf.policy_packed
        if cfg.compile_serve and cfg.packed_serve and self.dev_i.type == "cuda":
            if cfg.serve_policy_only:
                self._policy_packed = torch.compile(self.net_inf.policy_packed, dynamic=True)
            else:
                self._fwd_packed = torch.compile(self.net_inf.forward_packed, dynamic=True)
        self.init_path = str(self.sd.p(f"{OC.CKPT_DIR}/rank_init.pt"))
        os.makedirs(os.path.dirname(self.init_path), exist_ok=True)
        ckpt.atomic_write(
            self.init_path,
            lambda p: torch.save(
                {
                    "net": net_ck,
                    "algo": algo.to_dict(),
                    "opt": opt_state,
                    "ema": ema_state,
                    "loss_scale": loss_scale,
                    "aux_head": aux_head,
                    "aux_opt": aux_opt,
                    "run_aux_mode": saved_aux_mode,
                    "schema_sha256": SCHEMA_SHA256,
                    "vocab_sha256": self.stamps["vocab_sha256"],
                    "dtypes": list(DTYPE_NAMES),
                },
                p,
            ),
        )
        self.gen = torch.Generator(device=self.dev_i)
        self.segs: dict[int, Seg] = {}
        self._pending_run_meta: dict[int, tuple[int, int, int, int, int, int]] = {}
        self.n_new = 0
        self.n_dispatched = self.algo.clocks.it
        self.inflight: dict[str, Any] | None = None
        # 正在后台拷贝行块的切分任务（`dispatch`、`_pack_done`）。
        self.packing: dict[str, Any] | None = None
        self._packer: ThreadPoolExecutor | None = None
        self.updater: Any = None
        self.evals: dict[str, tuple[subprocess.Popen, Path]] = {}
        self.t_session = time.time()
        self._t_hb = 0.0
        self._tp = {"t": time.time(), "decisions": self.decisions, "wait": 0.0}
        self._t_row = time.time()
        self._stop_req = ""
        self._t_done = 0.0
        self._t_evals = 0.0
        self._eval_note = False
        self.workers_stats: dict[str, Any] = {}
        self.draw_log: list[tuple[int, int, list[float]]] = []  # (采集批次, seed, 前几次抽样)
        self.stats_rows: list[dict[str, Any]] = []  # 本会话写出的 stats 行（供测试读取）
        self._gc_last: dict[str, float] = {"gc_s": 0.0, "gc_found": 0}  # `_collect_garbage`
        self._gc_n = 0
        self.k_gates = sorted((str(r), int(d)) for r, d in cfg.k_gates)
        # 对本次启动的每张表执行填充校验，直至得到明确结论。
        self._fill_pending = bool(cfg.fill_check)

    @staticmethod
    def _run_seeds(cfg: Cfg, budget: int) -> Cfg:
        """解析 `cfg` 的 trainer 种子号段（评审意见 LRN-1、ENVR-6）。

        PREREG P1：完整战役 lane 的 run 种子来自 `panels.STUDENT_TRAINER_SEEDS`，
        其余所有 lane 来自 `THROWAWAY_TRAINER_SEEDS`。该 lane 在整个生命周期内可能抽取的
        每个种子（`actors.run_seed`：base + 7 * iteration + (worker * n_envs + slot) * 100,000
        + run 计数，直至最后一次迭代）都必须落在该号段内，否则抛出 UsageError。"""
        from . import panels

        campaign = cfg.mode == "train" and not cfg.max_iters
        name = "STUDENT_TRAINER_SEEDS" if campaign else "THROWAWAY_TRAINER_SEEDS"
        block = getattr(panels, name)
        base = cfg.run_seed_base or block.start
        if cfg.n_envs > 256:
            raise UsageError(f"--n-envs {cfg.n_envs} > 256: exceeds per-worker slot limit")
        iters = cfg.max_iters or 2 * math.ceil(budget / max(1, cfg.iter_decisions))
        # 每个 worker 的槽位占用 `n_envs` 个长度为 100,000 的子块（GH #1538：此前步长 64
        # 将战役号段限制在 40 个 worker，现在 32 槽位的 worker 可容纳约 80 个）。
        hi = base + 7 * iters + cfg.workers * cfg.n_envs * 100_000
        if not (block.start <= base and hi <= block.stop):
            lane = "a campaign lane" if campaign else f"a {cfg.mode} lane that is not the campaign"
            raise UsageError(
                f"--run-seed-base {base}: {lane} draws run seeds from panels.{name} "
                f"[{block.start}, {block.stop}), but its seeds reach [{base}, {hi})"
            )
        return dataclasses.replace(cfg, run_seed_base=base)

    def _fill_prior(self, net: E2ENet) -> None:
        """处理 "content-prior" 填充事件（SCHEMA.md 2.9，评审意见 NT-1）：若本次启动或重启
        声明了该事件，则将已提交的先验表载入网络的 `prior` 缓冲区，其 stem 权重随之参与训练；
        未声明时该缓冲区保持全零。"""
        want = self.stamps["prior_sha256"]
        if want is None or net.prior_sha256 == want:
            return
        from . import content_prior as CP

        net.set_prior(CP.table(), want)
        print(f"[e2e] content prior filled: prior_sha256 {want}", flush=True)

    def _resolve_forced(self, saved: dict[str, Any] | None) -> None:
        """按与 `cfg.mix` 相同的规则（`_resolve_mix`）规范化 `cfg.forced`：resume 时未传
        `--forced` 则保留状态中已保存的配置，传入 `--forced` 则替换之。"""
        from .forced import ForcedCfg

        cfg = self.cfg
        if not cfg.forced and saved:
            cfg.forced = dict(saved)
            print(f"[e2e] resume: keeps the saved forced runs {cfg.forced}", flush=True)
        if not cfg.forced:
            return
        try:
            cfg.forced = ForcedCfg.from_dict(cfg.forced).to_dict()
        except (TypeError, ValueError) as e:
            raise UsageError(f"--forced {cfg.forced}: {e}") from None
        if saved and cfg.forced != saved:
            print(f"[e2e] resume: --forced {cfg.forced} replaces the saved {saved}", flush=True)

    def _resolve_human(self, saved: dict[str, Any] | None) -> None:
        """按与 `cfg.forced` 相同的规则解析 `cfg.human`，并预加载其语料库（若语料库缺失，
        在此尽早报错而非拖到 worker 内失败）。"""
        from .human import HumanCfg, load_bank

        cfg = self.cfg
        if not cfg.human and saved:
            cfg.human = dict(saved)
            print(f"[e2e] resume: keeps the saved human starts {cfg.human}", flush=True)
        if not cfg.human:
            return
        try:
            hc = HumanCfg.from_dict(cfg.human)
            if hc.p > 0:
                bank = load_bank(str(hc.path))
                sizes = {c: len(v) for c, v in bank.items()}
                print(f"[e2e] human starts p {hc.p} from {hc.path}: {sizes}", flush=True)
        except (TypeError, ValueError, OSError) as e:
            raise UsageError(f"--human {cfg.human}: {e}") from None
        cfg.human = hc.to_dict()
        if saved and cfg.human != saved:
            print(f"[e2e] resume: --human {cfg.human} replaces the saved {saved}", flush=True)

    def _resolve_mix(self, saved: dict[str, Any] | None) -> None:
        """解析并规范化 `cfg.mix`（确保 cfg.json、state 文件和 worker 持有完全相同的字典）：
        resume 时若未传 `--mix` 则保留状态中的配置，以保证在同一决策点抽取相同角色；
        传入 `--mix` 则替换之。"""
        from .mix import MixCfg

        cfg = self.cfg
        if not cfg.mix and saved:
            cfg.mix = dict(saved)
            print(f"[e2e] resume: keeps the saved mix {cfg.mix}", flush=True)
        if not cfg.mix:
            return
        try:
            cfg.mix = MixCfg.from_dict(cfg.mix).to_dict()
        except (TypeError, ValueError) as e:
            raise UsageError(f"--mix {cfg.mix}: {e}") from None
        if saved and cfg.mix != saved:
            print(f"[e2e] resume: --mix {cfg.mix} replaces the saved {saved}", flush=True)
        self._refuse_mix_with_teacher()  # 同样检查保留已保存 mix 的 resume
        if C.FILL_CHARS not in cfg.filled:
            raise UsageError(
                f'--mix needs "chars" in --filled (every character\'s rows carry it), got '
                f"{sorted(cfg.filled)}"
            )

    def _refuse_mix_with_teacher(self) -> None:
        """混训 lane 禁止使用 teacher：combat 和 run teacher 均为 Ironclad 冠军模型，
        对其施加 KL 约束会把所有角色的行都拉向 Ironclad 打法（GH #1197）。"""
        cfg = self.cfg
        named = [
            f"--{k.replace('_', '-')} {v}"
            for k, v in (
                ("teacher_pair", cfg.teacher_pair),
                ("combat_teacher", cfg.combat_teacher),
                ("run_teacher", cfg.run_teacher),
            )
            if v
        ]
        if named:
            raise UsageError(
                f"--mix with a teacher ({', '.join(named)}): the teachers are Ironclad"
                " champions; a mixed lane trains without one"
            )

    def _check_resume_stamps(self, have: dict[str, Any]) -> None:
        """resume 允许变更 wheel 或源码版本（热切换会部署新 SHA），但绝不允许变更
        schema、vocab 或游戏版本，且须遵循 `contracts.check_stamps` 的重启规则：
        若两者均指定了 combat teacher 则必须一致，填充事件与先验只允许新增。"""
        from . import stamps as ST

        moved = ST.stamp_change(have, self.stamps)
        if moved:
            print(f"[e2e] resume: stamps moved since the state: {moved}", flush=True)
        for k in ("schema_sha256", "vocab_sha256", "game_version"):
            if have.get(k) != self.stamps.get(k):
                raise UsageError(f"resume: stamp {k} {have.get(k)!r} != {self.stamps.get(k)!r}")
        try:
            C.check_stamps(have, self.stamps, restart=True)
        except C.SchemaError as e:
            raise UsageError(f"resume: {e}") from None

    def _teacher_flags(self) -> tuple[bool, bool]:
        cfg = self.cfg
        return (
            bool(cfg.teacher_pair or cfg.combat_teacher),
            bool(cfg.teacher_pair or cfg.run_teacher),
        )

    def _load_teachers(self) -> Any:
        from . import teachers as TT

        cfg = self.cfg
        if cfg.teacher_pair:
            t = TT.load_pair(cfg.teacher_pair, self.dev_i)
        elif cfg.combat_teacher and cfg.run_teacher:
            # 按路径加载最终版 R3：`load_pair` 会校验每个文件的 SHA256SUMS。
            t = TT.load_pair(None, self.dev_i, combat=cfg.combat_teacher, run=cfg.run_teacher)
        else:
            t = TT.Teachers(
                TT.CombatTeacher(cfg.combat_teacher, self.dev_i) if cfg.combat_teacher else None,
                TT.RunTeacher(cfg.run_teacher, self.dev_i) if cfg.run_teacher else None,
            )
        if t.combat is None and t.run is None:
            return None
        if t.run is not None:
            t.run.honest_previews = bool(cfg.run_teacher_honest)
        if t.combat is not None:
            t.combat.serve_groups = int(cfg.serve_groups)
            t.combat.packed = bool(cfg.packed_serve)
        return t

    def teacher_provenance(self) -> dict[str, Any] | None:
        """返回已加载 teacher 的 `stamps()`（路径、sha256、配置），用于写入 cfg.json。"""
        if self.teachers is None:
            return None
        out: dict[str, Any] = {}
        for k in ("combat", "run"):
            x = getattr(self.teachers, k, None)
            out[k] = x.stamps() if x is not None and hasattr(x, "stamps") else None
        return out

    def rank_cfg(self) -> SimpleNamespace:
        return SimpleNamespace(**asdict(self.cfg))

    def worker_cfg(self) -> dict[str, Any]:
        cfg = self.cfg
        rare = None
        if self.teachers is not None and self.teachers.combat is not None:
            rare = self.teachers.combat.rare_json
        return {
            "n_envs": cfg.n_envs,
            "run_seed_base": cfg.run_seed_base,
            "start_it": self.n_dispatched,
            "start_decisions": self.decisions,
            "seed": cfg.seed,
            "practice": cfg.practice,
            "practice_mix": dict(cfg.practice_mix),
            "f9_tolerate": list(cfg.f9_tolerate),
            "teacher_rare": rare,
            "run_teacher_honest": bool(cfg.run_teacher_honest),
            "action_log_dir": str(self.sd.p(OC.ACTIONS_DIR)) if cfg.action_logs else None,
            "rust_env": bool(cfg.rust_env),
            "shm_rounds": bool(cfg.shm_rounds),
            "compact_rows": bool(cfg.compact_rows),
            "mix": dict(cfg.mix) if cfg.mix else None,
            # GH #1197：需同步运行 chars-off 蒸馏 shadow 环境的角色列表。
            "distill_shadow": (
                list(self.algo.cfg.distill_chars) if self.distill_scorer is not None else None
            ),
            # 其 S_ctx 内容槽位所用的 RareMap（来自 teacher 训练行），或为 None。
            "distill_rare": self.distill_rare if self.distill_scorer is not None else None,
            "forced": dict(cfg.forced) if cfg.forced else None,
            "human": dict(cfg.human) if cfg.human else None,
            "seed_group": max(1, int(cfg.seed_group)),
        }

    def start(self) -> None:
        cfg = self.cfg
        # 清理被 SIGKILL 强杀的旧 Learner 遗留的行共享内存块（GH #1152）：/dev/shm 占用内存。
        if gone := rowstore_sweep():
            print(f"[e2e] removed {len(gone)} row blocks of dead learners", flush=True)
        devs = [d for d in cfg.update_devices.split(",") if d]
        if self.updater_kind == "local":
            if len(devs) != 1:
                raise ValueError("the local updater runs one rank")
            self.updater = LocalUpdater(devs[0], self.rank_cfg(), self.init_path)
        else:
            self.updater = ProcessUpdater(devs, self.rank_cfg(), self.init_path)
        Path(self.init_path).unlink(missing_ok=True)  # 各 rank 已将其加载进内存
        if self.source is None:
            self.source = ProcessSource(
                cfg.workers,
                self.worker_cfg(),
                cfg.sync_rounds,
                reader=cfg.pipe_reader,
                min_workers=cfg.serve_min_workers,
                coalesce_ms=cfg.serve_coalesce_ms,
            )
        elif not hasattr(self.source, "ready"):  # 传入工厂函数：以 worker 配置调用它
            self.source = self.source(self.worker_cfg())

    def stop(self) -> None:
        if self.packing is not None:  # 不会再有更新读取这次切分：释放其行块
            pk, self.packing = self.packing, None
            with contextlib.suppress(Exception):  # 拷贝失败时没有产出共享内存块
                shm, _layout, _s = pk["fut"].result()
                shm.unlink()
                shm.close()
        if self._packer is not None:
            self._packer.shutdown(wait=True)
            self._packer = None
        if self.inflight is not None:
            self.inflight["block"].unlink()  # 待其中最后一行释放后关闭
            self.inflight = None
        if self.source is not None and hasattr(self.source, "stop"):  # 非工厂函数实例
            self.source.stop()
        if self.updater is not None:
            self.updater.stop()
        self._stop_evals(requeue=True)
        pool_close()
        drain_closes(timeout=60)  # 在进程退出前完成已释放行块的解除映射
        self._unlock()

    # ── Teacher 调度与角色归属 ───────────────────────────────────────────

    def _beta_act(self) -> float:
        return S.beta_act(self.decisions, self.algo.cfg)

    def _teacher_on(self) -> bool:
        if self.teachers is None:
            return False
        c = self.algo.clocks
        lam = S.lam_ks(self.decisions, self.algo.cfg, hold=c.ks_hold, offset=c.ks_offset)
        return lam > 0 or self._beta_act() > 0

    def _actor(self, seg: Seg, kind: int, idx: int, beta: float, teacher: int) -> int:
        """决定一个决策单元（一场战斗或一个 Act）的 actor：在其首行抽取一次（plan §7）。"""
        key = (kind, idx)
        a = seg.actor.get(key)
        if a is None:
            u = mix64(self.cfg.seed, self.cfg.sampler_seed_offset, seg.uid, kind, idx) / 2.0**64
            a = teacher if u < beta else A.ACTOR_STUDENT
            seg.actor[key] = a
        return a

    # ── 推理服务（Serving） ──────────────────────────────────────────────

    @torch.no_grad()
    def _student(self, ch: Chunk) -> tuple[torch.Tensor, torch.Tensor | None]:
        """计算 `ch` 中每行的 student log-probs `[B, A]` 与 value `[B]`（fp32，位于推理设备上；
        启用 `serve_policy_only` 时 value 返回 None 以省去设备零张量分配与 D2H 拷贝）。
        当 `serve_groups` > 1 时，按可见 token 数排序拆成对应数量的前向（`teachers.length_groups`），
        每组各自 pad 到自身的 token 分桶：单行输出与整批 padded 仅差浮点舍入，且 `A` 相同
        （取最宽组的选项分桶）。开启 `packed_serve` 时合并为单次无 padding 前向
        （`E2ENet.forward_packed`）：同样在浮点舍入内等价且 `A` 相同。"""
        from .teachers import length_groups

        if self.cfg.packed_serve:
            if self.cfg.serve_policy_only:
                logits = self._policy_packed(
                    to_packed(ch.rb, self.dev_i, pin=True, policy_only=True),
                    query_last=True,
                )
                lp = torch.log_softmax(logits.float(), dim=-1)
                return lp, None
            out = self._fwd_packed(to_packed(ch.rb, self.dev_i, pin=True))
            return out.logp.float(), out.value.float()
        vis = np.concatenate([[0], np.cumsum(C.student_mask(ch.rb), dtype=np.int64)])
        off = ch.off["tok"]
        parts = length_groups(vis[off[1:]] - vis[off[:-1]], self.cfg.serve_groups)
        if len(parts) == 1:
            if self.cfg.serve_policy_only:
                logits = self.net_inf.policy(to_batch(ch.rb, self.dev_i, pin=True))
                lp = torch.log_softmax(logits[: ch.n].float(), dim=-1)
                return lp, None
            out = self.net_inf(to_batch(ch.rb, self.dev_i))  # 无其他入队任务：无需 pin memory
            return out.logp[: ch.n].float(), out.value[: ch.n].float()
        # 使用 pinned memory：避免第 k + 1 组的上传等待第 k 组的在途前向。
        outs = [self.net_inf(to_batch(take(ch, p), self.dev_i, pin=True)) for p in parts]
        lp = torch.full(
            (ch.n, max(o.logp.shape[1] for o in outs)), float("-inf"), device=self.dev_i
        )
        val = torch.empty(ch.n, device=self.dev_i)
        for p, o in zip(parts, outs, strict=True):
            idx = torch.from_numpy(p).to(self.dev_i, non_blocking=True)
            lp[idx, : o.logp.shape[1]] = o.logp[: len(p)].float()
            val[idx] = o.value[: len(p)].float()
        return lp, val

    @torch.no_grad()
    def _serve(
        self, ch: Round, metas: np.ndarray, feats: list[Any], st: dict[str, Any]
    ) -> np.ndarray:
        """按顺序为一轮的全部行（`ch`）打分、采样，并回填 chunk 中的动作时字段
        （`rowstore.ACTING`、`tprob`）。

        student 与 teacher 的前向均在等待设备同步之前全部入队（pinned 上传），
        期间同时完成 actor 抽取，使宿主端计算与设备计算重叠。由 teacher 执行动作的行的
        行为 log-probs 以整块上传到设备。`serve_groups` 为 1 时，采样动作、log-prob、
        value 与 teacher 字段与 S0 推理路径一致（仅受设备浮点非确定性影响）；
        `serve_groups` > 1 时则在 student 浮点舍入误差内等价（参见 `_student`）。"""
        b = len(metas)
        tf = time.time()
        lp_s, v_dev = self._student(ch)
        width = lp_s.shape[1]
        teacher_lp: list[np.ndarray | None] = [None] * b
        scored: list[int] = []
        finish = None
        if self._teacher_on():
            scored, finish = self._teacher_start(metas, ch, feats)
        beta = self._beta_act()
        actors_ = np.zeros(b, np.int64)
        acted: list[int] = []
        for i in scored:  # 所有由 teacher 打分的行（bootstrap 行不打分）
            m = metas[i]
            seg = self.segs[int(m[MC["uid"]])]
            who = A.ACTOR_COMBAT_TEACHER if m[MC["is_combat"]] else A.ACTOR_RUN_TEACHER
            a = self._actor(seg, int(m[MC["unit_kind"]]), int(m[MC["unit_idx"]]), beta, who)
            if a != A.ACTOR_STUDENT:
                acted.append(i)
            actors_[i] = a
        if finish is not None:
            finish(teacher_lp)
        beh = lp_s
        if acted:
            # 每条由 teacher 决策的行的行为分布取其 teacher 的类别 log-probs（fp32），
            # 超出类别数的位置填 -inf：与 S0 逐行写入的数值一致。
            tw = np.full((len(acted), width), -np.inf, np.float32)
            for k, i in enumerate(acted):
                tw[k, : int(metas[i, MC["n_classes"]])] = teacher_lp[i]
            beh = lp_s.clone()
            idx = torch.from_numpy(np.asarray(acted, np.int64)).to(self.dev_i, non_blocking=True)
            beh[idx] = torch.from_numpy(tw).to(self.dev_i, non_blocking=True)
        # 若某行出现 NaN/+inf 的 log-prob 或无合法动作（全 -inf），会触发 multinomial 的
        # 设备端断言且无任何定位信息。此类行先用无害占位分布采样，待下文同步后由
        # `_serve_bad` 转储本轮现场并抛错（随后由 watchdog 恢复）。
        bad = self._bad_rows(beh)
        probs = beh.exp().masked_fill(bad[:, None], 1.0)
        act = torch.multinomial(probs, 1, generator=self.gen).squeeze(1)
        logp = beh.gather(1, act[:, None]).squeeze(1).cpu().numpy()
        bad_np = bad.cpu().numpy()
        if bad_np.any():
            self._serve_bad(ch, metas, bad_np, lp_s, beh, actors_, acted)
        act_np = act.cpu().numpy()
        values = np.zeros(b, np.float32) if v_dev is None else v_dev.cpu().numpy()
        st["fwd_s"] += time.time() - tf
        arg_s = lp_s.argmax(1).cpu().numpy()
        rb = ch.rb
        # 将各行的动作时字段写入所属 round（`Row` 与 `cut` 均从此处读取）。
        # bootstrap 行不执行动作：其对应字段保持全零。
        live = metas[:, MC["boot"]] == 0
        rb["v_behav"][:] = values
        rb["iter"][:] = ch.it
        for k, x in (("action", act_np), ("logp_behav", logp), ("actor", actors_)):
            rb[k][:] = np.where(live, x, 0)
        for i in scored:
            tl = teacher_lp[i]
            if tl is not None:
                comb = bool(metas[i, MC["is_combat"]])
                p = np.exp(tl).astype(np.float32)
                rb["tprob"][ch.span("cls", i)] = p / p.sum(dtype=np.float32)
                rb["t_src"][i] = 1 if comb else 2
                key = "combat" if comb else "ooc"
                st["agree_n"][key] += 1
                st["agree"][key] += int(int(np.argmax(tl)) == int(arg_s[i]))
        st["teacher_rows"] += int((actors_[live] != A.ACTOR_STUDENT).sum())
        return act_np

    def _serve_bad(
        self,
        ch: Round,
        metas: np.ndarray,
        bad: np.ndarray,
        lp_s: torch.Tensor,
        beh: torch.Tensor,
        actors_: np.ndarray,
        acted: list[int],
    ) -> None:
        """转储包含非有限或全掩码异常行 `bad` 的推理 round 现场，随后抛出异常。"""
        import pickle

        it = int(self.algo.clocks.it)
        idx = np.flatnonzero(bad)
        acted_set = set(acted)
        rinfo = []
        for i in idx.tolist():
            m = metas[i]
            seg = self.segs.get(int(m[MC["uid"]]))
            rinfo.append(
                {
                    "i": i,
                    "it": int(ch.it),
                    "seg_kind": getattr(seg, "kind", None),
                    "actor": int(actors_[i]),
                    "teacher_acted": i in acted_set,
                    "meta": {k: int(m[v]) for k, v in MC.items()},
                }
            )
        dump = {
            "it": it,
            "bad_rows": rinfo,
            "metas": metas,
            "lp_s": lp_s[torch.from_numpy(idx).to(lp_s.device)].float().cpu().numpy(),
            "beh": beh[torch.from_numpy(idx).to(beh.device)].float().cpu().numpy(),
            "chunk_rb": ch.rb,
        }
        path = self.sd.p(f"serve_bad_it{it}_{os.getpid()}.pkl")
        try:
            with open(path, "wb") as f:
                pickle.dump(dump, f)
        except Exception as e:  # 转储失败不得掩盖原始推理异常
            print(f"[e2e] serve guard: dump to {path} failed: {e!r}", flush=True)
        print(f"[e2e] serve guard: {len(idx)} bad rows at it {it}: {rinfo}", flush=True)
        raise RuntimeError(
            f"serve: {len(idx)} rows with non-finite or all-masked log-probs (dump {path})"
        )

    @staticmethod
    def _bad_rows(lp: torch.Tensor) -> torch.Tensor:
        """检出包含 NaN/+inf log-prob 或无合法动作（全 -inf）的行：直接送入 multinomial
        会触发无定位信息的设备断言，因此先用占位分布采样，待同步后由推理守卫（`_serve_bad`）上报。"""
        return ~torch.isfinite(lp.amax(1))

    @torch.no_grad()
    def _serve_queue(self, ch: Round) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """无 teacher 打分轮次中 `_serve` 的设备端计算部分，仅入队而不等待同步：
        返回打包的 `[3, B]`（`act`、异常行掩码 `bad` 与 fp32 `logp` 位模式）、可选 value
        以及 log-probs（均在设备上）。打包三者可将每轮 D2H 同步往返减至 1 次。"""
        lp_s, v_dev = self._student(ch)
        bad = self._bad_rows(lp_s)
        probs = lp_s.exp().masked_fill(bad[:, None], 1.0)
        act = torch.multinomial(probs, 1, generator=self.gen).squeeze(1)
        logp_bits = (
            lp_s.gather(1, act[:, None]).squeeze(1).float().view(torch.int32).to(torch.int64)
        )
        act_bad_lp = torch.stack((act, bad.to(torch.int64), logp_bits), dim=0)
        return act_bad_lp, v_dev, lp_s

    def _serve_fill(
        self,
        ch: Round,
        metas: np.ndarray,
        act: np.ndarray,
        logp: np.ndarray,
        values: np.ndarray | None,
    ) -> None:
        """按 `_serve` 的方式回填 `_serve_queue` 轮次的动作时字段（全部行均为 student 执行）。"""
        rb = ch.rb
        live = metas[:, MC["boot"]] == 0
        rb["v_behav"][:] = 0.0 if values is None else values
        rb["iter"][:] = ch.it
        for k, x in (("action", act), ("logp_behav", logp)):
            rb[k][:] = np.where(live, x, 0)
        rb["actor"][:] = A.ACTOR_STUDENT

    def _teacher_start(
        self, metas: np.ndarray, ch: Chunk, feats: list[Any]
    ) -> tuple[list[int], Callable[[list[np.ndarray | None]], None]]:
        """将各 teacher 的类别 log-probs 计算入队：combat teacher 从行中的 S_ctx 块读取（X-C），
        run teacher 读取 worker 传来的 `featurize_row` 输入。
        返回参与打分的行下标列表（有序），以及一个完成回调，调用该回调会等待结果并将每行
        的 log-probs 写入传入列表的对应槽位。"""
        t = self.teachers
        tt = self.algo.teacher_types
        rows = list(
            zip(
                metas[:, MC["is_combat"]].tolist(),
                metas[:, MC["boot"]].tolist(),
                metas[:, MC["dtype"]].tolist(),
                strict=True,
            )
        )
        ci = [
            i
            for i, (comb, boot, dtype) in enumerate(rows)
            if comb and not boot and t.combat is not None and tt[dtype]
        ]
        ri = [
            i
            for i, (comb, boot, dtype) in enumerate(rows)
            if not comb and not boot and t.run is not None and tt[dtype] and feats[i] is not None
        ]
        ncls = metas[:, MC["n_classes"]]
        jobs: list[tuple[list[int], Callable[[], list[np.ndarray]]]] = []
        if ri:
            args = ([feats[i] for i in ri], [ch.classes(i) for i in ri], [int(ncls[i]) for i in ri])
            start = getattr(t.run, "logp_start", None)
            jobs.append((ri, start(*args) if start else _ready(t.run.logp(*args))))
        if ci:
            start = getattr(t.combat, "logp_rows_start", None)
            rb = dense_batch(ch.rb)  # combat teacher 读取 S_ctx 块的稠密列
            jobs.append((ci, start(rb, ci) if start else _ready(t.combat.logp_rows(rb, ci))))

        def finish(out: list[np.ndarray | None]) -> None:
            for idx, done in jobs:
                for i, lp in zip(idx, done(), strict=True):
                    out[i] = lp

        return sorted(ci + ri), finish

    # ── 数据采集（Collection） ───────────────────────────────────────────

    def _new_stats(self) -> dict[str, Any]:
        return {
            "outcomes": Counter(),
            "ends": [],
            "bad_stamps": [],  # wheel 或 py_src 与 Learner 不一致的 worker 消息
            "runs": 0,
            "run_ends": [],  # 计入统计的 run 的结束记录（供 `by_char_row` 使用）
            "rows_char": Counter(),  # 按角色统计的策略行数（X_CHAR，`row_chars`）
            "practice": 0,
            "practice_cells": Counter(),
            "floor": [],
            "won": 0,
            "bosses": 0,
            "boss2": 0,
            "capped": 0,
            "caps": Counter(),
            "fights": 0,
            "fights_capped": 0,
            "runs_capped": 0,
            "errors": 0,
            "errors_sample": [],
            "error_types": Counter(),  # 错误 segment 的 `error/<type>` 计数
            # 已结束 segment 的汇总计数器（来自结束记录的 `counts`，即环境的
            # `E2ETerminal.counts`）：供 pre-flight 读取上述字段之外的细项。
            "segment_counts": Counter(),
            "reward_mismatch": 0,
            "reward_mismatch_sample": [],
            "f9_checks": 0,
            # 会触发停机的 F9 命中数：除卡死 segment（`_f9_hung`）以外的所有命中。
            "f9_violations": 0,
            "f9_hung_hits": 0,
            "f9_hung_segments": 0,
            "f9_stop_samples": [],
            "f9_tolerated": 0,
            "unknown": 0,
            "rows": 0,
            "boot_rows": 0,
            "rows_type": Counter(),
            # GH #1604/#1606：新增选项类型的出现次数与被选中次数（`_kind_stats`）。
            "opt_kind": Counter(),
            "teacher_rows": 0,
            "agree": Counter(),
            "agree_n": Counter(),
            "batches": 0,
            "batch_rows": 0,
            "fwd_s": 0.0,
            "wait_s": 0.0,
            "recv_s": 0.0,
            "policy_swaps": 0,
        }

    def collect(self) -> dict[str, Any] | None:
        """持续为 worker 提供推理服务，直至累计存储 `iter_decisions` 条新决策。

        若采集过程中收到停止请求（`DONE`、SIGTERM），返回 None。
        """
        cfg = self.cfg
        c = self.n_dispatched
        seed = sampler_seed(cfg.seed, cfg.sampler_seed_offset, c)
        self.gen.manual_seed(seed)
        probe = torch.Generator(device=self.dev_i)
        probe.manual_seed(seed)
        self.draw_log.append((c, seed, torch.rand(4, generator=probe, device=self.dev_i).tolist()))
        st = self._new_stats()
        t0 = time.time()
        r0 = self.source.recv_s
        while self.n_new < cfg.iter_decisions:
            if self._stop_wanted():
                if self.distill_scorer is not None:
                    # 停机会丢弃本次采集的行（不切分、不更新），因此其对应的 shadow 行与
                    # 计数器也一并丢弃，不再打分。
                    self.distill_scorer.discard()
                return None
            if self.packing is not None:  # 上一次切分的共享内存块已拷贝完成：提交更新
                self._pack_done(block=False)
            if self.inflight is not None and not cfg.sync_updates:
                if self._poll(block=False):
                    st["policy_swaps"] += 1
            tw = time.time()
            ready = self.source.ready()
            msgs = [(i, self.source.recv(i)) for i in ready]
            st["wait_s"] += time.time() - tw
            feats: list[Any] = []
            per_src: list[tuple[int, int]] = []
            ends_all: list[dict[str, Any]] = []
            shadow: list[tuple[int, int, Any]] = []  # (起始行, 行数, 载荷)
            metas = _round_meta([m[2] for _i, m in msgs])
            rb = concat([m[4] for _i, m in msgs])
            if len(msgs) == 1 and getattr(self.source, "borrowed", False):
                # 单个 worker 时 `concat` 不会拷贝数据，而启用 `shm_rounds` 时它们只是
                # worker 下一轮即将覆写的共享内存块视图，因此必须显式拷贝。
                rb = {k: np.array(v) for k, v in rb.items()}
            if cfg.compact_rows and not C.is_compact(rb):  # 兼容发送稠密行的 rollout 源
                rb = C.compact_rows(rb)
            ch = Round(rb, metas, c, self.version, self.n_rounds)
            self.n_rounds += 1
            r_prev_all = (
                np.concatenate([np.asarray(m[3], np.float64) for _i, m in msgs])
                if msgs
                else np.zeros(0, np.float64)
            )
            if len(metas) != len(r_prev_all):
                raise RuntimeError(f"round: {len(r_prev_all)} rewards for {len(metas)} metas")
            # 当本轮无 teacher 打分时（`serve_overlap`），先将前向计算与采样入队，
            # 让设备在计算的同时执行下方的 segment 记账与统计：数值完全等价，并隐藏了
            # 原先在等待设备前后执行的每轮 ~3 ms 宿主端开销（#1550）。
            tf = time.time()
            queued = None
            if cfg.serve_overlap and len(metas) and not self._teacher_on():
                queued = self._serve_queue(ch)
            rows = self._store(ch, r_prev_all) if len(metas) else 0
            j0 = 0
            for i, msg in msgs:
                _kind, wid, meta, _r_prev, _rb, ex, ends = msg
                n = len(meta)
                fx = ex.get("feats")
                feats.extend(fx if fx is not None else [None] * n)
                dx = ex.get("distill")
                if dx is not None and self.distill_scorer is not None:
                    shadow.append((j0, n, dx))
                per_src.append((i, n))
                j0 += n
                ends_all.extend(ends)
                if ex.get("stats"):
                    self.workers_stats[str(wid)] = ex["stats"]
                sx = ex.get("stamps")
                if sx is not None and any(sx.get(k) != self.stamps[k] for k in ("wheel", "py_src")):
                    st["bad_stamps"].append({"wid": int(wid), **sx})
            if j0 != ch.n:
                raise RuntimeError(f"round: {j0} metas for {ch.n} rows")
            acts = np.zeros(0, np.int64)
            if rows:
                if queued is None:
                    acts = self._serve(ch, metas, feats, st)
                ds = self.distill_scorer
                if ds is not None:
                    for base, n_msg, dx in shadow:
                        ds.add(ch, base, n_msg, dx)
                    if ds.pending >= ds.flush_rows:
                        ds.flush()
                st["batches"] += 1
                st["batch_rows"] += rows
                live = metas[:, MC["boot"]] == 0
                n_live = int(live.sum())
                st["boot_rows"] += rows - n_live
                st["rows"] += n_live
                if not cfg.mix:
                    st["rows_char"][cfg.character] += n_live
                else:
                    for ci, k in enumerate(np.bincount(row_chars(ch.rb)[live]).tolist()):
                        if k:
                            st["rows_char"][C.CHARACTERS[ci]] += k
                for dt, k in enumerate(np.bincount(metas[live, MC["dtype"]]).tolist()):
                    if k:
                        st["rows_type"][DTYPE_NAMES[dt]] += k
                # 决策时钟计入每一条采集到的策略行，包括后续切分因环境错误而丢弃的
                # segment 中的行（评审意见 LRN-6）。
                self.n_new += n_live
                self.decisions += n_live
            want_feats = bool(
                self.teachers is not None and self.teachers.run is not None and self._teacher_on()
            )
            info = {"decisions": self.decisions, "feats": want_feats}
            logp_np: np.ndarray | None = None
            if queued is not None:  # 此时等待设备完成；优先回复 worker
                act_bad_lp = queued[0].cpu().numpy()
                acts = act_bad_lp[0]
                bad_np = act_bad_lp[1].astype(bool)
                logp_np = act_bad_lp[2].astype(np.int32).view(np.float32)
                if bad_np.any():
                    lp_q = queued[2]
                    self._serve_bad(
                        ch, metas, bad_np, lp_q, lp_q, np.zeros(len(metas), np.int64), []
                    )
                st["fwd_s"] += time.time() - tf
            o = 0
            for i, k in per_src:
                self.source.send(i, ("act", acts[o : o + k].tolist(), info))
                o += k
            if rows and len(acts):
                _kind_stats(ch.rb, metas, acts, st["opt_kind"])
            if queued is not None:
                v_np = None if queued[1] is None else queued[1].cpu().numpy()
                assert logp_np is not None
                self._serve_fill(ch, metas, acts, logp_np, v_np)
            for e in ends_all:
                self._ingest_end(e, st)
            self._ops_tick()
        if self.distill_scorer is not None:
            # 必须在切分前 flush：切分阶段会拷贝行数据（`dispatch`、`pack_rows`）并将
            # held 行移入独立块，此后再写入将丢失。
            self.distill_scorer.flush()
            st["distill"] = self.distill_scorer.take_stats()
        st["collect_s"] = time.time() - t0
        st["recv_s"] = self.source.recv_s - r0
        st["collection"] = c
        st["sampler_seed"] = seed
        return st

    def _store(self, ch: Round, r_prev: Sequence[float] | np.ndarray) -> int:
        """存储本轮各行并挂载到对应 segment：第 `t` 行携带第 `t - 1` 行的 reward
        （`r_prev`，保存在 round 对象中），而第 0 行会开启新的 segment。返回存储的行数。"""
        m = ch.meta
        uids, ts = m[:, MC["uid"]], m[:, MC["t"]]
        bad = np.flatnonzero((ch.rb["run_uid"] != uids) | (ch.rb["t"] != ts))
        if len(bad):
            i = int(bad[0])
            raise RuntimeError(
                f"row {i}: (run_uid, t) disagree with its meta ({int(uids[i])}, {int(ts[i])})"
            )
        segs = self.segs
        ref = self.next_ref
        it = ch.it
        r_prev_l = r_prev.tolist() if isinstance(r_prev, np.ndarray) else r_prev
        cols = (
            uids.tolist(),
            ts.tolist(),
            m[:, MC["boot"]].tolist(),
            m[:, MC["practice"]].tolist(),
            m[:, MC["cell"]].tolist(),
        )
        for i, (uid, t, boot, practice, cell) in enumerate(zip(*cols, strict=True)):
            seg = segs.get(uid)
            if t == 0:
                if seg is not None:
                    raise RuntimeError(f"segment uid {uid} reused")
                seg = segs[uid] = Seg(uid, "practice" if practice else "run", cell)
            else:
                if seg is None or seg.next_t != t or not seg.refs:
                    raise RuntimeError(f"segment {uid}: row {t} out of order")
                seg.r_sum += r_prev_l[i]
            seg.refs.append(ref + i)
            seg.next_t = t + 1
            seg.it = it
            seg.last_boot = bool(boot)
        n = len(cols[0])
        ch.ref0 = ref
        ch.r_prev = (
            r_prev
            if isinstance(r_prev, np.ndarray) and r_prev.dtype == np.float64
            else np.asarray(r_prev, np.float64)
        )
        self.rounds.append(ch)
        self.next_ref = ref + n
        return n

    def _locate(self, refs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """查找 `refs` 中每个 ref 所在的 round（`self.rounds` 的下标）及其在该 round 中的行号。"""
        rounds = self.rounds
        if not len(refs):
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        ref0 = np.fromiter((r.ref0 for r in rounds), np.int64, len(rounds))
        k = np.searchsorted(ref0, refs, side="right") - 1
        if len(rounds) == 0 or int(k.min()) < 0:
            raise RuntimeError(f"stored row ref {int(refs[0])} is in no round")
        i = refs - ref0[k]
        ns = np.fromiter((len(r.meta) for r in rounds), np.int64, len(rounds))
        if bool((i >= ns[k]).any()):
            x = int(refs[np.flatnonzero(i >= ns[k])[0]])
            raise RuntimeError(f"stored row ref {x} is in no round")
        return k, i

    def _ingest_end(self, e: dict[str, Any], st: dict[str, Any]) -> None:
        st["ends"].append(e)
        st["segment_counts"].update({str(k): int(v) for k, v in (e.get("counts") or {}).items()})
        out = e["outcome"]
        st["outcomes"][out] += 1
        st["f9_checks"] += int(e.get("f9_checks", 0))
        hits = int(e.get("f9_violations", 0))
        hung = _f9_hung(e)
        if hung:
            st["f9_hung_hits"] += hits
            st["f9_hung_segments"] += 1
        else:
            st["f9_violations"] += hits
        if hits:
            rec = self._f9_note(e, hung)
            if not hung and len(st["f9_stop_samples"]) < 3:
                st["f9_stop_samples"].append(rec)
        st["f9_tolerated"] += int((e.get("counts") or {}).get("f9/tolerated", 0))
        st["unknown"] += int(e.get("unknown", 0))
        st["fights"] += int(e.get("fights", 0))
        cap = e.get("cap")
        if cap in FIGHT_CAPS:
            st["fights_capped"] += 1
        seg = self.segs.get(e["uid"])
        if hung:
            # 触及步数上限且伴随不变量破坏的卡死战斗：其所有行均不参与训练
            # （切分时按错误 segment 丢弃），也不计入已完成 run。
            if seg is not None:
                seg.error = True
            return
        if out == "error":
            st["errors"] += 1
            if len(st["errors_sample"]) < 3:
                st["errors_sample"].append(str(e.get("error"))[-600:])
            for k, v in (e.get("counts") or {}).items():
                if str(k).startswith("error/"):
                    st["error_types"][str(k)[6:]] += int(v)
            if seg is not None:
                seg.error = True
            return
        if seg is None:  # 未存储过任何行的 segment
            return
        last_t = seg.next_t - 1 if seg.refs else None
        if last_t is None or last_t != int(e["t_last"]):
            raise RuntimeError(f"segment {e['uid']}: end after row {e['t_last']}, have {last_t}")
        if out == "bootstrap":
            if not seg.last_boot:
                raise RuntimeError(f"segment {e['uid']}: a bootstrap end without a bootstrap row")
            seg.boot_end = True
            seg.r_last = 0.0
        else:
            seg.r_last = float(e["r_last"])
            seg.r_sum += seg.r_last
        seg.ended = True
        # 运行时 T4 校验：该 segment 各行 reward 之和须等于环境回报的总 reward。
        if abs(seg.r_sum - float(e.get("total_reward", 0.0))) > 1e-9:
            st["reward_mismatch"] += 1
            if len(st["reward_mismatch_sample"]) < 3:
                st["reward_mismatch_sample"].append(
                    {"uid": seg.uid, "rows": seg.r_sum, "env": e.get("total_reward")}
                )
        if seg.kind == "practice":
            st["practice"] += 1
            st["practice_cells"][str(e.get("cell"))] += 1
            return
        self._pending_run_meta[int(seg.uid)] = (
            0 if e.get("fallback") else int(e.get("seed", 0)),
            int(e.get("floor", 0)),
            int(e.get("act", 1)),
            int(e.get("bosses", 0)),
            int(bool(e.get("reached_boss2"))),
            int(bool(e.get("won"))),
        )
        self.runs_done += 1
        st["runs"] += 1
        st["run_ends"].append(e)
        st["floor"].append(int(e["floor"]))
        st["won"] += int(e["won"])
        st["bosses"] += int(e["bosses"])
        st["boss2"] += int(e["reached_boss2"])
        if out == "capped":
            st["capped"] += 1
            st["caps"][str(cap)] += 1
            if cap in RUN_CAPS:
                st["runs_capped"] += 1
        if len(self.lc_first) < self.cfg.lc_window:
            self.lc_first.append(float(e["floor"]))
        else:
            self.lc_last.append(float(e["floor"]))

    # ── 迭代切分（The Cut） ──────────────────────────────────────────────

    def cut(self) -> CutResult:
        """切分出本次采集的 fresh 表（作为 WP4a `HoldBack.join` 的输入），并返回其行输入位置、
        被丢弃的 segment 以及切分统计。"""
        c = self.n_dispatched
        refs_all: list[int] = []
        ends: list[int] = []  # 结束 segment 的行（按在表中的位置索引）
        boots: list[int] = []  # 仅含 value 的行：practice 结束行、未结束 segment 的末行
        last_r: list[float] = []  # 已结束 segment 末行的 reward，按 `ends` 顺序排列
        drop: list[int] = []
        ast: Counter = Counter()
        for uid in list(self.segs):
            seg = self.segs[uid]
            if seg.error:
                ast["dropped_error_rows"] += len(seg.refs)
                drop.append(uid)
                del self.segs[uid]
                continue
            p = seg.refs
            if seg.ended:
                refs_all.extend(p)
                ends.append(len(refs_all) - 1)
                if seg.boot_end:
                    boots.append(len(refs_all) - 1)
                elif seg.r_last is None:
                    raise RuntimeError(
                        f"segment {uid}: row {seg.next_t - 1} has no reward at the cut"
                    )
                last_r.append(0.0 if seg.r_last is None else seg.r_last)
                del self.segs[uid]
                ast["segments_ended"] += 1
                continue
            if seg.it < c:
                ast["dormant_segments"] += 1
                continue
            refs_all.extend(p)
            boots.append(len(refs_all) - 1)
            seg.refs = [p[-1]]
            ast["segments_open"] += 1
        n = len(refs_all)
        refs = np.fromiter(refs_all, np.int64, n)
        rounds = self.rounds
        k, i = self._locate(refs)
        got = _round_cols(rounds, k, i)
        done = np.zeros(n, bool)
        done[ends] = True
        boot = np.zeros(n, bool)
        boot[boots] = True
        # 每行的 reward 随该 segment 的下一行（即此处紧随其后的那一行）到达；
        # 已结束 segment 的末行使用其自身 reward，bootstrap 行 reward 为 0。
        reward = np.zeros(n, np.float64)
        reward[:-1] = got.pop("r_prev")[1:]
        reward[ends] = last_r
        reward[boot] = 0.0
        cols = {"reward": reward, "done": done, "bootstrap": boot, "ref": refs, **got}
        cols = {name: cols[name] for name in CUT_COLS}
        # 仅保留仍有已存储行指向的 round：属于未结束或休眠的 segment。
        left = [x for seg in self.segs.values() for x in seg.refs]
        keep = np.unique(self._locate(np.fromiter(left, np.int64, len(left)))[0])
        self.rounds = [rounds[int(j)] for j in keep]
        ast["fresh_rows"] = n
        ast["fresh_bootstrap"] = int(cols["bootstrap"].sum())
        ast["open_segments"] = len(self.segs)
        return cols, (rounds, k, i), drop, dict(ast)

    # ── 向更新阶段移交（Hand-off） ───────────────────────────────────────

    def _learner_state(self) -> dict[str, Any]:
        """返回与所保存 `AlgoState` 对应的 Learner 计数器快照。"""
        return {
            "it": int(self.algo.clocks.it),
            "decisions": int(self.algo.clocks.decisions),
            "runs_done": self.runs_done,
            "version": self.version,
            "next_ref": self.next_ref,
            "elapsed": self.elapsed0 + (time.time() - self.t_session),
            "lc_first": list(self.lc_first),
            "lc_last": list(self.lc_last),
            "totals": dict(self.totals),
            "seed": self.cfg.seed,
            "sampler_seed_offset": self.cfg.sampler_seed_offset,
            "time": float(self.now()),
            "mix": dict(self.cfg.mix) if self.cfg.mix else None,
            "forced": dict(self.cfg.forced) if self.cfg.forced else None,
            "human": dict(self.cfg.human) if self.cfg.human else None,
        }

    def dispatch(self, cst: dict[str, Any], cut: CutResult | None = None) -> None:
        """将本次采集移交给更新阶段。`cut` 为提前调用 `cut()` 得到的切分结果。"""
        tc = time.time()
        fresh, (rounds, fk, fi), drop, ast = cut if cut is not None else self.cut()
        lost = self.algo.hold.drop(self.lost_uids) if self.lost_uids else 0
        ast["held_lost"], self.held_lost = self.held_lost + lost, 0
        drop = sorted(set(drop) | set(self.lost_uids))
        self.lost_uids = []
        if drop:
            self.algo.hold.drop(drop)
        table = self.algo.join(fresh)
        refs = np.asarray(table["ref"], np.int64)
        # 定位表中每行的输入来源：fresh 行在对应 round 中，其余行在 held 行的 chunk 中。
        # 拷贝线程仅读取这些 chunk，不会再有任何代码写入它们（推理仅写入当前正在服务的 round）。
        n = len(refs)
        chunks: list[Chunk] = list(rounds)
        ck = np.full(n, -1, np.int64)
        ci = np.zeros(n, np.int64)
        fr = np.asarray(fresh["ref"], np.int64)
        if len(fr) and n:
            o = np.argsort(fr, kind="stable")
            at = np.minimum(np.searchsorted(fr[o], refs), len(fr) - 1)
            hit = fr[o][at] == refs
            ck[hit], ci[hit] = fk[o[at[hit]]], fi[o[at[hit]]]
        miss = np.flatnonzero(ck < 0)
        held = Held()
        if len(miss):
            h = self.held
            o = np.argsort(h.refs, kind="stable")
            at = np.minimum(np.searchsorted(h.refs[o], refs[miss]), max(0, len(o) - 1))
            ok = h.refs[o][at] == refs[miss] if len(o) else np.zeros(len(miss), bool)
            if h.chunk is None or not bool(ok.all()):
                raise RuntimeError(f"held row ref {int(refs[miss][~ok][0])} has no tokens")
            ck[miss], ci[miss] = len(chunks), h.at[o[at]]
            chunks.append(h.chunk)
            held = Held(h.chunk, refs[miss], h.at[o[at]])
        self.held = held  # 剔除被 drop 掉的那些行
        src = RowRefs(chunks, ck, ci)
        c = self.n_dispatched
        table_uids = set(np.unique(table["run_uid"]).tolist()) if len(table["run_uid"]) else set()
        run_meta = {
            uid: self._pending_run_meta.pop(uid)
            for uid in list(self._pending_run_meta)
            if uid in table_uids
        }
        job: dict[str, Any] = {
            "it": c,
            "n_collected": self.n_new,
            "t_wall": float(self.now()),
            "fresh": fresh,
            "refs": refs,
            "drop_uids": np.asarray(drop, np.int64),
            "run_meta": run_meta,
            "stamps": self.stamps,
            "pack_held": True,  # 由 rank 0 拷贝其 hold-back 保留的行（`_land_held`）
            "owner": os.getpid(),  # 用于命名 rank 0 产出的 held 共享内存块（`rowstore.shm_name`）
        }
        self.n_new = 0
        self.n_dispatched += 1
        ast["held_rows"] = len(refs) - len(fr)
        ast["table_rows"] = len(refs)
        # 每次启动的首张表须在训练前通过填充校验：因此其拷贝内联执行，
        # 未开启 `async_pack` 时所有拷贝亦均内联执行。
        inline = self._fill_pending or not self.cfg.async_pack
        fut: Future = Future()
        if inline:
            fut.set_result(pack_rows(src, table, self.cfg.pack_threads, self.cfg.place_rows))
        else:
            if self._packer is None:
                self._packer = ThreadPoolExecutor(1, thread_name_prefix="e2e-pack")
            fut = self._packer.submit(
                pack_rows, src, table, self.cfg.pack_threads, self.cfg.place_rows
            )
        self.packing = {"fut": fut, "job": job, "cst": cst, "ast": ast}
        # 推理循环在切分上的总耗时：提前切分耗时（`cut_early_s`，在等待更新前完成）
        # 加上此处的 join 与移交耗时。
        ast["cut_s"] = ast.get("cut_early_s", 0.0) + (time.time() - tc)
        if inline:
            self._pack_done(block=True)

    def _collect_garbage(self) -> None:
        """每隔 `gc_every` 次迭代执行一次全量垃圾回收（`manual_gc`）；下条 stats 行会记录
        其耗时（未触发回收的迭代记为 0）。"""
        self._gc_n += 1
        if self._gc_n % max(1, int(self.cfg.gc_every)):
            self._gc_last = {"gc_s": 0.0, "gc_found": 0}
            return
        t = time.time()
        found = gc.collect()
        self._gc_last = {"gc_s": time.time() - t, "gc_found": found}

    def _pack_done(self, *, block: bool) -> bool:
        """在上次切分的行块拷贝完成后提交对应更新（`block` 为 True 时阻塞等待拷贝完成）。
        已发出的行随后指向该块，从而释放其原推理 round 与上一个 held 块。返回是否提交了更新。"""
        pk = self.packing
        if pk is None or (not block and not pk["fut"].done()):
            return False
        self.packing = None
        tw = time.time()
        shm, layout, pack_s = pk["fut"].result()
        ast = pk["ast"]
        ast["pack_s"] = pack_s
        ast["pack_wait_s"] = time.time() - tw
        try:
            blk = ShmChunk(shm, layout)
        except BaseException:
            shm.unlink()
            raise
        fill = None
        if self._fill_pending:
            try:
                fill = self._fill_check(fill_sample(blk))
            except BaseException:
                blk.unlink()
                raise
        job = pk["job"]
        job["shm"], job["layout"] = shm.name, layout
        self.inflight = {"job": job, "block": blk, "cst": pk["cst"], "ast": ast, "fill": fill}
        ast["submit_t"] = time.time()
        self.updater.submit(job)
        return True

    def _fill_check(self, rb: dict[str, np.ndarray]) -> dict[str, Any]:
        """对照 `--filled` 校验表的填充事件（A4）：若检出在任意样本上均成立的确定性问题，
        触发 FILL_MISMATCH；若当前表结论未定，则留待下一张表继续检查。
        resume 的首张表之前已丢弃全部 held 行，因此该表完全由本次启动产生的新行构成。"""
        from . import fillcheck as FC

        try:
            fc = FC.check(rb, self.cfg.filled)
            bad = fc.definite()
        except C.SchemaError as e:
            fc, bad = None, (str(e),)
        summary = fc.summary() if fc is not None else ""
        if bad:
            self._guard(
                "FILL_MISMATCH",
                "; ".join(bad),
                filled=sorted(self.cfg.filled),
                summary=summary,
            )
        assert fc is not None
        self._fill_pending = fc.inconclusive
        print(f"[e2e] fill check{' (inconclusive)' if fc.inconclusive else ''}: {summary}")
        return {"ok": fc.ok, "inconclusive": fc.inconclusive, "summary": summary}

    def _poll(self, block: bool) -> bool:
        tw = time.time()
        res = self.updater.poll(block)
        if res is None:
            return False
        inf, self.inflight = self.inflight, None
        assert inf is not None
        # 推理循环等待本次更新的耗时（已就绪时为 0），以及从提交到此处的墙钟总耗时
        # （包含各 rank 计算与进程间移交）。
        inf["ast"]["poll_wait_s"] = time.time() - tw if block else 0.0
        inf["ast"]["update_wall_s"] = time.time() - inf["ast"].pop("submit_t", tw)
        # 各 rank 已使用完毕，该块随 `inf` 退出（hold-back 保留的行已在 rank 0 的副本中，
        # 见 `_land_held`）。随后进入复用池（`recycle_blocks`）或立即 unlink 并解除映射。
        if self.cfg.recycle_blocks:
            inf["block"].retire()
        else:
            inf["block"].unlink()
        t0 = time.time()
        held = _map_held(res.get("held"))  # 映射 rank 0 拷贝的 held 行块；其名称随即 unlink
        map_s = time.time() - t0
        if res.get("nonfinite"):
            self._nan(res, inf)
        before = int(self.algo.clocks.decisions)
        self.net_inf.load_state_dict({k: torch.from_numpy(v) for k, v in res["net"].items()})
        self.net_inf.refresh_serve_cache()
        self.version += 1
        self.algo = A.AlgoState.from_dict(res["algo"])
        t1 = time.time()
        self._land_held(held, res.get("held"), inf)
        inf["ast"]["held_land_s"] = map_s + (time.time() - t1)  # Learner 落地 held 行的耗时
        self._log(inf, res)
        self._save_due(before, int(self.algo.clocks.decisions))
        return True

    def _land_held(
        self, ch: ShmChunk | None, held: Mapping[str, Any] | None, inf: Mapping[str, Any]
    ) -> None:
        """将本次更新保留的 held 行设为当前 held 行，指向 rank 0 的拷贝块
        （`ch`：按顺序对应本次更新行块中的 `held["pos"]` 行）。"""
        self.held = Held()
        if ch is not None:
            assert held is not None
            pos = np.asarray(held["pos"], np.int64)
            self.held = Held(ch, np.asarray(inf["job"]["refs"], np.int64)[pos])
        hold = self.algo.hold.cols["ref"] if len(self.algo.hold) else np.zeros(0, np.int64)
        got = self.held.refs
        if not np.array_equal(np.sort(got), np.sort(np.asarray(hold, np.int64))):
            raise RuntimeError(
                f"rank 0 copied {len(got)} held rows, the hold-back keeps {len(hold)}"
            )

    # ── 状态保存（States） ───────────────────────────────────────────────

    def _save_due(self, before: int, after: int) -> None:
        cfg = self.cfg
        pins = []
        if ckpt.crossed(before, after, cfg.pin_every):
            pins.append("milestone")
        pins += [r for r, at in self.k_gates if before < at <= after]
        if self.sd.p(OC.PIN_REQUEST).exists():
            pins.append("request")
        job = {
            "state": ckpt.crossed(before, after, cfg.state_every),
            "full": ckpt.crossed(before, after, cfg.full_every),
            "slim": ckpt.crossed(before, after, cfg.slim_every),
            "pins": pins,
        }
        if job["state"] or job["full"] or job["slim"] or pins:
            self.save(**job)
        if "request" in pins:
            self.sd.p(OC.PIN_REQUEST).unlink(missing_ok=True)

    def save(
        self,
        *,
        state: bool = False,
        full: bool = False,
        slim: bool = False,
        pins: Sequence[str] = (),
    ) -> list[str]:
        """指令 rank 0 写出所请求的各类状态文件。状态中不包含 held 行的输入数据：
        因为 resume 时会丢弃所有 held 行（`HoldBack.resume`）。"""
        job: dict[str, Any] = {
            "state": state,
            "full": full,
            "slim": slim,
            "pins": list(pins),
            "save_dir": str(self.sd.root),
            "full_keep": self.cfg.full_keep,
            "learner_state": self._learner_state(),
            "stamps": self.stamps,
            "format": STATE_FORMAT,
            "held": None,
        }
        written = self.updater.save(job)
        if written:
            print(f"[e2e] saved {', '.join(os.path.basename(p) for p in written)}", flush=True)
        return written

    # ── 停机、安全守卫与日志 ─────────────────────────────────────────────

    def _stop_wanted(self, *, every_s: float = 1.0) -> bool:
        now = time.time()
        if not self._stop_req and now - self._t_done >= every_s:
            self._t_done = now
            if self.sd.p(OC.DONE).exists():
                self._stop_req = "DONE"
        return bool(self._stop_req)

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._stop_req = signal.Signals(signum).name

    def _nan(self, res: dict[str, Any], inf: dict[str, Any]) -> None:
        rec = {
            "it": int(inf["job"]["it"]),
            "decisions": int(self.algo.clocks.decisions + inf["job"]["n_collected"]),
            "what": list(res["nonfinite"]),
            "sampler_seed_offset": self.cfg.sampler_seed_offset,
            "time": OC.utc_now_iso(),
        }
        OC.atomic_write_text(self.sd.p(OC.NAN_RECORD), json.dumps(rec) + "\n")
        raise NanStop(json.dumps(rec))

    def _f9_note(self, e: dict[str, Any], hung: bool) -> dict[str, Any]:
        """将触发 F9 命中的 segment 追加写入 `ops/f9_hits.jsonl`：记录 seed、cell 及
        首批违规文本以便复现。`dropped` 标明其是否属于卡死 segment（`_f9_hung`）。"""
        rec = {
            "time": time.time(),
            "it": int(self.n_dispatched),
            "dropped": bool(hung),
            "hits": int(e.get("f9_violations", 0)),
            "checks": int(e.get("f9_checks", 0)),
            **{k: e.get(k) for k in ("uid", "seed", "kind", "cell", "outcome", "cap", "steps")},
            **{k: e.get(k) for k in ("rows", "floor", "act", "wheel")},
            "samples": list(e.get("f9_samples") or []),
            "counts": e.get("counts"),
        }
        try:
            p = Path(self.sd.p(OC.F9_HITS))
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a", encoding="utf-8") as f:
                f.write(json.dumps(_jsonable(rec)) + "\n")
        except OSError as ex:  # 磁盘满不得掩盖 F9 命中：告警文件中仍会携带该信息
            print(f"[learner] f9_hits.jsonl not written: {ex}", flush=True)
        return rec

    def _guard(self, name: str, reason: str, **details: Any) -> None:
        OC.write_alarm(self.sd.root, name, writer="learner", reason=reason, **details)
        raise GuardStop(name, reason)

    def _worker_mismatch(self, ends: list[dict[str, Any]]) -> tuple[str | None, str | None]:
        from ppo.wheel_guard import worker_source_mismatch, worker_wheel_mismatch

        return (
            worker_wheel_mismatch(ends, self.stamps["wheel"]) or None,
            worker_source_mismatch(ends, self.stamps["py_src"]) or None,
        )

    def _stats_row(self, inf: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        cst, ast = inf["cst"], inf["ast"]
        ast.update(self._gc_last)
        ust = res["stats"]
        now = time.time()
        floor = cst["floor"]
        lr = {g: float(ust[f"lr_{g}"]) for g in self.algo.cfg.base_lrs()}
        nan = math.nan

        def num(x: Any) -> float:
            return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else nan

        row = {
            # ── ops contract 规范字段（ops_contract.STATS_FIELDS） ──
            "it": int(self.algo.clocks.it),
            "decisions": int(self.algo.clocks.decisions),
            "time": now,
            "pid": os.getpid(),
            "dec_per_s": cst["rows"] / max(1e-9, now - self._t_row),
            "epochs": int(self.cfg.epochs),
            "staleness": {
                "mean": ust.get("staleness_mean", 0.0),
                "max": ust.get("staleness_max", 0),
                "fresh_mean": ust.get("staleness_fresh_mean", 0.0),
                "fresh_max": ust.get("staleness_fresh_max", 0),
            },
            "kl": dict(ust.get("kl_t") or {}),
            "clipfrac": {"all": num(ust.get("clipfrac"))},
            "is_tails": dict(ust.get("is_tails") or {}),
            "entropy": dict(ust.get("ent_norm_t") or {}),
            "value_ev": {"combat": num(ust.get("ev_combat")), "run": num(ust.get("ev_run"))},
            "agreement": {k: cst["agree"][k] / v for k, v in cst["agree_n"].items() if v},
            "lambda_ks": float(ust["lam_ks"]),
            "beta": {"combat": float(ust["beta_combat"]), "ooc": float(ust["beta_ooc"])},
            "lr": lr,
            "lr_closed_form": closed_form_lr(ust, self.algo.cfg),
            "caps": {
                "fights": cst["fights"],
                "fights_capped": cst["fights_capped"],
                "runs": cst["runs"],
                "runs_capped": cst["runs_capped"],
            },
            "f9": {
                "checked": cst["f9_checks"],
                "hits": cst["f9_violations"],
                "tolerated": cst["f9_tolerated"],
                "hung_hits": cst["f9_hung_hits"],
                "hung_segments": cst["f9_hung_segments"],
            },
            "losses": {
                "policy": num(ust.get("ploss")),
                "value": num(ust.get("vloss")),
                "ks": num(ust.get("ks_loss")),
                "total": num(ust.get("loss_total")),
            },
            "grad_norm": num(ust.get("gradnorm_mean")),
            "nonfinite": int(bool(res.get("nonfinite"))),
            "sampler_seed_offset": int(self.cfg.sampler_seed_offset),
            "wheel_mismatch": cst.get("wheel_mismatch"),
            "source_mismatch": cst.get("source_mismatch"),
            "stamps": dict(self.stamps),
            # ── 更新阶段统计 ──
            "update": {k: v for k, v in ust.items() if k not in _ROW_UPDATE_KEYS},
            # ── 采集阶段统计 ──
            "collection": cst["collection"],
            "sampler_seed": cst["sampler_seed"],
            "runs_done": self.runs_done,
            "collect_s": cst["collect_s"],
            "fwd_s": cst["fwd_s"],
            "wait_s": cst["wait_s"],
            "recv_s": cst["recv_s"],
            "policy_swaps": cst["policy_swaps"],
            "batch_mean": cst["batch_rows"] / max(1, cst["batches"]),
            "rows": cst["rows"],
            "boot_rows": cst["boot_rows"],
            "rows_type": dict(cst["rows_type"]),
            "opt_kind": dict(cst["opt_kind"]),
            "teacher_rows": cst["teacher_rows"],
            "runs": cst["runs"],
            "practice_segments": cst["practice"],
            "practice_cells": dict(cst["practice_cells"]),
            "floor_mean": float(np.mean(floor)) if floor else nan,
            "win": cst["won"] / max(1, cst["runs"]),
            "bosses_per_run": cst["bosses"] / max(1, cst["runs"]),
            "reached_boss2": cst["boss2"],
            "outcomes": dict(cst["outcomes"]),
            "capped": cst["capped"],
            "cap_reasons": dict(cst["caps"]),
            "errors": cst["errors"],
            "errors_sample": cst["errors_sample"],
            "error_types": dict(cst["error_types"]),
            "segment_counts": dict(cst["segment_counts"]),
            "reward_mismatch": cst["reward_mismatch"],
            "reward_mismatch_sample": cst["reward_mismatch_sample"],
            "unknown": cst["unknown"],
            "assembly": ast,
            "totals": dict(self.totals),
            "workers": self.workers_stats if self.workers_stats else None,
        }
        # GH #1197：按角色细分的同类指标（单角色 lane 只有一条记录），以及全角色 lane
        # 当前调度下的非 Ironclad 占比（`mix.mix_share`）。
        row["by_char"] = by_char_row(
            cst["run_ends"], default=self.cfg.character, rows_char=cst["rows_char"], update=ust
        )
        if self.cfg.forced:  # GH #1541：按卡牌统计强制卡组 run 的结果
            from .forced import forced_stats

            row["forced"] = forced_stats(cst["run_ends"])
        if self.cfg.human:  # 按起始 Act 统计人类开局 run 的结果
            from .human import human_stats

            row["human"] = human_stats(cst["run_ends"])
        if self.cfg.mix:
            from .mix import MixCfg, mix_share

            row["mix_share"] = mix_share(row["decisions"], MixCfg.from_dict(self.cfg.mix))
        if cst.get("distill") is not None:
            # GH #1197 "acting"：推理时蒸馏 teacher 与 worker 侧 shadow 环境的统计
            # （各 segment 的 `distill/*` 计数器随其结束记录到达）。
            sc = cst["segment_counts"]
            d = dict(cst["distill"])
            d.update(
                {
                    "shadow_rows": int(sc.get("distill/shadow_rows", 0)),
                    "desync": int(sc.get("distill/desync", 0)),
                    "shadow_error": int(sc.get("distill/shadow_error", 0)),
                    "shadow_tok_error": int(sc.get("distill/shadow_tok_error", 0)),
                }
            )
            row["distill"] = d
            row["distill_desyncs"] = d["desync"] + d["shadow_error"]
        if self.lc_applied is not None:
            row["lc_verdict_pass"] = self.lc_applied
        if inf.get("fill") is not None:
            row["fill_check"] = inf["fill"]
        self.workers_stats = {}
        return row

    def _log(self, inf: dict[str, Any], res: dict[str, Any]) -> None:
        cst = inf["cst"]
        ust = res["stats"]
        for k in ("runs", "capped", "errors", "unknown", "f9_violations", "fights"):
            self.totals[k] += cst[k]
        row = self._stats_row(inf, res)
        self._t_row = row["time"]
        row = _jsonable(row)
        with open(self.sd.p(OC.STATS), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.stats_rows.append(row)
        lr_in = f"in {row['lr']['input']:.2e} " if "input" in row["lr"] else ""
        print(
            f"[e2e] it {row['it']} {ust['phase']} dec {row['decisions']:,} "
            f"{row['dec_per_s']:.0f}/s runs {row['runs']} floor {row['floor_mean']} "
            f"win {row['win']:.3f} vloss {row['losses']['value']} "
            f"ploss {row['losses']['policy']} kl {ust.get('probe_kl')} "
            f"ev {row['value_ev']['combat']}/{row['value_ev']['run']} "
            f"ep {ust['epochs_run']} m {ust['kl_m']:.2f} lr {ust['lr_trunk']:.2e} {lr_in}"
            f"rows {ust['rows_trained']} held {ust['rows_held']} upd {ust['rank_s']:.1f}s",
            flush=True,
        )
        errs = self.lr_watch.check(ust)
        if errs:
            self._guard("LR_CLOSED_FORM", json.dumps({"it": ust["it"], "problems": errs}))
        if cst["f9_violations"] > OC.F9_MAX_HITS:
            self._guard(
                "F9_INVARIANT",
                json.dumps({"it": ust["it"], "violations": cst["f9_violations"]}),
                samples=_jsonable(cst["f9_stop_samples"]),
            )

    def _ops_tick(self) -> None:
        now = time.time()
        cfg = self.cfg
        if now - self._t_hb >= cfg.heartbeat_s:
            hb = {
                "time": now,
                "pid": os.getpid(),
                "it": self.n_dispatched,
                "decisions": self.decisions,
            }
            OC.atomic_write_text(self.sd.p(OC.HEARTBEAT), json.dumps(hb) + "\n")
            self._t_hb = now
        tp = self._tp
        if now - tp["t"] >= cfg.throughput_s:
            row = {
                "time": now,
                "pid": os.getpid(),
                "decisions": self.decisions,
                "rate": (self.decisions - tp["decisions"]) / (now - tp["t"]),
                "it": self.n_dispatched,
                "open_segments": len(self.segs),
                "held_rows": len(self.held),
                "evals_running": len(self.evals),
            }
            with open(self.sd.p(OC.THROUGHPUT), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            self._tp = {"t": now, "decisions": self.decisions, "wait": 0.0}
        if now - self._t_evals >= 5.0:
            self._t_evals = now
            self._evals_tick()

    # ── 评测调度（ops contract 第 8 条） ─────────────────────────────────

    def _evals_tick(self) -> None:
        sd, cfg = self.sd, self.cfg
        for rid, (p, path) in list(self.evals.items()):
            rc = p.poll()
            if rc is None:
                continue
            req = OC.read_json(path) or {}
            done = sd.p(OC.EVAL_DONE)
            done.mkdir(parents=True, exist_ok=True)
            res = OC.read_json(Path(str(req["out"])) / "result.json") if req.get("out") else None
            extra = {k: v for k, v in res.items() if k not in req} if isinstance(res, dict) else {}
            rec = {**req, **extra, "rc": rc, "finished": OC.utc_now_iso(), "out": req.get("out")}
            OC.atomic_write_text(done / f"{rid}.json", json.dumps(rec, indent=1) + "\n")
            path.unlink(missing_ok=True)
            del self.evals[rid]
        if sd.p(OC.EVALS_PAUSE).exists():
            self._stop_evals(requeue=True)
            return
        if not cfg.eval_cmd:
            q = sd.p(OC.EVAL_QUEUE)
            if not self._eval_note and q.is_dir() and any(q.glob("*.json")):
                print("[e2e] eval requests queued; no --eval-cmd to run them", flush=True)
                self._eval_note = True
            return
        if self.evals:
            return
        q = sd.p(OC.EVAL_QUEUE)
        reqs = sorted(q.glob("*.json")) if q.is_dir() else []
        if not reqs:
            return
        running = sd.p(OC.EVAL_RUNNING)
        running.mkdir(parents=True, exist_ok=True)
        src = reqs[0]
        dst = running / src.name
        try:
            src.rename(dst)  # 原子认领该评测请求
        except OSError:
            return
        req = OC.read_json(dst) or {}
        rid = str(req.get("id") or src.stem)
        out = sd.p(f"evals/out/{rid}")
        out.parent.mkdir(parents=True, exist_ok=True)
        fields = {
            "request": str(dst),
            "state": req.get("state", ""),
            "variant": req.get("variant", "raw"),
            "panel": req.get("panel", ""),
            "n": req.get("n", 0),
            "seed_start": req.get("seed_start", 0),
            "max_procs": req.get("max_procs", OC.EVAL_MAX_PROCS),
            "out": str(out),
        }
        req["out"] = str(out)
        OC.atomic_write_text(dst, json.dumps(req, indent=1) + "\n")
        nice = int(req.get("nice", OC.EVAL_NICE))
        if cfg.eval_cmd == "builtin":
            line = [sys.executable, "-m", "ppo.e2e.eval_runner", str(dst), "--out", str(out)]
            cmd = eval_argv(line, nice, cfg.eval_args)
        else:
            cmd = eval_argv(cfg.eval_cmd.format(**fields), nice)
        if out.is_dir():
            (out / "result.json").unlink(missing_ok=True)  # 重跑时仅保留本次产出的结果
        log = open(str(out) + ".log", "a", encoding="utf-8")
        env = {**os.environ, **OC.WORKER_THREAD_ENV}  # 评测进程同样按 worker 限制线程数
        p = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
        )
        log.close()
        self.evals[rid] = (p, dst)

    def _stop_evals(self, *, requeue: bool) -> None:
        for rid, (p, path) in list(self.evals.items()):
            if p.poll() is None:
                stop_group(p, kill=False)
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    stop_group(p, kill=True)
                    p.wait()
            if requeue and path.exists():
                q = self.sd.p(OC.EVAL_QUEUE)
                q.mkdir(parents=True, exist_ok=True)
                path.rename(q / path.name)
            del self.evals[rid]

    # ── 学习检查（Learning Check，plan §7） ──────────────────────────────

    def learning_check(self) -> dict[str, Any]:
        cfg = self.cfg
        first, last = self.lc_first, list(self.lc_last)
        rows = []
        p = self.sd.p(OC.STATS)
        if p.exists():
            with open(p, encoding="utf-8") as f:
                rows = [json.loads(x) for x in f if x.strip()]
        ev_stat = lc_combat_ev(rows)
        ev = ev_stat["median"]
        # 回滚丢弃过的 NaN 仍须导致检查不通过：因此也一并检查归档的 orphan 行。
        po = self.sd.p(OC.STATS_ORPHAN)
        parked = []
        if po.exists():
            parked = list(OC.iter_jsonl(po.read_text(encoding="utf-8").splitlines()))
        nan = any(r.get("nonfinite") for r in [*rows, *parked])
        full = len(first) >= cfg.lc_window and len(last) >= cfg.lc_window
        gain = float(np.mean(last) - np.mean(first)) if (first and last) else math.nan
        return {
            "pass": bool(full and gain >= cfg.lc_margin and ev > cfg.lc_ev and not nan),
            "window": cfg.lc_window,
            "complete": full,
            "first_runs": len(first),
            "last_runs": len(last),
            "first_mean": float(np.mean(first)) if first else math.nan,
            "last_mean": float(np.mean(last)) if last else math.nan,
            "gain": gain,
            "margin": cfg.lc_margin,
            "ev_combat": ev,  # 门控统计量：lc_combat_ev 的中位数
            "ev_combat_rows": ev_stat["rows"],
            "ev_combat_last5": ev_stat["last5_mean"],
            "ev_min": cfg.lc_ev,
            "nan": nan,
            "decisions": int(self.algo.clocks.decisions),
            "it": int(self.algo.clocks.it),
            "stamps": self.stamps,
        }

    # ── 主训练循环 ───────────────────────────────────────────────────────

    def _limit(self) -> str:
        """返回当前应结束运行的原因（"" 表示继续运行）。"""
        cfg = self.cfg
        if self.algo.clocks.decisions >= self.algo.cfg.budget_decisions:
            return "budget"
        if cfg.max_iters > 0 and self.n_dispatched >= cfg.max_iters:
            return "max_iters"
        if cfg.max_wall_s > 0 and time.time() - self.t_session >= cfg.max_wall_s:
            return "max_wall_s"
        return ""

    def _check_batch(self, cst: dict[str, Any]) -> None:
        """拒绝由其他 wheel 或源码版本的 worker 参与采集的批次（检查其消息 stamps 或
        segment 结束记录）：在该批次进入训练前触发 ALARM。"""
        wheel, src = self._worker_mismatch(cst["ends"] + cst["bad_stamps"])
        cst["wheel_mismatch"], cst["source_mismatch"] = wheel, src
        if wheel:
            self._guard("WHEEL_MISMATCH", wheel)
        if src:
            self._guard("SOURCE_MISMATCH", src)

    def train(self) -> str:
        """持续运行直至耗尽预算、触发上限或收到停止信号；返回结束原因。"""
        cfg = self.cfg
        rec = _jsonable(
            asdict(cfg)
            | {
                "stamps": self.stamps,
                "resumed_from": self.resumed_from,
                "teachers": self.teacher_provenance(),
                # 蒸馏 teacher 配置（不写入 stamps：`stamps.teacher` 专指重启规则校验的
                # combat teacher）。
                "distill": {
                    k: v for k, v in self.algo.cfg.to_dict().items() if k.startswith("distill_")
                },
            }
        )
        OC.atomic_write_text(self.sd.p("cfg.json"), json.dumps(rec, indent=1) + "\n")
        old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        with contextlib.suppress(ValueError):  # 非主线程时忽略（如单元测试）
            for s in old:
                signal.signal(s, self._on_signal)
        self.start()
        self._t_row = time.time()
        why = ""
        gc_was = gc.isenabled()
        if cfg.manual_gc:
            gc.disable()  # 改为每迭代由 `_collect_garbage` 手动触发
        try:
            while not why:
                why = self._limit()
                if why or self._stop_wanted(every_s=0.0):
                    break
                cst = self.collect()
                if cst is None:
                    break
                self._check_batch(cst)
                # 在等待更新完成之前先做切分：切分仅读取 segments，不受更新落地影响，
                # 因此切分耗时被隐藏在更新等待时间内，不额外增加迭代总时长（#1550）。
                tc = time.time()
                cut = self.cut()
                cut[3]["cut_early_s"] = time.time() - tc
                self._pack_done(block=True)  # 若上次切分的更新尚未提交，等待并提交之
                if self.inflight is not None:
                    self._poll(block=True)
                self.dispatch(cst, cut)
                # 及时释放 cut 引用：否则其引用的行会让本次更新的共享内存块一直保持映射，
                # 直到下一次切分（晚于更新落地）。
                del cut
                if cfg.manual_gc:
                    self._collect_garbage()
                if cfg.sync_updates:
                    self._pack_done(block=True)
                    self._poll(block=True)
            self._pack_done(block=True)
            if self.inflight is not None:
                self._poll(block=True)
            why = why or self._limit() or self._stop_req or "stopped"
            pins = ["final"] if why in ("budget", "max_iters", "max_wall_s") else []
            self.save(state=True, full=False, slim=bool(pins), pins=pins)
            if cfg.mode == "learning_check":
                verdict = self.learning_check()
                OC.atomic_write_text(
                    self.sd.p("learning_check.json"), json.dumps(_jsonable(verdict), indent=1)
                )
                print(f"[e2e] learning check: {json.dumps(_jsonable(verdict))}", flush=True)
            if why in ("budget", "max_iters", "max_wall_s"):
                OC.write_done(
                    self.sd.root,
                    why,
                    by="learner",
                    it=int(self.algo.clocks.it),
                    decisions=int(self.algo.clocks.decisions),
                )
        finally:
            if gc_was:
                gc.enable()
            self.stop()
            with contextlib.suppress(ValueError):
                for s, h in old.items():
                    signal.signal(s, h)
        print(f"[e2e] stopped: {why}", flush=True)
        return why


# ── 状态中的 held 行与统计工具 ──────────────────────────────────────────


#: stats 行中已放到其他字段（`kl`、`entropy`、`by_char`）的更新统计键。
_ROW_UPDATE_KEYS = ("kl_t", "ent_norm_t", "ent_norm_ct", "kl_ct", "vloss_c")
#: 按角色统计 boss 胜率与死亡分布时覆盖的 Act 编号。
ACTS = (1, 2, 3)


#: `_kind_stats` 统计的选项类型：POTION_TARGET（GH #1604），以及药水弹窗的
#: USE_POTION_OOC 与 DISCARD_POTION（GH #1606）。
KIND_STATS: Final = {"potion_target": 5, "use_potion_ooc": 54, "discard_potion": 55}


def _kind_stats(rb: Any, metas: np.ndarray, acts: np.ndarray, out: Counter) -> None:
    """在一轮的有效（live）行中，统计提供各 `KIND_STATS` 选项的行数（`<name>_offered`）
    以及选中它们的行数（`<name>_chosen`）。"""
    live = metas[:, MC["boot"]] == 0
    nc = np.asarray(rb["n_classes"], np.int64)
    kinds = np.asarray(rb["cls_kind"], np.int64)
    off = np.concatenate(([0], np.cumsum(nc)))
    chosen = kinds[off[:-1] + np.minimum(acts, np.maximum(nc - 1, 0))]
    row_of = np.repeat(np.arange(len(nc)), nc)
    for name, k in KIND_STATS.items():
        offered = np.zeros(len(nc), bool)
        offered[row_of[kinds == k]] = True
        out[f"{name}_offered"] += int((offered & live).sum())
        out[f"{name}_chosen"] += int(((chosen == k) & live & (nc > 0)).sum())


def _ratio(k: float, n: float) -> float:
    return k / n if n > 0 else math.nan


def run_char_stats(ends: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """根据单个角色计入统计的 run 结束记录汇总其对局结果（GH #1197）。

    对每个 Act k，`boss_win_act<k>` 为该 Act 的 boss 胜率（胜场 / 场次）。由于环境按
    整局 run 而非按 Act 统计 boss 战（`fights/boss`、`fights_won/boss`），在 Act k
    结束的 run 必然在前 k - 1 个 Act 各打赢了一场 boss，其余 boss 战均归属 Act k
    （Act 3 有两场，即双 boss）。`deaths_act<k>` 为在 Act k 阵亡的 run 占比（触及上限的
    capped run 算败局但不算阵亡）；`elite_win` 为精英战胜率（胜场 / 场次）。无对应战斗
    或 run 时比率记为 NaN。"""
    n = len(ends)
    fought = Counter()
    won = Counter()
    deaths = Counter()
    elite = [0, 0]
    for e in ends:
        c = e.get("counts") or {}
        act = min(int(e.get("act") or 0), ACTS[-1])  # 超出 Act 3（v0.111.0 中不存在）：归入 Act 3
        bf, bw = int(c.get("fights/boss", 0)), int(c.get("fights_won/boss", 0))
        for k in ACTS:
            if k < act:
                fought[k] += 1
                won[k] += 1
            elif k == act:
                fought[k] += max(0, bf - (k - 1))
                won[k] += max(0, bw - (k - 1))
        if e.get("outcome") == "lost":
            deaths[act] += 1
        elite[0] += int(c.get("fights/elite", 0))
        elite[1] += int(c.get("fights_won/elite", 0))
    floors = [float(e["floor"]) for e in ends]
    out = {
        "runs": n,
        "win": _ratio(sum(bool(e.get("won")) for e in ends), n),
        "floor_mean": float(np.mean(floors)) if floors else math.nan,
        "bosses_per_run": _ratio(sum(int(e.get("bosses", 0)) for e in ends), n),
    }
    for k in ACTS:
        out[f"boss_win_act{k}"] = _ratio(won[k], fought[k])
    out["elite_win"] = _ratio(elite[1], elite[0])
    for k in ACTS:
        out[f"deaths_act{k}"] = _ratio(deaths[k], n)
    return out


def by_char_row(
    run_ends: Sequence[Mapping[str, Any]],
    *,
    default: str,
    rows_char: Mapping[str, int],
    update: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """构造 stats 行的 `by_char` 字段（GH #1197）：按角色汇总本迭代计入统计的 run 的
    `run_char_stats`（未注明 `character` 的结束记录归入 `default`）、该角色在采集策略行
    中的占比 `share`，以及更新阶段在该角色行上按决策类型统计的归一化 `entropy`、`kl` 和
    value loss `vloss`。本迭代有对应行或 run 的角色都会生成一条记录。"""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for e in run_ends:
        by.setdefault(str(e.get("character") or default), []).append(e)
    ent = update.get("ent_norm_ct") or {}
    kl = update.get("kl_ct") or {}
    vl = update.get("vloss_c") or {}
    rows = sum(rows_char.values())
    chars = [c for c in C.CHARACTERS if c in by or rows_char.get(c) or c in ent or c in vl]
    return {
        c: {
            **run_char_stats(by.get(c, [])),
            "entropy": dict(ent.get(c) or {}),
            "kl": dict(kl.get(c) or {}),
            "vloss": float(vl.get(c, math.nan)),
            "share": _ratio(rows_char.get(c, 0), rows),
        }
        for c in chars
    }


def park_orphan_stats(stats: Path, orphan: Path, it: int) -> int:
    """将 `stats` 中迭代号大于 `it` 的行（以及末尾截断行）移至 `orphan`。

    每条 stats 行在更新完成后、状态写出前追加写入，而 state.pt 每 `state_every` 条决策
    才保存一次（启动时为 5M，即 ~38 次 131,072 决策的迭代），因此进程被强杀或回滚后，
    resume 所用状态之后的迭代（最多 ~38 次）仍会留在 stats 中，恢复后又会以相同 `it`
    重新写入。所有基于行窗口的规则（driver 的 CAPS、E1_REVERT、HELD_ROW_LEAK，以及
    learning_check 和 pre-flight 计数）都会重复读取这些行。调用本函数后，文件内的 `it`
    严格唯一且递增。被移出的行会先追加写入 `orphan` 并执行 fsync，再原子覆写 `stats`，
    因此即使中途被强杀也只会造成 orphan 中重复，绝不丢失记录。返回移动的行数。"""
    if not stats.is_file():
        return 0
    keep: list[str] = []
    park: list[str] = []
    for line in stats.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:  # 截断的末行：下次追加会拼接到它后面
            park.append(line)
            continue
        n = row.get("it") if isinstance(row, dict) else None
        orphaned = isinstance(n, int) and not isinstance(n, bool) and n > it
        (park if orphaned else keep).append(line)
    if not park:
        return 0
    with open(orphan, "a", encoding="utf-8") as f:
        f.write("".join(x + "\n" for x in park))
        f.flush()
        os.fsync(f.fileno())
    OC.atomic_write_text(stats, "".join(x + "\n" for x in keep))
    return len(park)


def lost_runs(algo: A.AlgoState) -> list[int]:
    """返回所有 held 行所属的 run 列表：resume 时即全部 run，因为未结束的 segment 会随
    旧会话的 worker 一起消失，且其 uid 不会再次出现。"""
    return sorted({int(x) for x in algo.hold.cols["run_uid"]}) if len(algo.hold) else []


#: 填充校验单次读取的最大行数（`fill_sample`）。
FILL_SAMPLE_ROWS = 65536


def fill_sample(blk: Chunk) -> Mapping[str, np.ndarray]:
    """提取供填充校验读取的行样本。稠密表直接返回整块视图；紧凑表需为校验构造稠密矩阵，
    因此等间隔抽样至多 `FILL_SAMPLE_ROWS` 行（65,536 行转为稠密格式约 ~2 GB）；
    校验检出的均为在任意样本上必然成立的问题（`fillcheck`）。"""
    if not C.is_compact(blk.rb):
        return blk.rb
    idx = np.arange(0, blk.n, max(1, -(-blk.n // FILL_SAMPLE_ROWS)), dtype=np.int64)
    return dense_batch(blk.rb if len(idx) == blk.n else take(blk, idx))


def held_from_state(h: dict[str, Any] | None, compact: bool | None = None) -> Held:
    """按 ref 还原完整状态中携带的 held 行输入（`update.held_blob`）。
    `compact` 指定目标行布局（`Cfg.compact_rows`；None 表示保持原布局），使以另一种
    布局保存的状态能够与本次启动的行拼接。"""
    if not h:
        return Held()
    rb = {k: v.numpy() for k, v in h["rows"].items()}
    if compact is not None and compact != C.is_compact(rb):
        rb = C.compact_rows(rb) if compact else C.dense_rows(rb)
    ch = Chunk(rb)
    refs = h["refs"].numpy().tolist()
    if len(refs) != ch.n:
        raise UsageError(f"held rows: {len(refs)} refs for {ch.n} rows")
    return Held(ch, refs)


def pack_rows(
    src: Sequence[tuple[Chunk, int]] | RowRefs,
    table: Mapping[str, np.ndarray],
    threads: int = 1,
    place: bool = False,
) -> tuple[shared_memory.SharedMemory, dict[str, Any], float]:
    """构建一次切分的更新行块：用 `threads` 个线程将 `src`（按拼接表顺序排列的行）拷贝进
    单个 `SharedMemory` 块——按表顺序重排（`rowstore.gather_to_shm`），或当 `place` 为
    True 时按 chunk 原样放置并附带行映射表（`rowstore.place_to_shm`、`Cfg.place_rows`）；
    随后将拼接表的逐行字段覆写进去（`table_to_rows`），并返回共享内存对象、布局及拷贝
    墙钟耗时。本函数仅读取 `src` 中的 chunk 和 `table`，因此可安全运行在切分后台线程中。"""
    t0 = time.time()
    shm, layout = (place_to_shm if place else gather_to_shm)(src, threads=threads)
    try:
        rb = batch_from_shm(shm, layout)
        table_to_rows(rb, table)
        del rb
    except BaseException:
        shm.unlink()
        with contextlib.suppress(BufferError):
            shm.close()
        raise
    return shm, layout, time.time() - t0


def table_to_rows(rb: dict[str, np.ndarray], table: Mapping[str, np.ndarray]) -> None:
    """将拼接表的逐行值原地写入行批次 `rb`。SCHEMA.md revision 2（section 9.1）采用了
    WP4a 的标志位约定：`bootstrap` 标记仅含 value 的行，包括切分边界行（下一迭代会再次
    入库）以及同时置位 `done` 的 practice segment 结束行；单独的 `done` 表示普通终止行。
    bootstrap 行的 reward 为 0（切分边界行的 reward 归属其下次入库）。动作时字段、
    run uid、`t` 及 cell 也均取自 `table`；各 rank 会自行重建表（`algo.join`）并基于
    表中的值执行训练。"""
    # 直接放置块（`rowstore.place_to_shm`）：表的第 `i` 行位于块内第 `at[i]` 行。
    at: Any = rb.get(ROW_OF, ...)
    if (len(rb["n_tok"]) if at is ... else len(at)) != len(table["ref"]):
        raise RuntimeError("the row batch and the table have different lengths")
    boot = np.asarray(table["bootstrap"], bool)
    for k in ("reward", "done", "bootstrap"):
        if rb[k].dtype != C.FIELDS[k].dtype:
            raise RuntimeError(f"row batch field {k} is {rb[k].dtype}, not {C.FIELDS[k].dtype}")
    rb["reward"][at] = np.where(boot, 0.0, np.asarray(table["reward"], np.float64))
    rb["done"][at] = np.asarray(table["done"], bool)
    rb["bootstrap"][at] = boot
    for k in ("actor", "logp_behav", "action", "iter", "v_behav", "run_uid", "t", "cell"):
        rb[k][at] = np.asarray(table[k]).astype(rb[k].dtype)


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ── 命令行接口（CLI） ────────────────────────────────────────────────────


def _add_cfg_args(p: argparse.ArgumentParser) -> None:
    d = Cfg(save_dir="")
    p.add_argument(OC.FLAG_SAVE_DIR, dest="save_dir", required=True)
    p.add_argument(OC.FLAG_RESUME, dest="resume", default="", help="a full state to resume from")
    p.add_argument(OC.FLAG_SEED_OFFSET, dest="sampler_seed_offset", type=int, default=0)
    p.add_argument("--updater", default="process", choices=("process", "local"))
    for f in dataclasses.fields(Cfg):
        if f.name in ("save_dir", "resume", "sampler_seed_offset"):
            continue
        val = getattr(d, f.name)
        flag = "--" + f.name.replace("_", "-")
        if isinstance(val, bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=val)
        elif isinstance(val, (int, float, str)):
            p.add_argument(flag, type=type(val), default=val)
        else:
            p.add_argument(flag, type=json.loads, default=val, help="JSON")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ppo.e2e.learner", description=__doc__.split("\n")[0]
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    _add_cfg_args(sub.add_parser(OC.LEARNER_SUBCOMMAND, help="train a lane"))
    ex = sub.add_parser("export", help="write one variant of a state as a WP4b net checkpoint")
    ex.add_argument("--state", required=True)
    ex.add_argument("--variant", default="raw", help="raw, ema0996, ema0999")
    ex.add_argument("--out", required=True)
    return p


def cfg_from_args(args: argparse.Namespace) -> Cfg:
    return Cfg(
        **{f.name: getattr(args, f.name) for f in dataclasses.fields(Cfg) if hasattr(args, f.name)}
    )


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    if args.cmd == "export":
        from .update import export_variant

        print(export_variant(args.state, args.variant, args.out))
        return OC.EXIT_OK
    try:
        cfg = cfg_from_args(args)
        learner = Learner(cfg, updater=args.updater, argv=[sys.argv[0], *argv])
        learner.train()
    except UsageError as e:
        print(f"[e2e] refused: {e}", file=sys.stderr, flush=True)
        return OC.EXIT_USAGE
    except NanStop as e:
        print(f"[e2e] non-finite update, nothing saved: {e}", file=sys.stderr, flush=True)
        return OC.EXIT_NAN
    except GuardStop as e:
        print(f"[e2e] guard: {e}", file=sys.stderr, flush=True)
        return OC.EXIT_HUMAN
    return OC.EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
