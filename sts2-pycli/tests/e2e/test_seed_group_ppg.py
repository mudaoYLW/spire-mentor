"""Unit tests for same-seed group RLOO control variate, zero-init OOC aux heads,
and NaN-safe lightweight OOC PPG KL anchoring."""

from __future__ import annotations

import numpy as np
import torch
from ppo.e2e import actors
from ppo.e2e import algo as A
from ppo.e2e import update as U
from ppo.e2e.net import E2ENet, NetConfig, to_batch
from ppo.e2e.tokens import Tok, row_batch


def test_group_seeds_dispenses_exact_groups_without_worker_collision() -> None:
    cfg = {"run_seed_base": 1_000_000, "start_it": 5, "n_envs": 80}
    g0 = actors._group_seeds(cfg, wid=0, group=4)
    g1 = actors._group_seeds(cfg, wid=1, group=4)
    s0 = [next(g0) for _ in range(12)]
    s1 = [next(g1) for _ in range(12)]
    assert s0[0] == s0[1] == s0[2] == s0[3]
    assert s0[4] == s0[5] == s0[6] == s0[7]
    assert s0[0] != s0[4] != s0[8]
    assert set(s0).isdisjoint(set(s1))


def _make_run_rows(
    uid: int,
    rewards: list[float],
    is_combat: list[bool],
    *,
    done_last: bool = True,
    boot_last: bool = False,
) -> dict[str, np.ndarray]:
    n = len(rewards)
    done = np.zeros(n, bool)
    done[-1] = done_last
    boot = np.zeros(n, bool)
    boot[-1] = boot_last
    return {
        "run_uid": np.full(n, uid, np.int64),
        "t": np.arange(n, dtype=np.int64),
        "is_combat": np.asarray(is_combat, bool),
        "dtype": np.where(is_combat, 0, 3).astype(np.int64),
        "reward": np.asarray(rewards, np.float64),
        "done": done,
        "bootstrap": boot,
        "actor": np.full(n, A.ACTOR_STUDENT, np.int64),
    }


def _cat_tables(tables: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = tables[0].keys()
    return {k: np.concatenate([tb[k] for tb in tables]) for k in keys}


def test_seed_group_holdback_preserves_terminal_return_and_releases_atomically() -> None:
    """An ended full run held for same-seed siblings must:
    1) train its combat rows immediately,
    2) hold its OOC rows with exact folded reward + terminal done=True,
    3) release together with its sibling once count == seed_group with bit-exact target."""
    hb = A.HoldBack(hold_iters=4)
    # Iter 0: run 1 (seed=777) ends on a combat row (reward +1.0); sibling run 2 not finished yet.
    r1 = _make_run_rows(uid=1, rewards=[0.0, 0.2, 0.0, 0.8], is_combat=[False, True, False, True])
    t0 = hb.join(r1)
    v0 = np.array([0.3, 0.5, 0.6, 0.7], np.float64)
    # Reference immediate release (seed_group=1)
    ret_ref = A.compute_returns(t0, v0, lam_r=0.985, hold_iters=4, seed_group=1)
    # Grouped release (seed_group=2): run 1 has only 1 ended run for seed 777 -> hold its OOC rows!
    seeds0 = np.full(len(v0), 777, np.int64)
    ret0 = A.compute_returns(t0, v0, lam_r=0.985, hold_iters=4, seed_group=2, run_seeds=seeds0)
    # Combat rows trained immediately; OOC rows held.
    assert ret0.trained.tolist() == [False, True, False, True]
    assert ret0.held.tolist() == [True, False, True, False]
    hb.carry(t0, ret0)
    assert len(hb) == 2
    assert hb.cols["done"].tolist() == [False, True]

    # Iter 1: sibling run 2 (same seed=777) finishes!
    r2 = _make_run_rows(uid=2, rewards=[0.0, -0.5, 0.0, 0.1], is_combat=[False, True, False, True])
    t1 = hb.join(r2)
    v1 = np.array([0.3, 0.6, 0.3, 0.4, 0.2, 0.1], np.float64)
    seeds1 = np.full(len(v1), 777, np.int64)
    ret1 = A.compute_returns(t1, v1, lam_r=0.985, hold_iters=4, seed_group=2, run_seeds=seeds1)
    assert ret1.trained.all()
    assert not ret1.held.any()
    # Run 1's OOC GAE & target after carry must match immediate release bit-for-bit!
    assert np.allclose(ret1.adv[:2], ret_ref.adv[[0, 2]], atol=1e-12)
    assert np.allclose(ret1.target[:2], ret_ref.target[[0, 2]], atol=1e-12)


def test_seed_group_holdback_safety_valve_releases_at_hold_iters() -> None:
    hb = A.HoldBack(hold_iters=2)
    r1 = _make_run_rows(uid=10, rewards=[0.0, 1.0], is_combat=[False, True])
    t0 = hb.join(r1)
    seeds0 = np.array([999, 999], np.int64)
    ret0 = A.compute_returns(t0, np.array([0.2, 0.5]), hold_iters=2, seed_group=4, run_seeds=seeds0)
    assert ret0.held.tolist() == [True, False]
    hb.carry(t0, ret0)

    # Iter 1 (age=1 < 2): still held
    empty_fresh = _make_run_rows(uid=99, rewards=[0.1], is_combat=[True])
    t1 = hb.join(empty_fresh)
    seeds1 = np.array([999, 0], np.int64)
    ret1 = A.compute_returns(t1, np.array([0.2, 0.0]), hold_iters=2, seed_group=4, run_seeds=seeds1)
    assert ret1.held[0]
    hb.carry(t1, ret1)

    # Iter 2 (age=2 >= hold_iters): released by safety valve!
    t2 = hb.join(_make_run_rows(uid=100, rewards=[0.1], is_combat=[True]))
    seeds2 = np.array([999, 0], np.int64)
    ret2 = A.compute_returns(t2, np.array([0.2, 0.0]), hold_iters=2, seed_group=4, run_seeds=seeds2)
    assert ret2.trained[0] and not ret2.held[0]

    # Group-level safety valve: younger sibling (age=0) sharing seed=999 with an overdue sibling
    # (age=2) must release together atomically so both keep RLOO pairing!
    hb2 = A.HoldBack(hold_iters=2)
    r_old = _make_run_rows(uid=20, rewards=[0.0, 1.0], is_combat=[False, True])
    t_a = hb2.join(r_old)
    ret_a = A.compute_returns(
        t_a, np.array([0.2, 0.5]), hold_iters=2, seed_group=4, run_seeds=np.array([555, 555])
    )
    hb2.carry(t_a, ret_a)
    t_b = hb2.join(_make_run_rows(uid=21, rewards=[0.1], is_combat=[True]))
    ret_b = A.compute_returns(
        t_b, np.array([0.2, 0.0]), hold_iters=2, seed_group=4, run_seeds=np.array([555, 0])
    )
    hb2.carry(t_b, ret_b)
    r_young = _make_run_rows(uid=22, rewards=[0.0, -0.5], is_combat=[False, True])
    t_c = hb2.join(r_young)
    ret_c = A.compute_returns(
        t_c,
        np.array([0.2, 0.3, 0.4]),
        hold_iters=2,
        seed_group=4,
        run_seeds=np.array([555, 555, 555]),
    )
    assert ret_c.trained.all() and not ret_c.held.any()

    # Restart seed stride: resuming at start_it=10 does not replay start_it=0 seeds
    g_init = actors._group_seeds({"run_seed_base": 1_000_000, "start_it": 0, "n_envs": 80}, 0, 4)
    g_res = actors._group_seeds({"run_seed_base": 1_000_000, "start_it": 10, "n_envs": 80}, 0, 4)
    s_init = [next(g_init) for _ in range(400)]
    s_res = [next(g_res) for _ in range(40)]
    assert len(set(s_init)) == 100 and len(set(s_res)) == 10
    assert set(s_init).isdisjoint(set(s_res))


def test_seed_group_rloo_reduces_variance_and_preserves_target() -> None:
    rng = np.random.default_rng(123)
    tables = []
    vals = []
    seeds = []
    uid = 1
    for s in range(1, 31):
        luck = float(rng.normal(0.0, 0.8))
        for _ in range(4):
            skill = float(rng.normal(0.0, 0.3))
            r_end = luck + skill
            tables.append(
                _make_run_rows(uid=uid, rewards=[0.0, 0.0, r_end], is_combat=[False, False, False])
            )
            vals.append(np.array([0.0, 0.0, 0.0], np.float64))
            seeds.append(np.full(3, s, np.int64))
            uid += 1
    tb = _cat_tables(tables)
    v = np.concatenate(vals)
    sd = np.concatenate(seeds)
    ret = A.compute_returns(tb, v, lam_r=1.0, seed_group=4, run_seeds=sd)
    target_before = ret.target.copy()

    adj, st = A.seed_group_rloo(tb, ret, sd, alpha=-1.0)
    assert st["groups"] == 30
    assert st["runs"] == 120
    assert st["rows"] == 360
    assert st["corr"] > 0.70
    assert 0.5 < st["alpha"] <= 1.0
    assert st["var_red"] > 0.50
    assert float(np.var(adj)) < 0.5 * float(np.var(ret.adv))
    # Critic targets remain strictly untouched!
    assert np.array_equal(ret.target, target_before)
    # Strict leave-one-out independence: perturbing run 0's own reward changes its own adj by
    # exactly delta (its own control variate does not depend on itself at fixed alpha=1.0).
    adj_fix, _ = A.seed_group_rloo(tb, ret, sd, alpha=1.0)
    ret_pert = A.Returns(
        adv=ret.adv.copy(),
        target=ret.target,
        trained=ret.trained,
        pi=ret.pi,
        held=ret.held,
        dormant=ret.dormant,
        overdue=ret.overdue,
        boot_w=ret.boot_w,
        succ=ret.succ,
        order=ret.order,
    )
    ret_pert.adv[:3] += 2.5
    adj_pert, _ = A.seed_group_rloo(tb, ret_pert, sd, alpha=1.0)
    assert np.allclose(adj_pert[:3] - adj_fix[:3], 2.5, atol=1e-12)


def test_value_module_vhs_and_zero_init_aux_head_gradients() -> None:
    from ppo.e2e import contracts as C
    from ppo.e2e.net import to_packed
    from ppo.e2e.tokens import N_CAT, N_CONT

    cfg = NetConfig(dim=32, n_heads=2, ffn=64, n_layers=1, value_layers=1)
    net = E2ENet(cfg)
    cat = np.tile(C._ABSENT_CAT, (4, 1)).astype(np.int16)
    cont = np.zeros((4, N_CONT), np.float16)
    assert cat.shape == (4, N_CAT)
    tok = Tok(
        is_combat=False,
        dtype=3,
        cat=cat,
        cont=cont,
        sec=np.array([0, 1, 2, 3], np.int8),
        tok_flags=np.array([0, 0, 1, 1], np.uint8),
        mem_tok=np.array([2, 3], np.uint16),
        mem_class=np.array([0, 1], np.uint16),
        cls_tok=np.array([2, 3], np.uint16),
        cls_kind=np.array([0, 0], np.uint8),
    )
    rb = row_batch([tok, tok], run_uid=[1, 2], t=[0, 0])
    b = to_batch(rb, torch.device("cpu"))
    pb = to_packed(C.compact_rows(rb), torch.device("cpu"))

    # Default forward keeps NetOut strictly 5-field
    out0 = net(b)
    out0_p = net.forward_packed(pb)
    assert len(out0) == 5 and len(out0_p) == 5

    # forward_with_vhs / forward_packed_with_vhs: logits/value bit-identical, v_hs exposed [2, 32]
    out1, vhs1 = net.forward_with_vhs(b)
    out1_p, vhs1_p = net.forward_packed_with_vhs(pb)
    assert vhs1.shape == (2, 32) and vhs1_p.shape == (2, 32)
    assert torch.equal(out0.logits, out1.logits)
    assert torch.equal(out0.value, out1.value)
    assert torch.equal(out0_p.logits, out1_p.logits)
    assert torch.equal(out0_p.value, out1_p.value)
    assert torch.allclose(vhs1, vhs1_p, atol=1e-5)

    # Zero-init aux_head yields finite loss and backprops into aux_head & ValueModule
    aux_head = torch.nn.Linear(32, 3)
    torch.nn.init.zeros_(aux_head.weight)
    torch.nn.init.zeros_(aux_head.bias)
    mask = torch.tensor([True, True])
    tgt = torch.tensor([[0.5, 1.0, 0.0], [1.0, 1.0, 1.0]])
    loss_sum, cnt = U.Rank._run_aux_loss(vhs1_p, aux_head, mask, tgt)
    assert cnt == 2 and torch.isfinite(loss_sum)
    loss_sum.backward()
    assert aux_head.weight.grad is not None and torch.isfinite(aux_head.weight.grad).all()
    assert aux_head.bias.grad is not None and float(aux_head.bias.grad.abs().sum()) > 0.0

    # Verify NaN-safe PPG KL backward with ragged n_classes (2 vs 5)
    logits = torch.randn(2, 5, requires_grad=True)
    nc = torch.tensor([2, 5], dtype=torch.int64)
    cm = A.class_mask(nc, 5)
    new_lp = torch.log_softmax(logits.masked_fill(~cm, A.NEG), dim=-1)
    new_lp_safe = torch.where(cm, new_lp, torch.zeros_like(new_lp))
    delta = torch.tensor([[0.6, -0.6, 0.0, 0.0, 0.0], [0.5, -0.4, 0.3, -0.2, 0.0]])
    with torch.no_grad():
        old_lp_src = torch.log_softmax((logits.detach() + delta).masked_fill(~cm, A.NEG), dim=-1)
        old_lp = torch.where(cm, old_lp_src, torch.zeros_like(old_lp_src))
        old_p = torch.where(cm, old_lp.exp(), torch.zeros_like(old_lp))
    kl = (old_p * (old_lp - new_lp_safe)).sum(-1).sum()
    assert torch.isfinite(kl) and float(kl.detach()) > 0.0
    kl.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_dead_held_pruning_bit_exact_returns() -> None:
    """Zeroing values of held OOC rows not read by any trained row must match full values bit-for-bit."""
    hb = A.HoldBack(hold_iters=4)
    # Run 1 (open): OOC -> Combat -> OOC -> OOC -> Combat (boot)
    r1 = _make_run_rows(
        uid=1,
        rewards=[0.0, 0.1, 0.0, 0.0, 0.0],
        is_combat=[False, True, False, False, True],
        done_last=False,
        boot_last=True,
    )
    # Run 2 (ended but held for sibling seed=42): OOC -> OOC -> Combat (done)
    r2 = _make_run_rows(
        uid=2,
        rewards=[0.0, 0.0, 1.0],
        is_combat=[False, False, True],
        done_last=True,
        boot_last=False,
    )
    tb = hb.join(_cat_tables([r1, r2]))
    rng = np.random.default_rng(7)
    v_full = rng.uniform(-0.5, 1.0, size=len(tb["reward"]))
    seeds = np.array([0, 0, 0, 0, 0, 42, 42, 42], np.int64)
    masks = A.compute_returns(
        tb, np.zeros_like(v_full), hold_iters=4, seed_group=4, run_seeds=seeds
    )
    ref = A.compute_returns(tb, v_full, hold_iters=4, seed_group=4, run_seeds=seeds)

    comb_all = np.asarray(tb["is_combat"], bool)
    run_uids = np.asarray(tb["run_uid"], np.int64)
    need_other = np.zeros(len(v_full), bool)
    c_succ = masks.succ[masks.trained & comb_all]
    c_succ_ok = c_succ[c_succ >= 0]
    if len(c_succ_ok):
        need_other[c_succ_ok] = True
    tr_r_uids = np.unique(run_uids[masks.trained & ~comb_all])
    if len(tr_r_uids):
        need_other |= np.isin(run_uids, tr_r_uids)
    kept_mask = masks.trained | (need_other & ~masks.dormant)
    # Confirm at least 3 dead held OOC rows were pruned!
    assert int((~kept_mask).sum()) >= 3

    v_pruned = np.where(kept_mask, v_full, 0.0)
    got = A.compute_returns(tb, v_pruned, hold_iters=4, seed_group=4, run_seeds=seeds)
    assert np.array_equal(got.trained, ref.trained)
    assert np.array_equal(got.held, ref.held)
    assert np.array_equal(got.adv[ref.trained], ref.adv[ref.trained])
    assert np.array_equal(got.target[ref.trained], ref.target[ref.trained])
    assert np.array_equal(got.boot_w[ref.trained], ref.boot_w[ref.trained])


def test_seed_group_rloo_bucketed_multi_act() -> None:
    """Multi-act runs (>=16 OOC steps) use per-progress-bucket centered alpha:
    strong early alpha_b (high var_red), near-zero late alpha_b (no noise/mean shift)."""
    rng = np.random.default_rng(77)
    tables = []
    vals = []
    seeds = []
    uid = 1
    n_steps = 40
    for s in range(1, 41):
        seed_luck = float(rng.normal(0.0, 0.9))
        for _ in range(4):
            early_noise = float(rng.normal(0.0, 0.25))
            late_noise = float(rng.normal(0.0, 0.6))
            rewards = [0.0] * n_steps
            rewards[-1] = seed_luck + early_noise + late_noise
            # Critic learns seed_luck by step 16 (perfect V_late = seed_luck), so late
            # advantages carry only uncorrelated late_noise while early advantages carry seed_luck.
            v_run = np.zeros(n_steps, np.float64)
            v_run[16:] = seed_luck
            tables.append(_make_run_rows(uid=uid, rewards=rewards, is_combat=[False] * n_steps))
            vals.append(v_run)
            seeds.append(np.full(n_steps, s, np.int64))
            uid += 1
    tb = _cat_tables(tables)
    v = np.concatenate(vals)
    sd = np.concatenate(seeds)
    ret = A.compute_returns(tb, v, lam_r=1.0, seed_group=4, run_seeds=sd)

    adj, st = A.seed_group_rloo(tb, ret, sd, alpha=-1.0)
    assert "buckets" in st
    b = st["buckets"]
    assert b["b0_neow"]["alpha"] > 0.50 and b["b0_neow"]["var_red"] > 0.40
    assert b["b1_a1"]["alpha"] > 0.50 and b["b1_a1"]["var_red"] > 0.40
    assert b["b2_a12"]["alpha"] < 0.20
    assert b["b3_a23"]["alpha"] < 0.20
    # Overall variance reduction strictly beats unbucketed (no late-bucket noise injection)
    assert st["var_red"] > 0.25
    # Centering per bucket guarantees bucket mean advantage is strictly preserved
    late_mask = np.asarray(tb["t"], np.int64) >= 31
    assert abs(float(adj[late_mask].mean()) - float(ret.adv[late_mask].mean())) < 1e-10
