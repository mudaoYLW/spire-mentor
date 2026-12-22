"""Tests for the "route-relic" fill event: all-screen route context/next-hop
preview (`ROUTE_CTX` / `ROUTE_NEXT`) and OOC relic 4-dim counters (`SCTX_RELIC_COLS`)."""

from __future__ import annotations

import numpy as np
import pytest
from ppo.e2e import contracts as C
from ppo.e2e import eval_runner, factory, fillcheck, net, tokens
from ppo.e2e.env import E2EEnv
from ppo.e2e.rsenv import RsE2EEnv

EXPECTED_SCHEMA_SHA256 = "7afdc933284d80e400138267d46e51e2625a3ff09671d1028b131300c09f7f79"


def test_schema_sha256_unchanged_and_sections_aliased() -> None:
    assert C.schema_sha256() == EXPECTED_SCHEMA_SHA256
    assert C.SEC["ROUTE_CTX"] == C.SEC["RES_59"]
    assert C.SEC["ROUTE_NEXT"] == C.SEC["RES_60"]
    assert C.FILL_ROUTE_RELIC in C.FILL_EVENTS
    assert C.SEC["ROUTE_CTX"] not in C.RESERVED_SECTIONS
    assert C.SEC["ROUTE_NEXT"] not in C.RESERVED_SECTIONS


def test_check_serving_and_eval_runner_route_relic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(factory.ROUTE_RELIC_ENV, raising=False)
    stamps = {
        "schema_sha256": C.schema_sha256(),
        "vocab_sha256": "x",
        "filled": [C.FILL_ROUTE_RELIC],
    }
    with pytest.raises(net.SchemaMismatch, match=factory.ROUTE_RELIC_ENV):
        net.check_serving(stamps, where="test")
    monkeypatch.setenv(factory.ROUTE_RELIC_ENV, "1")
    net.check_serving(stamps, where="test")
    assert ["--set-env", f"{factory.ROUTE_RELIC_ENV}=1"] == eval_runner.fill_set_env(
        {factory.ROUTE_RELIC_ENV: "1"}
    )


def test_python_rust_bit_exact_and_fillcheck(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("STS2_E2E_ASCENSION", "10")
    monkeypatch.setenv(factory.DECK_SELECT_ENV, "1")
    monkeypatch.setenv(factory.RUN_HISTORY_ENV, "1")
    monkeypatch.setenv(factory.CHARS_ENV, "1")
    monkeypatch.setenv(factory.ROUTE_RELIC_ENV, "1")

    n_combat = 0
    n_map = 0
    n_nonmap_ooc = 0
    rows: list[dict[str, np.ndarray]] = []

    for seed in (160000017, 160000018, 160000019):
        py_env = E2EEnv(seed)
        rs_env = RsE2EEnv(seed)
        dp = py_env.reset()
        dr = rs_env.reset()
        for step_i in range(120):
            if py_env.done or rs_env.done:
                break
            tp = tokens.encode(dp, priv=True)
            tr = dr.tok
            assert int(tp.dtype) == int(tr.dtype)
            assert bool(tp.is_combat) == bool(tr.is_combat)
            assert np.array_equal(tp.sec, tr.sec), f"seed {seed} step {step_i} sec mismatch"
            assert np.array_equal(tp.tok_flags, tr.tok_flags), f"step {step_i} flags mismatch"
            assert np.array_equal(tp.cat, tr.cat), f"step {step_i} cat mismatch"
            assert np.array_equal(tp.cont, tr.cont), f"step {step_i} cont mismatch"
            assert np.array_equal(tp.pool_tok, tr.pool_tok), f"step {step_i} pool_tok mismatch"
            assert np.array_equal(tp.pool_vid, tr.pool_vid), f"step {step_i} pool_vid mismatch"
            assert np.array_equal(tp.pool_w, tr.pool_w), f"step {step_i} pool_w mismatch"

            has_rctx = bool((tr.sec == C.SEC["ROUTE_CTX"]).any())
            n_rnext = int((tr.sec == C.SEC["ROUTE_NEXT"]).sum())
            assert has_rctx
            if tr.is_combat:
                n_combat += 1
            elif int(tr.dtype) == C.DT["MAP"]:
                n_map += 1
                assert n_rnext == 0
            else:
                n_nonmap_ooc += 1
                assert 0 <= n_rnext <= C.MAX_ROUTE_NEXT

            rb = tokens.row_batch([tr], run_uid=[seed], t=[dr.row])
            C.validate_row_batch(rb)
            C.compact_rows(rb, verify=True)
            rows.append(rb)

            choice = 0
            dp = py_env.step(choice)
            dr = rs_env.step(choice)

    assert n_combat >= 100
    assert n_map > 0
    assert n_nonmap_ooc > 0

    full_rb = C.concat_row_batches(rows)
    fc_ok = fillcheck.check(
        full_rb,
        filled=[
            "WP-ENG-1",
            "content-prior",
            C.FILL_CHARS,
            C.FILL_DECK_SELECT,
            C.FILL_RUN_HISTORY,
            C.FILL_ROUTE_RELIC,
        ],
    )
    assert fc_ok.ok, fc_ok.problems

    # Without declaring route-relic, fillcheck must reject stray ROUTE_* tokens.
    fc_stray = fillcheck.check(
        full_rb,
        filled=[
            "WP-ENG-1",
            "content-prior",
            C.FILL_CHARS,
            C.FILL_DECK_SELECT,
            C.FILL_RUN_HISTORY,
        ],
    )
    assert not fc_stray.ok
    assert any(C.FILL_ROUTE_RELIC in f for f in fc_stray.problems)


def test_ooc_relic_counters_python_rust_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """OOC RELIC tokens carry R_CTR/R_HAS/R_WAX/R_MELT iff route-relic is enabled,
    matching Python and Rust bit-for-bit."""
    monkeypatch.setenv("STS2_E2E_ASCENSION", "10")
    monkeypatch.setenv(factory.DECK_SELECT_ENV, "1")
    monkeypatch.setenv(factory.RUN_HISTORY_ENV, "1")
    monkeypatch.setenv(factory.ROUTE_RELIC_ENV, "1")

    rm = factory.new_run(160000017)
    rm.debug_set_loadout(relics=[*rm.relics(), "PEN_NIB"])
    states = rm.relic_states()
    assert any(s["id"] == "PEN_NIB" and s["counter"] is not None for s in states)

    py_env = E2EEnv(160000017, rm=rm)
    rs_env = RsE2EEnv(160000017, rm=rm)
    dp = py_env.reset()
    dr = rs_env.reset()
    assert not dp.is_combat and not dr.is_combat
    tp = tokens.encode(dp, priv=False)
    tr = dr.tok
    assert np.array_equal(tp.sec, tr.sec)
    assert np.array_equal(tp.cat, tr.cat)
    assert np.array_equal(tp.cont, tr.cont)
    rel_mask_on = tr.sec == C.SEC["RELIC"]
    assert rel_mask_on.any()
    assert np.any(tr.cont[rel_mask_on][:, C.SCTX_C["R_HAS"]] > 0.5)

    # Off mode must keep OOC RELIC SCTX_RELIC_COLS strictly zero.
    monkeypatch.delenv(factory.ROUTE_RELIC_ENV, raising=False)
    py_off = E2EEnv(160000017, rm=rm)
    rs_off = RsE2EEnv(160000017, rm=rm)
    tp_off = tokens.encode(py_off.reset(), priv=False)
    tr_off = rs_off.reset().tok
    assert np.array_equal(tp_off.cont, tr_off.cont)
    rel_mask = tr_off.sec == C.SEC["RELIC"]
    assert rel_mask.any()
    assert np.count_nonzero(tr_off.cont[rel_mask][:, list(C.SCTX_RELIC_COLS)]) == 0
