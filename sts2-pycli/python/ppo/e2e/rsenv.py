"""`E2EEnv` on the Rust training env (`sts2_rs.E2eTrainEnv`, GH #1097 speed).

`RsE2EEnv` is `env.E2EEnv` as the rollout worker drives it, with the env loop,
its bookkeeping (rewards, counters, fights, the action log, practice captures,
the F9 draw) and the tokenizer (`tokens.encode(d, rare=rare, priv=True)`) in
Rust: `sts2-e2e/src/train.rs` ports `E2EEnv`'s control flow line by line and
`sts2-e2e/src/tokens.rs` the tokenizer. The lockstep check
(`ppo.e2e.rsenv_lockstep`) holds the two to the same rows, rewards,
counters, captures, F9 states and tokens.

What stays in Python, here: the construction-time build checks, the F9 check
bodies (run on the post-action states the Rust env samples, in order, with
the env's own `InvariantChecker`), the practice capture callback, the run
fingerprint and the `E2ETerminal` the learner and the action log read.

Not supported (refused at construction): a shared `EnvConfig.f9` checker
(its draws would interleave across envs) and `EnvConfig.tokenizer`. The
decisions carry no `run_obs`, so the run teacher's features
(`actors.run_teacher_features`) are not available: the learner refuses
`--rust-env` with a run-teacher schedule at startup.

Two deliberate differences from `E2EEnv`: the process build selection
(`factory.require_selection`, half of `factory.check_fight`) is checked once
at construction rather than at every fight start (the Rust env checks the
other half, the combat state's build, at every fight start); and at most
`sts2_rs` `F9_QUEUE_MAX` sampled states are kept per `reset`/`step` call, the
rest counted `f9/dropped` (a hung fight driven to the step cap inside one
call would otherwise hold thousands of run copies).
"""

from __future__ import annotations

import collections
from typing import Any

import numpy as np
import sts2_client

from . import contracts as C
from . import factory
from .env import (
    _SEGMENT_SERIAL,
    RUN,
    Capture,
    E2ETerminal,
    EnvConfig,
    NoActions,
    Segment,
    _build_run,
    check_campaign_run,
    ends_segment,
    run_characters,
    run_fingerprint,
)
from .invariants import InvariantChecker
from .tokens import ACTOR_DEFAULTS, N_CAT, N_CONT, Tok

_F16 = np.dtype(np.float16)

_RAW_BATCH_FIELDS: tuple[tuple[str, np.dtype, int], ...] = tuple(
    (name, np.dtype(C.FIELDS[name].dtype), int(C.FIELDS[name].width or 0))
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
    )
)


def _u16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint16)


def _f16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, _F16)


def tok_of(t: dict[str, Any]) -> Tok:
    """A `tokens.Tok` over the Rust tokenizer's bytes (`E2eTrainEnv` rows)."""
    n = int(t["n_tok"])
    return Tok(
        is_combat=bool(t["is_combat"]),
        dtype=int(t["dtype"]),
        cat=np.frombuffer(t["cat"], np.int16).reshape(n, N_CAT),
        cont=_f16(t["cont"]).reshape(n, N_CONT),
        sec=np.frombuffer(t["sec"], np.int8),
        tok_flags=np.frombuffer(t["tok_flags"], np.uint8),
        mem_tok=_u16(t["mem_tok"]),
        mem_class=_u16(t["mem_class"]),
        cls_tok=_u16(t["cls_tok"]),
        cls_kind=np.frombuffer(t["cls_kind"], np.uint8),
        sctx_lo=int(t["sctx_lo"]),
        n_sctx=int(t["n_sctx"]),
        pool_tok=_u16(t["pool_tok"]),
        pool_vid=_u16(t["pool_vid"]),
        pool_w=_f16(t["pool_w"]),
        pcat=np.frombuffer(t["pcat"], np.int16).reshape(-1, N_CAT),
        pcont=_f16(t["pcont"]).reshape(-1, N_CONT),
        psec=np.frombuffer(t["psec"], np.int8),
        ppool_tok=_u16(t["ppool_tok"]),
        ppool_vid=_u16(t["ppool_vid"]),
        ppool_w=_f16(t["ppool_w"]),
    )


def raw_row_batch(
    raw_toks: list[dict[str, Any]],
    *,
    run_uid: list[int] | None = None,
    t: list[int] | None = None,
    **row_fields: Any,
) -> dict[str, np.ndarray]:
    """Assemble raw Rust `tok` byte dicts directly into a `contracts` row batch,
    skipping per-decision `Tok` wrapper and `np.frombuffer` overhead."""
    n = len(raw_toks)
    F = C.FIELDS

    def col(name: str, vals: Any) -> np.ndarray:
        return np.asarray(vals, np.dtype(F[name].dtype))

    def per_row(name: str, default: Any) -> np.ndarray:
        v = row_fields.get(name, default)
        return col(name, v if isinstance(v, (list, tuple, np.ndarray)) else [v] * n)

    n_classes = col("n_classes", [len(rt["cls_tok"]) >> 1 for rt in raw_toks])
    b: dict[str, np.ndarray] = {
        "run_uid": col("run_uid", run_uid if run_uid is not None else [0] * n),
        "t": col("t", t if t is not None else list(range(n))),
        "is_combat": col("is_combat", [bool(rt["is_combat"]) for rt in raw_toks]),
        "dtype": col("dtype", [int(rt["dtype"]) for rt in raw_toks]),
        "n_classes": n_classes,
        "n_tok": col("n_tok", [len(rt["sec"]) for rt in raw_toks]),
        "n_mem": col("n_mem", [len(rt["mem_tok"]) >> 1 for rt in raw_toks]),
        "n_priv": col("n_priv", [len(rt["psec"]) for rt in raw_toks]),
        "n_pool": col("n_pool", [len(rt["pool_tok"]) >> 1 for rt in raw_toks]),
        "n_ppool": col("n_ppool", [len(rt["ppool_tok"]) >> 1 for rt in raw_toks]),
        "sctx_lo": col("sctx_lo", [int(rt["sctx_lo"]) for rt in raw_toks]),
        "n_sctx": col("n_sctx", [int(rt["n_sctx"]) for rt in raw_toks]),
    }
    for name, default in ACTOR_DEFAULTS.items():
        b[name] = per_row(name, default)
    for name, dt, width in _RAW_BATCH_FIELDS:
        arr = np.frombuffer(bytearray().join(rt[name] for rt in raw_toks), dt)
        if width:
            arr = arr.reshape(-1, width)
        b[name] = arr
    b["tprob"] = np.full(int(n_classes.sum()), np.nan, np.float32)
    return b


#: The decision fields a distill shadow's row must share with the main env's.
_SHADOW_KEYS = ("row", "is_combat", "dtype", "n_classes", "unit", "bootstrap", "reward")


def _ooc_rows_agree(main: dict[str, Any], shadow: dict[str, Any]) -> bool:
    """An out-of-combat row with and without the "chars" event: byte-equal but for
    X_CHAR, which only the "chars" row sets."""
    for k in ("sec", "cont", "tok_flags", "mem_tok", "cls_tok", "pool_tok", "pool_vid", "pool_w"):
        if main[k] != shadow[k]:
            return False
    if main["cat"] == shadow["cat"]:
        return True
    a = np.frombuffer(main["cat"], np.int16).reshape(-1, N_CAT).copy()
    b = np.frombuffer(shadow["cat"], np.int16).reshape(-1, N_CAT)
    if a.shape != b.shape:
        return False
    a[:, C.XC["X_CHAR"]] = b[:, C.XC["X_CHAR"]]
    return bool(np.array_equal(a, b)) and not b[:, C.XC["X_CHAR"]].any()


class RsDecision:
    """A stored row of an `RsE2EEnv`: the fields the worker reads off an
    `E2EDecision`, and its tokenized row (`tok`)."""

    __slots__ = (
        "_raw_tok",
        "_tok",
        "_tok_error",
        "act",
        "bootstrap",
        "cell",
        "classes",
        "dtype",
        "floor",
        "is_combat",
        "members",
        "n_classes",
        "reward",
        "row",
        "tok_t",
        "unit",
    )

    def __init__(self, r: dict[str, Any], cell: int) -> None:
        self.row = int(r["row"])
        self.is_combat = bool(r["is_combat"])
        self.dtype = int(r["dtype"])
        self.n_classes = int(r["n_classes"])
        self.reward = float(r["reward"])
        self.bootstrap = bool(r["bootstrap"])
        kind, idx = r["unit"]
        self.unit = (str(kind), int(idx))
        self.cell = cell
        # Only with `RsE2EEnv(detail=True)` (the lockstep check); None otherwise.
        self.members = r.get("members")
        self.classes = r.get("classes")
        self.act = r.get("act")
        self.floor = r.get("floor")
        self._raw_tok: dict[str, Any] | None = r.get("tok")
        self._tok: Tok | None = None
        self._tok_error = r.get("tok_error")
        # The chars-off shadow's row of the same decision (`RsE2EEnv`'s distill shadow),
        # the teacher's input; None without a shadow or when it was lost.
        self.tok_t: Tok | None = None

    @property
    def raw_tok(self) -> dict[str, Any]:
        """The raw Rust tokenizer byte dict; raises what `.tok` raises if missing."""
        if self._raw_tok is None:
            msg = str(self._tok_error or "the env did not tokenize this row")
            if msg.startswith("SchemaError"):
                raise C.SchemaError(msg)
            raise RuntimeError(msg)
        return self._raw_tok

    @property
    def tok(self) -> Tok:
        """The row (`tokens.encode(d, rare=rare, priv=True)`); raises what the
        Python tokenizer would have raised."""
        if self._tok is None:
            self._tok = tok_of(self.raw_tok)
        return self._tok

    @property
    def run_obs(self) -> Any:
        raise RuntimeError(
            "an RsE2EEnv row carries no run_obs: the run teacher's features need the "
            "Python env (actors.run_teacher_features)"
        )


class RsE2EEnv:
    """`E2EEnv(seed, rm=rm, cfg=cfg, segment=segment)` on the Rust env (module doc)."""

    rust = True

    def __init__(
        self,
        seed: int,
        *,
        rm: Any = None,
        cfg: EnvConfig | None = None,
        segment: Segment = RUN,
        rare: Any = None,
        detail: bool = False,
        priv: bool = True,
        f9_queue_max: int | None = None,
    ) -> None:
        """`detail` adds `members`, `classes`, `act` and `floor` to every row (a per-row
        copy the worker does not need); `priv=False` skips PRIV token encoding (eval);
        `f9_queue_max` overrides the F9 bound (module doc)."""
        import sts2_rs

        self.cfg = cfg = cfg or EnvConfig()
        if cfg.f9 is not None:
            raise ValueError("RsE2EEnv samples F9 per env: a shared EnvConfig.f9 is unsupported")
        if cfg.tokenizer is not None:
            raise ValueError("RsE2EEnv tokenizes in Rust: EnvConfig.tokenizer is unsupported")
        factory.require_selection()  # `check_fight`'s process half (module doc)
        if sts2_rs.potion_swap_is_rule_side():
            raise RuntimeError(
                "STS2_RUNAI_POTION_OC is set, so PpoRunEnv would resolve full-belt potion "
                "swaps rule-side; the campaign student decides them (plan D4). Unset it."
            )
        self.seed = int(seed)
        self.segment = segment
        rm, self.forced_card = _build_run(self.seed, rm, cfg)
        self.human_start = cfg.human_start if segment.kind == "run" else None
        if not cfg.allow_any_run:
            check_campaign_run(rm, characters=run_characters(cfg))
        self.character = str(rm.character)  # the run's own (a mix lane's runs differ)
        f9_seed = (self.seed << 32) ^ (int(segment.reseed or 0) & 0xFFFFFFFF)
        self._on_capture = cfg.on_capture if segment.kind == "run" else None
        caps = {
            "run_steps": int(cfg.max_run_steps),
            "fight_turns": int(cfg.max_fight_turns),
            "fight_decisions": int(cfg.max_fight_decisions),
            "run_decisions": int(cfg.max_run_decisions),
        }
        self._env_raise = sts2_rs.E2eEnvRaise
        self._has_f9 = float(cfg.f9_p) > 0.0
        self._env = sts2_rs.E2eTrainEnv(
            rm,
            self.seed,
            first_ooc=segment.end == "first_ooc",
            capture=self._on_capture is not None,
            f9_seed=f9_seed,
            f9_rate=float(cfg.f9_p),
            priv_=bool(priv),
            rare=rare,
            chars=factory.fill_chars(),
            run_history=factory.fill_run_history(),
            **({"route_relic": True} if factory.fill_route_relic() else {}),
            caps=caps,
            game_version=factory.GAME_VERSION,
            detail=bool(detail),
            **({} if f9_queue_max is None else {"f9_queue_max": int(f9_queue_max)}),
        )
        # GH #1197 distillation (`EnvConfig.distill_shadow`): the same segment on a
        # second env whose rows never carry the "chars" event, stepped with the same
        # choices (the Rust env is deterministic in the run's seed and the choices; the
        # F9 draw and the captures do not touch the run). Its rows are a chars-off
        # teacher's inputs (`RsDecision.tok_t`), the S_ctx content slots through the
        # teacher's training RareMap (`EnvConfig.distill_rare`; None: universe rows). It never fails the segment: a shadow
        # that errs or desyncs is dropped and counted (`distill/*`).
        self._shadow: Any = None
        self._f9_counts_pre: collections.Counter = collections.Counter()
        if self.character in (cfg.distill_shadow or ()):
            try:
                self._shadow = sts2_rs.E2eTrainEnv(
                    rm,
                    self.seed,
                    first_ooc=segment.end == "first_ooc",
                    capture=False,
                    f9_seed=0,
                    f9_rate=0.0,
                    priv_=False,
                    rare=cfg.distill_rare,
                    chars=False,
                    caps=caps,
                    game_version=factory.GAME_VERSION,
                    detail=False,
                )
            except BaseException as ex:
                if isinstance(ex, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                    raise
                self._f9_counts_pre["distill/shadow_error"] += 1
        # The F9 check bodies run here, on the states the Rust env samples; the
        # checker's own sampler is unused (the Rust env draws the same stream).
        self.f9 = InvariantChecker(
            sample_rate=cfg.f9_p, seed=f9_seed, tolerate_known=cfg.f9_tolerate
        )
        self._f9_key = ("e2e", next(_SEGMENT_SERIAL))
        self.f9_violations: list[str] = []
        self._f9_counts: collections.Counter = collections.Counter(self._f9_counts_pre)
        self.terminal: E2ETerminal | None = None
        self._done = False

    # ── the worker's surface ────────────────────────────────────────────────

    @property
    def rm(self) -> Any:
        """A copy of the live run (the Rust env owns the run)."""
        return self._env.rm()

    @property
    def hp_pair(self) -> tuple[int, int]:
        """Lightweight `(current_hp, max_hp)` read without cloning `RunManager`."""
        fn = getattr(self._env, "hp_pair", None)
        if fn is not None:
            hp, mhp = fn()
            return int(hp), max(1, int(mhp))
        rm = self._env.rm()
        return int(rm.current_hp), max(1, int(rm.max_hp))

    @property
    def rows(self) -> int:
        return int(self._env.rows)

    @property
    def log_idx(self) -> list[int]:
        return list(self._env.log_idx)

    @property
    def counts(self) -> collections.Counter:
        c = collections.Counter(self._env.counts())
        c.update(self._f9_counts)
        return c

    @property
    def done(self) -> bool:
        return self._done

    def reset(self) -> RsDecision | E2ETerminal:
        """As `E2EEnv.reset`: raises when the advance to the first output fails
        (the worker's `MAX_START_FAILS` counts that) or on a build mismatch."""
        return self._call("reset")

    def step(self, choice: int) -> RsDecision | E2ETerminal:
        if self._shadow is None:
            try:
                r = self._env.step(int(choice))
            except self._env_raise as ex:
                self._drain()  # the Python env checked these before it raised
                raise _python_error(*ex.args) from None
            return self._out(r)
        return self._call("step", int(choice))

    def step_action(self, ai: int) -> RsDecision | E2ETerminal:
        return self._call("step_action", int(ai))

    @property
    def has_shadow(self) -> bool:
        """Whether the chars-off distill shadow still runs beside this segment."""
        return self._shadow is not None

    # ── internals ───────────────────────────────────────────────────────────

    def _call(self, name: str, *args: Any) -> RsDecision | E2ETerminal:
        try:
            r = getattr(self._env, name)(*args)
        except self._env_raise as ex:
            self._shadow = None
            self._drain()  # the Python env checked these before it raised
            raise _python_error(*ex.args) from None
        tok_t = self._shadow_call(name, args, r) if self._shadow is not None else None
        out = self._out(r)
        if isinstance(out, RsDecision):
            out.tok_t = tok_t
        return out

    def _drop_shadow(self, why: str) -> None:
        self._shadow = None
        self._f9_counts[f"distill/{why}"] += 1

    def _shadow_call(self, name: str, args: tuple, r: dict[str, Any]) -> Tok | None:
        """Step the shadow as the main env was stepped; its row of the same decision, or
        None (no teacher for this row). Drops the shadow, counted, on an error or on any
        sign of a desync; never raises but for an interrupt."""
        try:
            s = getattr(self._shadow, name)(*args)
        except BaseException as ex:
            if isinstance(ex, (KeyboardInterrupt, SystemExit, GeneratorExit)):
                raise
            self._drop_shadow("shadow_error")
            return None
        if r["kind"] != s["kind"]:
            self._drop_shadow("desync")
            return None
        if r["kind"] != "decision":
            self._shadow = None  # the segment ended on both
            return None
        if any(r[k] != s[k] for k in _SHADOW_KEYS):
            self._drop_shadow("desync")
            return None
        if r["bootstrap"]:  # a value-only row: no teacher
            self._shadow = None
            return None
        tm, ts = r.get("tok"), s.get("tok")
        if tm is None or ts is None:
            if ts is None:
                self._f9_counts["distill/shadow_tok_error"] += 1
            return None
        # The merged classes must be the same (the teacher's probs align by class).
        if tm["mem_class"] != ts["mem_class"] or tm["cls_kind"] != ts["cls_kind"]:
            self._drop_shadow("desync")
            return None
        if not r["is_combat"] and not _ooc_rows_agree(tm, ts):
            # Out of combat the "chars" event writes RUNCTX's X_CHAR only (tokens.rs
            # `head`): anything else differing is a desync.
            self._drop_shadow("desync")
            return None
        self._f9_counts["distill/shadow_rows"] += 1
        return tok_of(ts)

    def _out(self, r: dict[str, Any]) -> RsDecision | E2ETerminal:
        if self._on_capture is not None or self._has_f9:
            self._drain()
        if r["kind"] == "decision":
            d = RsDecision(r, self.segment.cell_id)
            if d.bootstrap:
                self._finish(self._env.terminal())
            return d
        return self._finish(r)

    def _drain(self) -> None:
        """Captures to `cfg.on_capture`, sampled states through the F9 checks
        (`E2EEnv._f9_step`), both in the order the env made them."""
        cb = self._on_capture
        if cb is not None:
            for c in self._env.drain_captures():
                cb(
                    Capture(
                        cell=str(c["cell"]),
                        snap=c["snap"],
                        move=dict(c["move"]),
                        seed=self.seed,
                        steps=int(c["steps"]),
                        rows=int(c["rows"]),
                        idx=tuple(int(i) for i in c["idx"]),
                    )
                )
        if self._has_f9:
            chk = self.f9
            for st in self._env.drain_f9():
                tol = getattr(chk, "tolerated", None)
                before = dict(tol) if tol else None
                found = chk.check(st, None, run_key=self._f9_key)
                self._f9_counts["f9/checks"] += 1
                if tol:
                    for reason, n in tol.items():
                        dn = n - (before or {}).get(reason, 0)
                        if dn:
                            self._f9_counts["f9/tolerated"] += dn
                            self._f9_counts[f"f9/tolerated/{reason}"] += dn
                for v in found:
                    self._f9_counts["f9/violations"] += 1
                    self._f9_counts[f"f9/{v.code}"] += 1
                    if len(self.f9_violations) < 8:
                        self.f9_violations.append(f"{v.code}: {v.detail}")

    def _finish(self, t: dict[str, Any]) -> E2ETerminal:
        rm = self._env.rm()
        if t["outcome"] == "error":
            try:
                fp = run_fingerprint(rm)
            except BaseException as ex:  # a broken state still ends the segment
                if not ends_segment(ex):
                    raise
                fp = "unavailable"
        else:
            fp = run_fingerprint(rm)
        counts = collections.Counter(t["counts"])
        counts.update(self._f9_counts)
        err = t.get("error")
        etype = t.get("etype")
        if err is not None and etype and not str(err).startswith(f"{etype}:"):
            err = f"{etype}: {err}"
        self.terminal = E2ETerminal(
            outcome=str(t["outcome"]),
            won=bool(t["won"]),
            cap=t["cap"],
            reward=float(t["reward"]),
            total_reward=float(t["total_reward"]),
            rewards=[],
            unassigned_reward=float(t["unassigned_reward"]),
            rows=int(t["rows"]),
            steps=int(t["steps"]),
            floor=int(t["floor"]),
            act=int(t["act"]),
            seed=self.seed,
            segment=self.segment,
            bosses=int(t["bosses"]),
            reached_boss2=bool(t["reached_boss2"]),
            fingerprint=fp,
            log_idx=self.log_idx,
            counts=counts,
            error=err,
        )
        self._done = True
        return self.terminal


def _python_error(etype: str, msg: str) -> BaseException:
    """The exception `E2EEnv` raises where `E2eTrainEnv` raised `E2eEnvRaise(etype, msg)`."""
    text = msg if msg.startswith(f"{etype}:") else f"{etype}: {msg}"
    if etype == "GameVersionMismatch":
        return sts2_client.GameVersionMismatch(text)
    if etype == "SchemaError":
        return C.SchemaError(text)
    if etype == "NoActions":
        return NoActions(text)
    return RuntimeError(text)


def eval_env(seed: int) -> RsE2EEnv:
    """Eval-mode Rust env factory (`--env ppo.e2e.rsenv:eval_env`): disables unused
    PRIV token encoding and F9 invariant sampling for fast greedy evaluation."""
    return RsE2EEnv(seed, cfg=EnvConfig(f9_p=0.0, rust=True), priv=False)
