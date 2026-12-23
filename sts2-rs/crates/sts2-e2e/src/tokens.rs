//! The e2e tokenizer's policy part: `ppo.e2e.tokens.encode(d, rare=None,
//! priv=False)` for one env [`Decision`], bit-equal to Python's row
//! (`tests/tok_parity.rs`).
//!
//! A row is token 0 `RUNCTX`, the five pooled summaries (`SUM_*`), one or two
//! `BOSS` tokens, then
//!
//! * combat: #1081's S_ctx block ([`crate::sctx`]) with the trailing columns
//!   (content ids, `X_KIND`, `X_POS`, tactical, telegraph and forecast,
//!   `K_PICKED`); every legal action keeps its token, a merged class's
//!   members after the first carry `TF_HIDDEN`;
//! * out of combat: the run body (`DECK`, `RELIC`, `POTION`, `OFFER`,
//!   `MAPNODE` on map decisions) and one `OPT_*` token per merged class.
//!
//! The run is read as Python's `_Run` reads it: `honest_obs(run_obs)` first
//! (out of combat), else the run manager. The map and the bosses are read
//! once per `(act, total_floor)` and cached for the run ([`TokCache`]):
//! Python's `_STATIC` cache is semantic (a later decision on the same floor
//! sees the map as the floor's first decision read it), so a [`TokCache`]
//! must live exactly one run (`TokCache::new` or [`TokCache::begin_run`] at
//! run start, as `TokenizerRows.begin_run` clears Python's).
//!
//! Numerics follow numpy: values computed in f64, stored in a float32 buffer,
//! cast to float16 (round to nearest even), every column and pool weight
//! saturating at ±65504 first (`T.f16`), so an outlier (a ~1e9 enemy HP, an
//! edited save's gold) stays finite. Pool weights cast f64 -> f16 directly.

use std::collections::BTreeMap;

use half::f16;
use serde_json::Value;
use sts2_core::run_manager::RunManager;
use sts2_core::CombatState;
use sts2_wire::emit::run_manager as emit_rm;

use crate::contracts::{ak, dt, kind_name, Selection};
use crate::env::Decision;
use crate::pyjson::{get, list_or_empty, truthy};
use crate::schema::{
    self, sc, slot, xc, xf, MAX_BOSS_TOKENS, MAX_MAPNODES, N_CAT, N_CONT, SCTX_N_CAT, SCTX_N_CONT,
    TF_HIDDEN, TF_OPTION, TF_POOLED, TF_REP, TF_TEACHER,
};
use crate::sctx::{self, py_int, py_str, pysum, Rl2};
use crate::snapshot;
use crate::tactical;
use crate::vocab::{self, Reg};

/// `T.F16_MAX`: every float16 column and pool weight saturates here.
pub const F16_MAX: f32 = 65504.0;

/// One decision's policy row: the arrays `contracts.ROW_FIELDS` names for
/// the policy (no PRIV), plus the row scalars.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TokRow {
    /// `[T, 32]` int16, row-major.
    pub cat: Vec<i16>,
    /// `[T, 210]` float16 bit patterns, row-major.
    pub cont: Vec<u16>,
    /// `[T]` section ids.
    pub sec: Vec<u8>,
    /// `[T]` token flags.
    pub tok_flags: Vec<u8>,
    /// `[M]` token of each member.
    pub mem_tok: Vec<u16>,
    /// `[M]` merged class of each member.
    pub mem_class: Vec<u16>,
    /// `[C]` token of each class's representative.
    pub cls_tok: Vec<u16>,
    /// `[C]` action kind of each class.
    pub cls_kind: Vec<u8>,
    /// `[P]` pooled token of each pool entry.
    pub pool_tok: Vec<u16>,
    /// `[P]` vocabulary id of each pool entry.
    pub pool_vid: Vec<u16>,
    /// `[P]` pool weights, float16 bits.
    pub pool_w: Vec<u16>,
    /// First token of the S_ctx block (combat), else 0.
    pub sctx_lo: usize,
    /// Tokens of the S_ctx block (combat), else 0.
    pub n_sctx: usize,
    /// Decision type.
    pub dtype: u8,
    /// Combat row.
    pub is_combat: bool,
    /// `[P, 32]` PRIV tokens' int16 categoricals (empty without PRIV).
    pub pcat: Vec<i16>,
    /// `[P, 210]` PRIV tokens' float16 bit patterns.
    pub pcont: Vec<u16>,
    /// `[P]` PRIV section ids.
    pub psec: Vec<u8>,
    /// PRIV pool: the pooled PRIV token of each entry.
    pub ppool_tok: Vec<u16>,
    /// PRIV pool: vocabulary ids.
    pub ppool_vid: Vec<u16>,
    /// PRIV pool: weights, float16 bits.
    pub ppool_w: Vec<u16>,
}

impl TokRow {
    /// Tokens.
    #[must_use]
    pub fn n_tok(&self) -> usize {
        self.sec.len()
    }
}

impl From<TokRow> for crate::net::PolicyRow {
    /// The arrays the policy forward reads.
    fn from(r: TokRow) -> Self {
        Self {
            cat: r.cat,
            cont: r.cont,
            sec: r.sec,
            tok_flags: r.tok_flags,
            cls_tok: r.cls_tok,
            cls_kind: r.cls_kind,
            pool_tok: r.pool_tok,
            pool_vid: r.pool_vid,
            pool_w: r.pool_w,
            is_combat: r.is_combat,
        }
    }
}

#[derive(Clone, Debug)]
struct RouteCtxCache {
    /// Total tokens when `ROUTE_NEXT` is included (`1 + n_next`).
    n_toks: usize,
    /// `[n_toks * N_CAT]` pre-filled categorical slab (token 0 = `ROUTE_CTX`, rest = `ROUTE_NEXT`).
    cat: Vec<i16>,
    /// `[n_toks * N_CONT]` pre-filled f16 continuous slab.
    cont: Vec<u16>,
    /// `[n_toks]` section ids.
    sec: Vec<u8>,
    /// `[n_toks]` token flags (all 0).
    flags: Vec<u8>,
}

#[derive(Clone, Debug)]
struct Static {
    key: (u8, i32),
    fm: Value,
    bosses: Vec<String>,
    /// PRIV_RUN of this `(act, floor)`, made at its first PRIV read.
    priv_run: std::sync::OnceLock<PrivRun>,
    /// Route context & next-hop preview of this `(act, floor)`.
    route_ctx: std::sync::OnceLock<RouteCtxCache>,
}

/// The tokenizer's per-run state: the run-static reads (map, bosses) of the
/// current `(act, total_floor)`. One per run.
#[derive(Clone, Debug, Default)]
pub struct TokCache {
    /// Shared, so a host can snapshot a cache per position for the price of
    /// a reference count (the workbench keeps one per node).
    stat: Option<std::sync::Arc<Static>>,
    /// Whether an Ironclad run's rows carry the "chars" fill event
    /// (`factory.fill_chars()`): true for a net whose launch declared it.
    /// Another character's rows always carry it.
    chars: bool,
    /// Whether rows carry the "run-history" fill event
    /// (`factory.fill_run_history()`): honest per-act encounter & event history
    /// plus live `?`-room pity odds.
    run_history: bool,
    /// Whether rows carry the "route-relic" fill event
    /// (`factory.fill_route_relic()`): all-screen route context & next-hop
    /// preview plus OOC relic 4-dim counters.
    route_relic: bool,
}

impl TokCache {
    /// An empty cache (a run start).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Declare (or drop) the "chars" fill event for Ironclad rows. A host
    /// that tokenizes for a net calls [`encode_for`] instead, which sets it
    /// from the net; this is for the training workers and parity fixtures,
    /// which carry the flag without a net.
    pub fn set_chars(&mut self, on: bool) {
        self.chars = on;
    }

    /// Declare (or drop) the "run-history" fill event.
    pub fn set_run_history(&mut self, on: bool) {
        self.run_history = on;
    }

    /// Declare (or drop) the "route-relic" fill event.
    pub fn set_route_relic(&mut self, on: bool) {
        self.route_relic = on;
    }

    /// Drop the run-static reads (`tokens.clear_cache()` at a run start).
    pub fn begin_run(&mut self) {
        self.stat = None;
    }
}

// ── helpers ──────────────────────────────────────────────────────────────

/// `tokens._f`: `float(x or 0.0)`, 0.0 for anything `float` refuses.
fn ff(v: Option<&Value>) -> f64 {
    match v {
        None => 0.0,
        Some(x) if !truthy(x) => 0.0,
        Some(Value::Bool(b)) => f64::from(u8::from(*b)),
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse().unwrap_or(0.0),
        Some(_) => 0.0,
    }
}

/// `_at(xs, i)`: `xs[int(i)]` when in range (a JSON null element is `None`).
fn at<'a>(xs: Option<&'a Value>, i: Option<&Value>) -> Option<&'a Value> {
    let xs = xs?.as_array()?;
    let i = usize::try_from(py_int(i?)?).ok()?;
    xs.get(i).filter(|v| !v.is_null())
}

fn pos(i: i64) -> i16 {
    i16::try_from((i + 1).min(63)).unwrap_or(63)
}

fn vid(reg: Reg, name: Option<&Value>) -> i16 {
    let id = match name {
        None | Some(Value::Null) => vocab::NONE_ID,
        Some(v) => vocab::load().id(reg, Some(&py_str(v))),
    };
    i16::try_from(id).unwrap_or(i16::MAX)
}

fn vid_s(reg: Reg, name: Option<&str>) -> i16 {
    i16::try_from(vocab::load().id(reg, name)).unwrap_or(i16::MAX)
}

/// `_ench_name(e)`.
fn ench_name(e: Option<&Value>) -> Option<String> {
    let e = e.filter(|x| truthy(x))?;
    match e {
        Value::Array(a) => a.first().map(py_str),
        Value::Object(_) => {
            let id = get(e, "id").filter(|x| truthy(x));
            let v = id.or_else(|| get(e, "name"))?;
            (!v.is_null()).then(|| py_str(v))
        }
        other => Some(py_str(other)),
    }
}

/// `_ench_amount(e)`.
fn ench_amount(e: Option<&Value>) -> f64 {
    match e {
        Some(Value::Array(a)) if a.len() > 1 => ff(a.get(1)),
        Some(o @ Value::Object(_)) => ff(get(o, "amount")),
        _ => 0.0,
    }
}

/// `x` as float16 bits, saturating at ±[`F16_MAX`] (`T.f16`). In-range values
/// round exactly as a plain cast does.
#[inline]
fn to_f16(x: f32) -> u16 {
    if x.to_bits() == 0 {
        return 0;
    }
    f16::from_f32(x.clamp(-F16_MAX, F16_MAX)).to_bits()
}

/// A pool weight as float16 bits: f64 -> f16 directly, saturating like [`to_f16`].
fn w_to_f16(w: f64) -> u16 {
    f16::from_f64(w.clamp(-f64::from(F16_MAX), f64::from(F16_MAX))).to_bits()
}

// ── token buffer ─────────────────────────────────────────────────────────

fn absent_cat() -> [i16; N_CAT] {
    let mut row = [0i16; N_CAT];
    row[..SCTX_N_CAT].copy_from_slice(&sctx::vocab().pads);
    row
}

struct Buf {
    absent: [i16; N_CAT],
    cat: Vec<i16>,
    cont: Vec<u16>,
    sec: Vec<u8>,
    flags: Vec<u8>,
    pool_tok: Vec<u16>,
    pool_vid: Vec<u16>,
    pool_w: Vec<f64>,
}

impl Buf {
    fn new(cap: usize) -> Self {
        Self {
            absent: absent_cat(),
            cat: Vec::with_capacity(cap * N_CAT),
            cont: Vec::with_capacity(cap * N_CONT),
            sec: Vec::with_capacity(cap),
            flags: Vec::with_capacity(cap),
            pool_tok: Vec::new(),
            pool_vid: Vec::new(),
            pool_w: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.sec.len()
    }

    fn new_tok(&mut self, section: u8, flags: u8) -> usize {
        let t = self.sec.len();
        self.cat.extend_from_slice(&self.absent);
        self.cont.extend(std::iter::repeat_n(0u16, N_CONT));
        self.sec.push(section);
        self.flags.push(flags);
        t
    }

    fn c(&mut self, t: usize, col: usize, v: i16) {
        self.cat[t * N_CAT + col] = v;
    }

    fn f(&mut self, t: usize, col: usize, x: f64) {
        #[allow(clippy::cast_possible_truncation)]
        {
            self.cont[t * N_CONT + col] = to_f16(x as f32);
        }
    }
}

// ── run view ─────────────────────────────────────────────────────────────

/// `_Run`: `honest_obs(run_obs)` first, else the run manager.
struct Run<'a> {
    rm: &'a RunManager,
    obs: Option<&'a Value>,
    deck: Vec<(String, bool)>,
    ench: Vec<Value>,
    n_ench: usize,
    relics: Vec<String>,
    potions: Vec<String>,
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .map(|a| a.iter().map(py_str).collect())
        .unwrap_or_default()
}

impl<'a> Run<'a> {
    fn new(rm: &'a RunManager, obs: Option<&'a Value>) -> Self {
        let obs = obs.filter(|o| truthy(o));
        let og = |k: &str| obs.and_then(|o| get(o, k));
        let deck = og("deck").map_or_else(
            || emit_rm::master_deck_detailed(rm),
            |d| {
                d.as_array()
                    .map(|a| {
                        a.iter()
                            .map(|e| {
                                let e = e.as_array().map_or(&[][..], Vec::as_slice);
                                (
                                    e.first().map(py_str).unwrap_or_default(),
                                    e.get(1).is_some_and(truthy),
                                )
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            },
        );
        let ench = og("deck_enchantments").map_or_else(
            || {
                emit_rm::master_deck_enchantments(rm)
                    .into_iter()
                    .map(|e| serde_json::json!(e))
                    .collect()
            },
            |v| v.as_array().cloned().unwrap_or_default(),
        );
        let n_ench = ench.iter().take(deck.len()).filter(|e| truthy(e)).count();
        let relics = og("relics").map_or_else(|| emit_rm::relics(rm), strings);
        let potions = og("potions").map_or_else(|| emit_rm::potions(rm), strings);
        Self {
            rm,
            obs,
            deck,
            ench,
            n_ench,
            relics,
            potions,
        }
    }

    /// Lightweight `Run` for combat decisions (`obs == None`, `ench` JSON values unused).
    fn new_combat(rm: &'a RunManager) -> Self {
        let deck = emit_rm::master_deck_detailed(rm);
        let n_ench = emit_rm::master_deck_enchantments(rm)
            .into_iter()
            .take(deck.len())
            .flatten()
            .count();
        let relics = emit_rm::relics(rm);
        let potions = emit_rm::potions(rm);
        Self {
            rm,
            obs: None,
            deck,
            ench: Vec::new(),
            n_ench,
            relics,
            potions,
        }
    }

    fn og(&self, k: &str) -> Option<&'a Value> {
        self.obs.and_then(|o| get(o, k))
    }

    fn act(&self) -> u8 {
        self.rm.run_state.act_index
    }

    /// `run_char(run)`: X_CHAR, or 0 when the row carries no "chars" data
    /// (SCHEMA.md section 13): an Ironclad run unless the launch declares
    /// the event (`ironclad_chars`, [`TokCache::set_chars`]).
    fn char_id(&self, ironclad_chars: bool) -> i16 {
        let name = self.og("character").map_or_else(
            || sts2_wire::emit::names::character_str(self.rm.character_id).to_owned(),
            py_str,
        );
        if name == schema::CHARACTERS[0] && !ironclad_chars {
            return 0;
        }
        schema::char_id(&name).unwrap_or(0)
    }

    fn floor(&self) -> i32 {
        self.rm.run_state.total_floor
    }

    fn full_map(&self) -> Value {
        self.og("map")
            .cloned()
            .unwrap_or_else(|| emit_rm::full_map(self.rm))
    }

    fn act_floor(&self) -> i64 {
        self.og("act_floor")
            .and_then(py_int)
            .unwrap_or_else(|| i64::from(self.rm.run_state.act_floor))
    }

    fn ascension(&self) -> i64 {
        self.og("ascension")
            .and_then(py_int)
            .unwrap_or_else(|| crate::env::obs_ascension(self.rm))
    }
}

// ── head: RUNCTX, SUMMARY, BOSS ──────────────────────────────────────────

fn static_of_key(
    cache: &mut TokCache,
    key: (u8, i32),
    make_fm: impl FnOnce() -> Value,
) -> &std::sync::Arc<Static> {
    if cache.stat.as_ref().is_none_or(|s| s.key != key) {
        let fm = make_fm();
        let mut bosses = Vec::new();
        for k in ["boss", "second_boss"] {
            if let Some(b) = get(&fm, k).filter(|b| truthy(b)) {
                if let Some(id) = get(b, "id").filter(|i| truthy(i)) {
                    bosses.push(py_str(id));
                }
            }
        }
        cache.stat = Some(std::sync::Arc::new(Static {
            key,
            fm,
            bosses,
            priv_run: std::sync::OnceLock::new(),
            route_ctx: std::sync::OnceLock::new(),
        }));
    }
    cache.stat.as_ref().expect("static entry")
}

fn static_of<'c>(cache: &'c mut TokCache, run: &Run<'_>) -> &'c std::sync::Arc<Static> {
    static_of_key(cache, (run.act(), run.floor()), || run.full_map())
}

fn static_of_rm<'c>(cache: &'c mut TokCache, rm: &RunManager) -> &'c std::sync::Arc<Static> {
    let key = (rm.run_state.act_index, rm.run_state.total_floor);
    static_of_key(cache, key, || emit_rm::full_map(rm))
}

fn cur_row(fm: &Value) -> i64 {
    get(fm, "current_coord")
        .filter(|c| truthy(c))
        .and_then(|c| get(c, "row"))
        .and_then(py_int)
        .unwrap_or(-1)
}

fn boss_row(fm: &Value) -> i64 {
    let n_rows = i64::try_from(list_or_empty(fm, "rows").len()).unwrap_or(0);
    get(fm, "boss")
        .filter(|b| truthy(b))
        .and_then(|b| get(b, "row"))
        .and_then(py_int)
        .unwrap_or(n_rows)
}

/// `bosses_beaten(fm, in_combat)`.
fn bosses_beaten(fm: &Value, in_combat: bool) -> i64 {
    let cur = cur_row(fm);
    let mut n = 0;
    for k in ["boss", "second_boss"] {
        let Some(b) = get(fm, k).filter(|b| truthy(b)) else {
            continue;
        };
        if !get(b, "id").is_some_and(truthy) {
            continue;
        }
        let Some(r) = get(b, "row").filter(|r| !r.is_null()).and_then(py_int) else {
            continue;
        };
        if r < cur || (r == cur && !in_combat) {
            n += 1;
        }
    }
    n
}

/// `bosses_left(act, n_this_act, ascension)`.
fn bosses_left(act: i64, n_this_act: i64, asc: i64) -> i64 {
    let later: i64 = (act + 1..4)
        .map(|a| if a == 3 && asc >= 10 { 2 } else { 1 })
        .sum();
    n_this_act + later
}

fn event_name(d: &Decision, run: &Run<'_>) -> Option<String> {
    if let Some(e) = d.event_name.as_ref().filter(|e| !e.is_empty()) {
        return Some(e.clone());
    }
    if let Some(e) = run.og("event_name").filter(|e| truthy(e)) {
        return Some(py_str(e));
    }
    crate::env::current_event_name(run.rm)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_arguments)]
fn runctx(
    buf: &mut Buf,
    d: &Decision,
    run: &Run<'_>,
    fm: &Value,
    n_bosses: usize,
    sel: &Selection,
    room: Option<&str>,
    encounter: Option<&str>,
    char: i16,
) {
    let t = buf.new_tok(const { schema::sec("RUNCTX") }, 0);
    buf.c(t, const { xc("X_DTYPE") }, i16::from(d.dtype));
    buf.c(t, const { xc("X_CHAR") }, char);
    if d.dtype == dt::EVENT || d.dtype == dt::NEOW {
        let ev = event_name(d, run);
        buf.c(
            t,
            const { xc("X_ID_MAIN") },
            vid_s(Reg::Event, ev.as_deref()),
        );
    }
    if d.is_combat() {
        let id = encounter
            .filter(|e| !e.is_empty())
            .map_or(0, |e| vid_s(Reg::Encounter, Some(e)));
        buf.c(t, const { xc("X_ID_AUX") }, id);
    }
    let room_s: Option<String> = room.map_or_else(
        || {
            let cr = emit_rm::current_room(run.rm);
            get(&cr, "room_type").filter(|r| !r.is_null()).map(py_str)
        },
        |r| Some(r.to_owned()),
    );
    let rid = match room_s.as_deref() {
        Some(r) if !r.is_empty() => schema::room_id(&r.to_lowercase()),
        _ => schema::room_id("none"),
    };
    buf.c(
        t,
        const { xc("X_ROOM") },
        rid.unwrap_or_else(|| schema::room_id("unknown").unwrap_or(2)),
    );
    let act = i64::from(run.act());
    let rs = &run.rm.run_state;
    let hp = f64::from(rs.current_hp);
    let mhp = f64::from(rs.max_hp).max(1.0);
    let asc = run.ascension();
    buf.f(t, const { xf("R_ACT") }, act as f64 / 3.0);
    buf.f(t, const { xf("R_FLOOR") }, f64::from(run.floor()) / 50.0);
    buf.f(
        t,
        const { xf("R_ACT_FLOOR") },
        run.act_floor() as f64 / 17.0,
    );
    buf.f(
        t,
        const { xf("R_ROWS_TO_BOSS") },
        (boss_row(fm) - cur_row(fm)).max(0) as f64 / 17.0,
    );
    let nb = i64::try_from(n_bosses).unwrap_or(0);
    let left = nb - bosses_beaten(fm, d.is_combat());
    buf.f(
        t,
        const { xf("R_BOSSES_LEFT") },
        bosses_left(act, left, asc) as f64 / 4.0,
    );
    buf.f(t, const { xf("R_HP") }, hp / 100.0);
    buf.f(t, const { xf("R_MAXHP") }, mhp / 100.0);
    buf.f(t, const { xf("R_HP_FRAC") }, hp / mhp);
    buf.f(
        t,
        const { xf("R_GOLD") },
        f64::from(emit_rm::gold(run.rm)) / 300.0,
    );
    buf.f(t, const { xf("R_DECK") }, run.deck.len() as f64 / 40.0);
    buf.f(
        t,
        const { xf("R_DECK_UPG") },
        run.deck.iter().filter(|(_, u)| *u).count() as f64 / 20.0,
    );
    buf.f(t, const { xf("R_RELICS") }, run.relics.len() as f64 / 20.0);
    buf.f(
        t,
        const { xf("R_POTIONS") },
        run.potions.iter().filter(|p| !p.is_empty()).count() as f64 / 5.0,
    );
    buf.f(
        t,
        const { xf("R_POT_SLOTS") },
        f64::from(rs.max_potion_slots) / 5.0,
    );
    buf.f(t, const { xf("R_ASC") }, asc as f64 / 10.0);
    buf.f(
        t,
        const { xf("R_IN_COMBAT") },
        f64::from(u8::from(d.is_combat())),
    );
    buf.f(t, const { xf("R_SEL_MIN") }, sel.min as f64 / 5.0);
    buf.f(t, const { xf("R_SEL_MAX") }, sel.max as f64 / 5.0);
    buf.f(t, const { xf("R_SEL_PICKED") }, sel.picked as f64 / 5.0);
    buf.f(
        t,
        const { xf("R_SEL_CAN_SKIP") },
        f64::from(u8::from(sel.can_skip)),
    );
    buf.f(
        t,
        const { xf("R_N_CLASSES") },
        d.members.len() as f64 / 64.0,
    );
    buf.f(
        t,
        const { xf("R_DOUBLE_BOSS") },
        f64::from(u8::from(n_bosses > 1)),
    );
}

/// A summary's members: `(vid, count)` in first-seen order.
#[derive(Default)]
struct Members {
    v: Vec<(u16, f64)>,
}

impl Members {
    fn add(&mut self, id: u16, n: f64) {
        if let Some(e) = self.v.iter_mut().find(|e| e.0 == id) {
            e.1 += n;
        } else {
            self.v.push((id, n));
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn summary(buf: &mut Buf, section: &str, m: &Members, n_upg: i64, n_ench: i64) {
    let p = buf.len();
    let t = buf.new_tok(schema::sec(section), TF_POOLED);
    let n = pysum(m.v.iter().map(|e| e.1));
    buf.f(t, const { xf("U_N") }, n / 40.0);
    buf.f(t, const { xf("U_UPG") }, n_upg as f64 / 20.0);
    buf.f(t, const { xf("U_ENCH") }, n_ench as f64 / 10.0);
    buf.f(t, const { xf("U_DISTINCT") }, m.v.len() as f64 / 40.0);
    let p16 = u16::try_from(p).unwrap_or(u16::MAX);
    for &(id, w) in &m.v {
        if id != 0 {
            buf.pool_tok.push(p16);
            buf.pool_vid.push(id);
            buf.pool_w.push(w);
        }
    }
}

fn card_vid(id: Option<&Value>) -> u16 {
    match id {
        None | Some(Value::Null) => 0,
        Some(v) => vocab::load().id(Reg::Card, Some(&py_str(v))),
    }
}

/// `_pile_summary(counted, *singles)`.
fn pile_summary(counted: &[Value], singles: &[&[Value]]) -> (Members, i64, i64) {
    let mut m = Members::default();
    let (mut n_upg, mut n_ench) = (0i64, 0i64);
    for cn in counted {
        let a = cn.as_array().map_or(&[][..], Vec::as_slice);
        let card = a.first().unwrap_or(&Value::Null);
        let n = ff(a.get(1)); // float(n): counts are positive ints
        m.add(card_vid(get(card, "id")), n);
        #[allow(clippy::cast_possible_truncation)]
        let ni = n as i64;
        if get(card, "upgraded").is_some_and(truthy) {
            n_upg += ni;
        }
        if get(card, "enchantment").is_some_and(truthy) {
            n_ench += ni;
        }
    }
    for cards in singles {
        for card in *cards {
            m.add(card_vid(get(card, "id")), 1.0);
            if get(card, "upgraded").is_some_and(truthy) {
                n_upg += 1;
            }
            if get(card, "enchantment").is_some_and(truthy) {
                n_ench += 1;
            }
        }
    }
    (m, n_upg, n_ench)
}

/// `_chars_tokens(buf, player)`: the "chars" tokens of a combat row, after the
/// BOSS tokens: the pet (`ALLY`: Osty, alive or dead) and the orb belt (`ORB`,
/// one per slot).
#[allow(clippy::cast_precision_loss)]
fn chars_tokens(buf: &mut Buf, player: &Value) {
    // The pets: the Osty, then the "fool" event's Wuppy (GH #1535).
    for (key, species) in [("osty", "Osty"), ("wuppy", "Wuppy")] {
        if let Some(o) = get(player, key).filter(|o| truthy(o)) {
            ally(buf, species, o);
        }
    }
    let orbs = list_or_empty(player, "orbs");
    let cap = get(player, "orb_slots")
        .filter(|v| truthy(v))
        .and_then(py_int)
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    let slots = cap.max(orbs.len()).min(schema::MAX_ORB_TOKENS);
    for i in 0..slots {
        let t = buf.new_tok(const { schema::sec("ORB") }, 0);
        buf.c(t, const { xc("X_POS") }, pos(i as i64));
        if let Some(o) = orbs.get(i) {
            buf.c(t, const { xc("X_ID_MAIN") }, vid(Reg::Orb, get(o, "type")));
            buf.f(
                t,
                const { xf("C_ORB_PASSIVE") },
                ff(get(o, "passive")) / 10.0,
            );
            buf.f(t, const { xf("C_ORB_EVOKE") }, ff(get(o, "evoke")) / 20.0);
        } else {
            buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Orb, Some("Empty")));
        }
    }
    if let Some(f) = get(player, "fool").filter(|f| truthy(f)) {
        fool_tokens(buf, f);
    }
}

/// `_ally(buf, species, o)`: one ALLY token, a pet and its HP.
fn ally(buf: &mut Buf, species: &str, o: &Value) {
    let t = buf.new_tok(const { schema::sec("ALLY") }, 0);
    buf.c(
        t,
        const { xc("X_ID_MAIN") },
        vid_s(Reg::Monster, Some(species)),
    );
    let hp = ff(get(o, "hp"));
    let mhp = ff(get(o, "max_hp")).max(1.0);
    buf.f(t, const { schema::sc("E_HPF") }, hp / mhp);
    buf.f(t, const { schema::sc("E_HP") }, hp / 200.0);
    buf.f(t, const { schema::sc("E_MAXHP") }, mhp / 200.0);
    let alive = get(o, "alive").is_some_and(truthy);
    buf.f(
        t,
        const { schema::sc("E_ALIVE") },
        f64::from(u8::from(alive)),
    );
}

/// A count in an `X_FOOL` column, capped at `FOOL_COUNT_CAP`.
fn fool_count(v: Option<&Value>) -> i16 {
    let n = v
        .and_then(py_int)
        .unwrap_or(0)
        .clamp(0, schema::FOOL_COUNT_CAP);
    i16::try_from(n).unwrap_or(0)
}

/// `_fool_tokens(buf, fool)`: the "fool" event's ARROW and MELODY tokens from
/// `$.player.fool` (SCHEMA.md section 13.6).
fn fool_tokens(buf: &mut Buf, fool: &Value) {
    let mut slots: Vec<(i16, i16)> = list_or_empty(fool, "arrows")
        .iter()
        .map(|a| {
            let at = |i: usize| {
                a.as_array()
                    .and_then(|v| v.get(i))
                    .and_then(py_int)
                    .and_then(|x| i16::try_from(x).ok())
                    .unwrap_or(0)
            };
            (at(0), at(1))
        })
        .collect();
    let mut next = get(fool, "next").and_then(py_int).unwrap_or(-1);
    if get(fool, "pending").is_some_and(truthy) {
        if next < 0 {
            next = slots.len() as i64;
        }
        slots.push((1, 0));
    }
    for (i, &(status, quietus)) in slots.iter().take(schema::MAX_ARROW_TOKENS).enumerate() {
        let t = buf.new_tok(const { schema::sec("ARROW") }, 0);
        buf.c(t, const { xc("X_POS") }, pos(i as i64));
        buf.c(t, const { xc("X_FOOL1") }, status);
        let is_next = i16::from(i as i64 == next);
        buf.c(t, const { xc("X_FOOL2") }, 1 + quietus + 2 * is_next);
    }
    let m = list_or_empty(fool, "melody");
    let t = buf.new_tok(const { schema::sec("MELODY") }, 0);
    buf.c(t, const { xc("X_FOOL1") }, fool_count(m.first()));
    buf.c(t, const { xc("X_FOOL2") }, fool_count(m.get(1)));
    buf.c(t, const { xc("X_FOOL3") }, fool_count(m.get(2)));
    let cards = m.get(3).and_then(py_int).unwrap_or(0);
    buf.c(t, const { xc("X_POS") }, pos(cards));
}

/// `_impaled(player)`: encounter index -> the player's arrows impaled in it.
fn impaled(player: Option<&Value>) -> Vec<(usize, i16)> {
    let Some(f) = player.and_then(|p| get(p, "fool")).filter(|f| truthy(f)) else {
        return Vec::new();
    };
    list_or_empty(f, "impaled")
        .iter()
        .filter_map(|e| {
            let a = e.as_array()?;
            let j = usize::try_from(py_int(a.first()?)?).ok()?;
            Some((j, fool_count(a.get(1))))
        })
        .collect()
}

/// `_head`: `player` is `state_to_dict(bv)["player"]` on a combat row of
/// another character's run, else `None`.
fn head(
    d: &Decision,
    run: &Run<'_>,
    cache: &mut TokCache,
    snap: Option<&Value>,
    room: Option<&str>,
    encounter: Option<&str>,
    player: Option<&Value>,
) -> (Buf, std::sync::Arc<Static>) {
    let head_cap = if d.is_combat() {
        8 + if cache.route_relic { 8 } else { 0 }
            + if cache.run_history { 3 } else { 0 }
            + if player.is_some() { 4 } else { 0 }
    } else {
        64 + if cache.route_relic { 8 } else { 0 }
    };
    let mut buf = Buf::new(head_cap);
    let st = static_of(cache, run).clone();
    runctx(
        &mut buf,
        d,
        run,
        &st.fm,
        st.bosses.len(),
        &d.sel,
        room,
        encounter,
        run.char_id(cache.chars),
    );
    if let Some(snap) = snap {
        let (m, u, e) = pile_summary(
            list_or_empty(snap, "draw_unknown"),
            &[
                list_or_empty(snap, "draw_top"),
                list_or_empty(snap, "draw_bottom"),
            ],
        );
        summary(&mut buf, "SUM_DRAW", &m, u, e);
        let (m, u, e) = pile_summary(list_or_empty(snap, "discard"), &[]);
        summary(&mut buf, "SUM_DISCARD", &m, u, e);
        let (m, u, e) = pile_summary(list_or_empty(snap, "exhaust"), &[]);
        summary(&mut buf, "SUM_EXHAUST", &m, u, e);
    } else {
        for s in ["SUM_DRAW", "SUM_DISCARD", "SUM_EXHAUST"] {
            summary(&mut buf, s, &Members::default(), 0, 0);
        }
    }
    // SUM_DECK
    let mut m = Members::default();
    let mut n_upg = 0;
    for (cid, up) in &run.deck {
        m.add(vocab::load().id(Reg::Card, Some(cid)), 1.0);
        if *up {
            n_upg += 1;
        }
    }
    summary(
        &mut buf,
        "SUM_DECK",
        &m,
        n_upg,
        i64::try_from(run.n_ench).unwrap_or(0),
    );
    let mut rel = Members::default();
    for r in &run.relics {
        rel.add(vocab::load().id(Reg::Relic, Some(r)), 1.0);
    }
    summary(&mut buf, "SUM_RELICS", &rel, 0, 0);
    let act = f64::from(run.act());
    for (k, b) in st.bosses.iter().take(MAX_BOSS_TOKENS).enumerate() {
        let t = buf.new_tok(const { schema::sec("BOSS") }, 0);
        buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Encounter, Some(b)));
        #[allow(clippy::cast_precision_loss)]
        buf.f(t, const { xf("B_ORDER") }, k as f64);
        buf.f(t, const { xf("B_ACT") }, act / 3.0);
    }
    if cache.run_history {
        let hist = run.rm.run_state.run_history();
        run_history_tokens(&mut buf, &hist);
    }
    if cache.route_relic {
        route_context_tokens(&mut buf, d, &st);
    }
    if let Some(p) = player {
        chars_tokens(&mut buf, p);
    }
    (buf, st)
}

fn write_route_cols(buf: &mut Buf, t: usize, st: &[f64; 8]) {
    buf.f(t, const { xf("M_ELITE_MIN") }, st[0] / 5.0);
    buf.f(t, const { xf("M_ELITE_MAX") }, st[1] / 5.0);
    buf.f(t, const { xf("M_REST_MIN") }, st[2] / 5.0);
    buf.f(t, const { xf("M_REST_MAX") }, st[3] / 5.0);
    buf.f(t, const { xf("M_SHOP_MAX") }, st[4] / 5.0);
    buf.f(t, const { xf("M_UNKNOWN_MAX") }, st[5] / 5.0);
    buf.f(t, const { xf("M_FIGHTS_TO_REST") }, st[6] / 5.0);
    buf.f(t, const { xf("M_ROWS_LEFT") }, st[7] / 17.0);
}

#[allow(clippy::cast_precision_loss)]
fn route_context_tokens(buf: &mut Buf, d: &Decision, st: &Static) {
    let cached = st.route_ctx.get_or_init(|| {
        let fm = &st.fm;
        let mn = map_nodes(fm);
        let br = boss_row(fm);
        let rt = route(&mn, br);
        let cur = get(fm, "current_coord").filter(|c| truthy(c));
        let mut cr = cur
            .and_then(|c| get(c, "row"))
            .and_then(py_int)
            .unwrap_or(-1);
        let mut cur_key = cur.map(|c| (get(c, "col").and_then(py_int).unwrap_or(0), cr));
        if cur.is_none() {
            let row0: Vec<Coord> = mn.order.iter().copied().filter(|k| k.1 == 0).collect();
            if let [k] = row0[..] {
                cr = 0;
                cur_key = Some(k);
            }
        }
        let raw_kids: Vec<Coord> = match cur_key.and_then(|k| mn.nodes.get(&k)) {
            Some(n) => kids(n)
                .into_iter()
                .filter(|k| mn.nodes.contains_key(k))
                .collect(),
            None => mn.order.iter().copied().filter(|k| k.1 == cr + 1).collect(),
        };
        let unique: std::collections::BTreeSet<Coord> = raw_kids.into_iter().collect();
        let next_items: Vec<(i16, i64, [f64; 8])> = unique
            .into_iter()
            .take(schema::MAX_ROUTE_NEXT)
            .filter_map(|k| {
                let s = *rt.get(&k)?;
                let rid = room_of_node(&node_type(mn.nodes[&k]));
                Some((rid, k.0, s))
            })
            .collect();
        let rooms: std::collections::BTreeSet<i16> =
            next_items.iter().map(|&(rid, _, _)| rid).collect();
        let ctx_room = if rooms.len() == 1 {
            *rooms.iter().next().unwrap_or(&0)
        } else {
            0
        };
        let rows_left = (br - cr).max(0) as f64;
        let agg = if next_items.is_empty() {
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, rows_left]
        } else {
            let mn_ = |i: usize| {
                next_items
                    .iter()
                    .map(|(_, _, k)| k[i])
                    .fold(f64::INFINITY, f64::min)
            };
            let mx_ = |i: usize| {
                next_items
                    .iter()
                    .map(|(_, _, k)| k[i])
                    .fold(f64::NEG_INFINITY, f64::max)
            };
            [
                mn_(0),
                mx_(1),
                mn_(2),
                mx_(3),
                mx_(4),
                mx_(5),
                mn_(6),
                rows_left,
            ]
        };
        let n_next = i64::try_from(next_items.len()).unwrap_or(0);
        let n_toks = 1 + next_items.len();
        let mut slab = Buf::new(n_toks);
        let t = slab.new_tok(const { schema::sec("ROUTE_CTX") }, 0);
        slab.c(t, const { xc("X_ROOM") }, ctx_room);
        slab.c(t, const { xc("X_POS") }, pos(n_next));
        write_route_cols(&mut slab, t, &agg);
        for &(room_id, col, ref item_st) in &next_items {
            let nt = slab.new_tok(const { schema::sec("ROUTE_NEXT") }, 0);
            slab.c(nt, const { xc("X_ROOM") }, room_id);
            slab.c(nt, const { xc("X_POS") }, pos(col));
            write_route_cols(&mut slab, nt, item_st);
        }
        RouteCtxCache {
            n_toks,
            cat: slab.cat,
            cont: slab.cont,
            sec: slab.sec,
            flags: slab.flags,
        }
    });
    let take = if d.dtype == dt::MAP { 1 } else { cached.n_toks };
    buf.cat.extend_from_slice(&cached.cat[..take * N_CAT]);
    buf.cont.extend_from_slice(&cached.cont[..take * N_CONT]);
    buf.sec.extend_from_slice(&cached.sec[..take]);
    buf.flags.extend_from_slice(&cached.flags[..take]);
}

fn run_history_tokens(buf: &mut Buf, h: &sts2_core::RunHistory) {
    let t = buf.new_tok(const { schema::sec("HIST_CTX") }, 0);
    buf.c(
        t,
        const { xc("X_ID_MAIN") },
        vid_s(Reg::Encounter, h.act_elite_encounters.last().copied()),
    );
    buf.c(
        t,
        const { xc("X_ID_AUX") },
        vid_s(Reg::Encounter, h.act_normal_encounters.last().copied()),
    );
    buf.f(
        t,
        const { xf("H_MONSTERS") },
        f64::from(h.monster_combats_this_act) / 10.0,
    );
    buf.f(
        t,
        const { xf("H_ELITES") },
        f64::from(h.elite_combats_this_act) / 5.0,
    );
    buf.f(
        t,
        const { xf("H_EVENTS") },
        f64::from(h.events_visited_this_act) / 10.0,
    );
    buf.f(
        t,
        const { xf("H_UNK_MONSTER") },
        f64::from(h.unk_monster_prob),
    );
    buf.f(t, const { xf("H_UNK_SHOP") }, f64::from(h.unk_shop_prob));
    buf.f(
        t,
        const { xf("H_UNK_TREASURE") },
        f64::from(h.unk_treasure_prob),
    );

    let mut enc = Members::default();
    for &e in &h.act_normal_encounters {
        enc.add(vocab::load().id(Reg::Encounter, Some(e)), 1.0);
    }
    for &e in &h.act_elite_encounters {
        enc.add(vocab::load().id(Reg::Encounter, Some(e)), 2.0);
    }
    let p = buf.len();
    let _ = buf.new_tok(const { schema::sec("HIST_ENCOUNTERS") }, TF_POOLED);
    let p16 = u16::try_from(p).unwrap_or(u16::MAX);
    for &(id, w) in &enc.v {
        if id != 0 {
            buf.pool_tok.push(p16);
            buf.pool_vid.push(id);
            buf.pool_w.push(w);
        }
    }

    let mut ev = Members::default();
    for &e in &h.visited_events {
        ev.add(vocab::load().id(Reg::Event, Some(e)), 1.0);
    }
    let p = buf.len();
    let _ = buf.new_tok(const { schema::sec("HIST_EVENTS") }, TF_POOLED);
    let p16 = u16::try_from(p).unwrap_or(u16::MAX);
    for &(id, w) in &ev.v {
        if id != 0 {
            buf.pool_tok.push(p16);
            buf.pool_vid.push(id);
            buf.pool_w.push(w);
        }
    }
}

// ── combat ───────────────────────────────────────────────────────────────

/// `combat_picks(snap, acts)`: option indices already picked in the open
/// choice.
fn combat_picks(snap: &Value, acts: &[Value]) -> Vec<usize> {
    let Some(ch) = get(snap, "choice").filter(|c| !c.is_null()) else {
        return Vec::new();
    };
    let offered: Vec<i64> = acts
        .iter()
        .filter(|a| get(a, "action").and_then(Value::as_str) == Some("choose"))
        .filter_map(|a| {
            let s = list_or_empty(a, "selection");
            s.first().and_then(py_int)
        })
        .collect();
    (0..list_or_empty(ch, "options").len())
        .filter(|i| !i64::try_from(*i).is_ok_and(|ii| offered.contains(&ii)))
        .collect()
}

fn intent_kind(i: &Value) -> String {
    let k = get(i, "kind").map_or_else(|| "Unknown".to_owned(), py_str);
    if k == "MultiAttack" {
        "Attack".to_owned()
    } else {
        k
    }
}

/// `_intent_cols` for enemy `j`: (cat column, value) and (cont column,
/// f32 value) writes.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn intent_cols(j: usize, tele: &Value, fc: &Value) -> (Vec<(usize, i16)>, Vec<(usize, f32)>) {
    let mut cats = Vec::new();
    let mut conts = Vec::new();
    if let Some(row) = tele.as_array().and_then(|a| a.get(j)) {
        let ints = row.as_array().map_or(&[][..], Vec::as_slice);
        conts.push((
            const { xf("E_N_INTENTS") },
            (ints.len() as f64 / 3.0) as f32,
        ));
        for (k, (c_kind, c_eff, c_times)) in [
            (
                1usize,
                (
                    const { xc("X_INTENT_T2") },
                    const { xf("E_T2_EFF") },
                    const { xf("E_T2_TIMES") },
                ),
            ),
            (
                2,
                (
                    const { xc("X_INTENT_T3") },
                    const { xf("E_T3_EFF") },
                    const { xf("E_T3_TIMES") },
                ),
            ),
        ] {
            if let Some(i) = ints.get(k) {
                cats.push((c_kind, schema::intent_id(&intent_kind(i))));
                let eff = match get(i, "effective_amount") {
                    Some(v) => Some(v),
                    None => get(i, "amount"),
                };
                conts.push((c_eff, (ff(eff) / 30.0) as f32));
                conts.push((c_times, (ff(get(i, "times")) / 5.0) as f32));
            }
        }
    }
    if let Some(row) = fc.as_array().and_then(|a| a.get(j)) {
        let steps = row.as_array().map_or(&[][..], Vec::as_slice);
        let fcs = [
            (
                const { xc("X_FC1") },
                const { xf("E_F1_CERT") },
                const { xf("E_F1_AMT") },
                const { xf("E_F1_TIMES") },
                const { xf("E_F1_TOT") },
            ),
            (
                const { xc("X_FC2") },
                const { xf("E_F2_CERT") },
                const { xf("E_F2_AMT") },
                const { xf("E_F2_TIMES") },
                const { xf("E_F2_TOT") },
            ),
            (
                const { xc("X_FC3") },
                const { xf("E_F3_CERT") },
                const { xf("E_F3_AMT") },
                const { xf("E_F3_TIMES") },
                const { xf("E_F3_TOT") },
            ),
        ];
        for (st, (c_fc, c_cert, c_amt, c_times, c_tot)) in steps.iter().take(3).zip(fcs) {
            let cert = ff(get(st, "certainty"));
            let ints = list_or_empty(st, "intents");
            let head = ints.first().filter(|h| truthy(h));
            let id = head.map_or(0, |h| schema::intent_id(&intent_kind(h)));
            cats.push((c_fc, id));
            let atk = pysum(ints.iter().map(tactical::attack_total));
            conts.push((c_cert, cert as f32));
            conts.push((
                c_amt,
                (ff(head.and_then(|h| get(h, "amount"))) / 30.0) as f32,
            ));
            conts.push((
                c_times,
                (ff(head.and_then(|h| get(h, "times"))) / 5.0) as f32,
            ));
            conts.push((c_tot, (atk / 50.0) as f32));
        }
    }
    (cats, conts)
}

/// `_star_cost(c, stars)`: `C_STAR_COST` of hand card `c`, its star cost now
/// (`star_cost_live`) / 5, a star-X card's (-1) the stars it would spend (all
/// of them), 0 without one.
fn star_cost(c: &Value, stars: f64) -> f64 {
    match get(c, "star_cost_live").filter(|v| !v.is_null()) {
        None => 0.0,
        Some(v) if py_int(v) == Some(-1) => stars / 5.0,
        Some(v) => ff(Some(v)) / 5.0,
    }
}

/// `_class_reps(d)`: per member, the member its class applies. A live value
/// on an action token is its representative's, so the members of a class
/// stay token-identical: the honest merge key does not see a per-instance
/// live value (a pile card's Sly this turn; a free-this-turn star cost on an
/// Ironclad fight, which `env::combat_keys` splits on for every other
/// character, GH #1407).
fn class_reps(d: &Decision) -> Vec<usize> {
    d.classes.iter().map(|&c| d.members[c][0]).collect()
}

/// `_chars_trailing`: the trailing columns only a "chars" row has (GH #1197,
/// SCHEMA.md 13.2): star cost on HAND / ACT_PLAY (the class
/// representative's, [`class_reps`]), the turn counters and Doom on STATE,
/// armed relics.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn chars_trailing(
    xcont: &mut [f32],
    sec: &[u8],
    a0: usize,
    snap: &Value,
    acts: &[Value],
    player: &Value,
    reps: &[usize],
    star_hand: &[Value],
) {
    let fo = SCTX_N_CONT;
    let fw = N_CONT - SCTX_N_CONT;
    let mut put = |ti: usize, col: usize, v: f64| xcont[ti * fw + col - fo] = v as f32;
    let stars = ff(get(snap, "player").and_then(|p| get(p, "stars")));
    let hand_tok = (0..a0).filter(|&i| sec[i] == const { schema::sec("HAND") });
    for (i, ti) in hand_tok.enumerate() {
        if let Some(c) = star_hand.get(i) {
            put(ti, const { xf("C_STAR_COST") }, star_cost(c, stars));
        }
    }
    for k in 0..acts.len() {
        let a = &acts[reps[k]];
        if get(a, "action").and_then(Value::as_str) == Some("play")
            && sec[a0 + k] == const { schema::sec("ACT_PLAY") }
        {
            let i = get(a, "card_index").and_then(py_int).unwrap_or(-1);
            if let Some(c) = usize::try_from(i).ok().and_then(|i| star_hand.get(i)) {
                put(a0 + k, const { xf("C_STAR_COST") }, star_cost(c, stars));
            }
        }
    }
    put(
        0,
        const { xf("S_DISCARDS_TURN") },
        ff(get(player, "discards_this_turn")) / 10.0,
    );
    put(
        0,
        const { xf("S_ATTACKS_TURN") },
        ff(get(player, "attacks_played_this_turn")) / 10.0,
    );
    put(
        0,
        const { xf("S_PLAYER_DOOMED") },
        tactical::player_doomed(snap),
    );
    let relics = list_or_empty(player, "relics");
    let relic_tok = (0..a0).filter(|&i| sec[i] == const { schema::sec("RELIC") });
    for (j, ti) in relic_tok.enumerate() {
        if let Some(r) = relics.get(j) {
            let armed = get(r, "armed").is_some_and(truthy);
            put(ti, const { xf("R_ARMED") }, f64::from(u8::from(armed)));
        }
    }
}

/// `_is_sly(card)`: Sly now, the keyword or Sly this turn, in a hand card's
/// `flags` or a pile card's `pile_flags`.
fn is_sly(card: Option<&Value>) -> bool {
    let Some(card) = card.filter(|c| truthy(c)) else {
        return false;
    };
    list_or_empty(card, "flags")
        .iter()
        .chain(list_or_empty(card, "pile_flags"))
        .any(|f| matches!(f.as_str(), Some("sly" | "sly_turn")))
}

/// `_chars_sctx`: the S_ctx columns a "chars" row prices live (GH #1197,
/// SCHEMA.md 13.5), written over the S_ctx block's values: `DMG_PREV` and
/// `T_DMG` from `dmg_live` (`dmg x hits`, the block's own scaling),
/// `BLK_PREV` from `blk_live`, on HAND and ACT_PLAY; `SLY` on ACT_CHOOSE.
/// An action token takes its class representative's values ([`class_reps`]).
/// Reads native [`sts2_wire::emit::CombatLive`] directly (no JSON clone).
#[allow(clippy::cast_possible_truncation)]
fn chars_sctx(
    tk: &mut sctx::SctxTokens,
    snap: &Value,
    acts: &[Value],
    reps: &[usize],
    bv: &CombatState,
    d_bv: &Value,
    live: &sts2_wire::emit::CombatLive,
) {
    const DMG_PREV: usize = const { sc("DMG_PREV") };
    const BLK_PREV: usize = const { sc("BLK_PREV") };
    const T_DMG: usize = const { sc("T_DMG") };
    const SLY: usize = const { sc("SLY") };
    const W: usize = SCTX_N_CONT;
    let a0 = tk.len() - tk.n_act;
    let hand_len = list_or_empty(snap, "hand").len();
    let card_cols = |cont: &mut [f32], ti: usize, idx: usize| {
        let mut mx: Option<f64> = None;
        if let Some(m) = live.dmg.get(idx) {
            for &(d, h) in m.values() {
                let x = f64::from(d) * f64::from(h);
                if mx.is_none_or(|cur| x > cur) {
                    mx = Some(x);
                }
            }
        }
        cont[ti * W + DMG_PREV] = (mx.unwrap_or(0.0) / 30.0) as f32;
        let blk = live.blk.get(idx).copied().flatten().map_or(0.0, f64::from);
        cont[ti * W + BLK_PREV] = (blk / 20.0) as f32;
    };
    let mut hi = 0usize;
    for ti in 0..a0 {
        if tk.sec[ti] == const { schema::sec("HAND") } {
            if hi < hand_len {
                card_cols(&mut tk.cont, ti, hi);
            }
            hi += 1;
        }
    }
    let ch = get(snap, "choice").filter(|c| !c.is_null());
    let n_enemies = list_or_empty(snap, "enemies").len();
    let mut pc_cards: Option<Vec<Value>> = None;
    for k in 0..acts.len() {
        let ti = a0 + k;
        let act = &acts[reps[k]];
        if tk.sec[ti] == const { schema::sec("ACT_PLAY") } {
            let i = get(act, "card_index").and_then(py_int).unwrap_or(-1);
            let Some(idx) = usize::try_from(i).ok().filter(|&idx| idx < hand_len) else {
                continue;
            };
            card_cols(&mut tk.cont, ti, idx);
            let tix = get(act, "target_index")
                .filter(|v| !v.is_null())
                .and_then(py_int);
            if let Some(tix) = tix
                .and_then(|t| usize::try_from(t).ok())
                .filter(|&t| t < n_enemies)
            {
                let v = live
                    .dmg
                    .get(idx)
                    .and_then(|m| m.get(&tix))
                    .map_or(0.0, |&(d, h)| f64::from(d) * f64::from(h));
                tk.cont[ti * W + T_DMG] = (v / 30.0) as f32;
            }
        } else if tk.sec[ti] == const { schema::sec("ACT_CHOOSE") } && ch.is_some() {
            let pcc = pc_cards.get_or_insert_with(|| {
                sts2_wire::emit::pending_choice(bv)
                    .and_then(|pc| get(&pc, "cards").and_then(Value::as_array).cloned())
                    .unwrap_or_default()
            });
            let card = list_or_empty(act, "selection")
                .first()
                .and_then(py_int)
                .and_then(|s| usize::try_from(s).ok())
                .and_then(|s| pcc.get(s))
                .filter(|o| truthy(o))
                .and_then(|opt| {
                    let key = match get(opt, "pile").map(py_str).as_deref() {
                        Some("hand") => "hand",
                        Some("draw") => "draw_pile",
                        Some("discard") => "discard_pile",
                        Some("exhaust") => "exhaust_pile",
                        _ => "",
                    };
                    let pile = get(d_bv, "deck").and_then(|dk| get(dk, key))?;
                    at(Some(pile), get(opt, "index")).cloned()
                });
            tk.cont[ti * W + SLY] = f32::from(u8::from(is_sly(card.as_ref())));
        }
    }
}

/// `_choice_ench(pc_cards, s, piles)`.
fn choice_ench(pc_cards: &[Value], s: usize, piles: &Value) -> i16 {
    let Some(opt) = pc_cards.get(s).filter(|o| truthy(o)) else {
        return 0;
    };
    let pile_key = match get(opt, "pile").map(py_str).as_deref() {
        Some("hand") => "hand",
        Some("draw") => "draw_pile",
        Some("discard") => "discard_pile",
        Some("exhaust") => "exhaust_pile",
        _ => "",
    };
    let Some(pile) = get(piles, pile_key).filter(|p| !p.is_null()) else {
        return 0;
    };
    let Some(card) = at(Some(pile), get(opt, "index")).filter(|c| truthy(c)) else {
        return 0;
    };
    let name = ench_name(get(card, "enchantment"));
    vid_s(Reg::Enchantment, name.as_deref())
}

/// The id gather (`_id_tables`): `(MAIN, MOD, REL, MAIN fallback)` content
/// ids of an S_ctx token of section `s`.
fn sctx_ids(s: u8, row: &[i16]) -> [u16; 4] {
    use schema::sec;
    const CARD: usize = slot("card");
    const ENCH: usize = slot("enchantment");
    const MON: usize = slot("monster");
    const REL: usize = slot("relic");
    const POT: usize = slot("potion");
    const POW: usize = slot("power");
    let l = sctx::luts();
    let g = |sl: usize| -> u16 {
        let i = usize::try_from(row[sl]).unwrap_or(0);
        l[sl].get(i).copied().unwrap_or(0)
    };
    match s {
        x if x == const { sec("HAND") }
            || x == const { sec("DRAW_UNK") }
            || x == const { sec("DRAW_TOP") }
            || x == const { sec("DRAW_BOT") }
            || x == const { sec("DISCARD") }
            || x == const { sec("EXHAUST") }
            || x == const { sec("PLAY") } =>
        {
            [g(CARD), g(ENCH), 0, 0]
        }
        x if x == const { sec("ACT_PLAY") } => [g(CARD), g(ENCH), g(MON), 0],
        x if x == const { sec("RELIC") } => [g(REL), 0, 0, 0],
        x if x == const { sec("POTION") } || x == const { sec("ACT_POTION") } => [g(POT), 0, 0, 0],
        x if x == const { sec("PPOWER") } => [g(POW), 0, 0, 0],
        x if x == const { sec("EPOWER") } => [g(POW), 0, g(MON), g(CARD)],
        x if x == const { sec("ENEMY") } => [g(MON), 0, 0, 0],
        x if x == const { sec("EHIST") } => [0, 0, g(MON), 0],
        _ => [0, 0, 0, 0],
    }
}

fn i16_of(x: u16) -> i16 {
    i16::try_from(x).unwrap_or(i16::MAX)
}

#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
fn encode_combat(
    d: &Decision,
    rm: &RunManager,
    cache: &mut TokCache,
    rare: Option<&RareMap>,
) -> Result<TokRow, String> {
    let cv = d
        .combat
        .as_ref()
        .ok_or("combat decision without a combat view")?;
    let bv: &CombatState = &cv.bv;
    let acts = &d.obs_actions;
    let run = Run::new_combat(rm);
    // The row carries the "chars" fill event: its live keys, and only here.
    let no_player = Value::Object(serde_json::Map::new());
    let player =
        (run.char_id(cache.chars) != 0).then(|| get(&cv.d_bv, "player").unwrap_or(&no_player));
    let live_piles_snap = player.and_then(|_| snapshot::live_piles_if_any(&cv.snap, &cv.d_bv));
    let snap = live_piles_snap.as_ref().unwrap_or(&cv.snap);
    let live_data = player.map(|_| sts2_wire::emit::combat_live(bv));
    let reps_opt = player.map(|_| class_reps(d));
    let picked = combat_picks(snap, acts);
    let (hb, _fm) = head(
        d,
        &run,
        cache,
        Some(snap),
        Some(cv.room),
        cv.encounter_id,
        player,
    );
    let rl2 = Rl2::of(bv);
    let mut tk = sctx::tokens(snap, acts, &rl2)?;
    if let (Some(live), Some(reps)) = (live_data.as_ref(), reps_opt.as_deref()) {
        chars_sctx(&mut tk, snap, acts, reps, bv, &cv.d_bv, live);
    }
    let tele = sts2_wire::emit::combat::enemy_telegraphs(bv).map_err(|e| e.to_string())?;
    let fc = sts2_wire::emit::combat::enemy_intent_forecast(bv, 3).map_err(|e| e.to_string())?;
    let n_mem = acts.len();
    if tk.n_act != n_mem {
        return Err(format!(
            "S_ctx built {} action tokens for {n_mem} members",
            tk.n_act
        ));
    }
    let t = tk.len();
    let lo = hb.len();
    let n = lo + t;
    let a0 = t - n_mem;

    // cat: head rows, then S_ctx slots + trailing columns.
    let mut cat = hb.cat;
    cat.reserve(t * N_CAT);
    let mut xcat = vec![0i16; t * (N_CAT - SCTX_N_CAT)];
    let mut xcont = vec![0f32; t * (N_CONT - SCTX_N_CONT)];
    let xo = SCTX_N_CAT;
    let fo = SCTX_N_CONT;
    let xw = N_CAT - SCTX_N_CAT;
    let fw = N_CONT - SCTX_N_CONT;
    let setc = |xcat: &mut [i16], ti: usize, col: usize, v: i16| xcat[ti * xw + col - xo] = v;
    for ti in 0..t {
        let ids = sctx_ids(tk.sec[ti], tk.cat_row(ti));
        let main = if ids[0] > 0 { ids[0] } else { ids[3] };
        setc(&mut xcat, ti, const { xc("X_ID_MAIN") }, i16_of(main));
        setc(&mut xcat, ti, const { xc("X_ID_MOD") }, i16_of(ids[1]));
        setc(&mut xcat, ti, const { xc("X_ID_REL") }, i16_of(ids[2]));
    }
    // Action tokens: kind, potion slot and target, choose content.
    for (k, &kind) in d.kinds.iter().enumerate() {
        setc(&mut xcat, a0 + k, const { xc("X_KIND") }, i16::from(kind));
    }
    let ch = get(snap, "choice").filter(|c| !c.is_null());
    let piles = get(&cv.d_bv, "deck")
        .filter(|p| truthy(p))
        .unwrap_or(&Value::Null);
    let d_hand = list_or_empty(piles, "hand");
    let enemies = list_or_empty(snap, "enemies");
    let mut pc_cards: Option<Vec<Value>> = None;
    for (k, &kind) in d.kinds.iter().enumerate() {
        let a = &acts[k];
        if kind == ak::POTION || kind == ak::POTION_TARGET {
            let rep = &acts[d.members[d.classes[k]][0]];
            let s = get(rep, "slot")
                .and_then(py_int)
                .ok_or("potion action without slot")?;
            setc(&mut xcat, a0 + k, const { xc("X_POS") }, pos(s));
            if let Some(ti) = get(a, "target_index").filter(|v| !v.is_null()) {
                let e = at(get(snap, "enemies"), Some(ti)).filter(|e| truthy(e));
                let id = e.map_or(0, |e| vid(Reg::Monster, get(e, "kind")));
                setc(&mut xcat, a0 + k, const { xc("X_ID_REL") }, id);
            }
        } else if kind == ak::CHOOSE {
            let Some(ch) = ch else { continue };
            let s0 = list_or_empty(a, "selection")
                .first()
                .and_then(py_int)
                .ok_or("choose action without selection")?;
            let opts = get(ch, "options");
            let Some(opt) = at(opts, Some(&Value::from(s0))) else {
                continue;
            };
            let pcc = pc_cards.get_or_insert_with(|| {
                sts2_wire::emit::pending_choice(bv)
                    .and_then(|pc| get(&pc, "cards").and_then(Value::as_array).cloned())
                    .unwrap_or_default()
            });
            setc(
                &mut xcat,
                a0 + k,
                const { xc("X_ID_MAIN") },
                vid(Reg::Card, get(opt, "id")),
            );
            let su = usize::try_from(s0).unwrap_or(usize::MAX);
            setc(
                &mut xcat,
                a0 + k,
                const { xc("X_ID_MOD") },
                choice_ench(pcc, su, piles),
            );
        }
    }
    // Potion tokens: the belt slot (the snapshot drops empty slots).
    let pm: Vec<usize> = (0..a0)
        .filter(|&i| tk.sec[i] == const { schema::sec("POTION") })
        .collect();
    if !pm.is_empty() {
        let belt = get(&cv.d_bv, "player")
            .and_then(|p| get(p, "potions"))
            .map_or(&[][..], |b| b.as_array().map_or(&[][..], Vec::as_slice));
        let mut slots: Vec<usize> = belt
            .iter()
            .enumerate()
            .filter(|(_, p)| truthy(p))
            .map(|(i, _)| i)
            .collect();
        if slots.is_empty() {
            slots = (0..pm.len()).collect();
        }
        for (j, &ti) in pm.iter().enumerate() {
            let s = slots.get(j).copied().unwrap_or(j);
            setc(
                &mut xcat,
                ti,
                const { xc("X_POS") },
                pos(i64::try_from(s).unwrap_or(62)),
            );
        }
    }
    // Picks: the hand cards an open multi-pick choice has selected.
    if let (false, Some(ch)) = (picked.is_empty(), ch) {
        let hand_tok: Vec<usize> = (0..a0)
            .filter(|&i| tk.sec[i] == const { schema::sec("HAND") })
            .collect();
        let opts = list_or_empty(ch, "options");
        for i in &picked {
            let hi = opts
                .get(*i)
                .filter(|o| truthy(o))
                .and_then(|o| get(o, "hand_index"))
                .filter(|h| !h.is_null())
                .and_then(py_int);
            if let Some(hi) = hi.and_then(|h| usize::try_from(h).ok()) {
                if hi < hand_tok.len() {
                    xcont[hand_tok[hi] * fw + const { xf("K_PICKED") } - fo] = 1.0;
                }
            }
        }
    }
    // Tactical and intent columns per enemy.
    let (md, kill, loss, first) = if let (Some(p), Some(live)) = (player, live_data.as_ref()) {
        tactical::tactical_live_native(snap, acts, p, live, d_hand)
    } else {
        let (md, kill, loss) = tactical::tactical(snap, acts);
        (md, kill, loss, Vec::new())
    };
    let doomed = player.map_or_else(Vec::new, |_| tactical::doomed(snap));
    if let (Some(p), Some(reps)) = (player, reps_opt.as_deref()) {
        chars_trailing(&mut xcont, &tk.sec, a0, snap, acts, p, reps, d_hand);
    }
    let em: Vec<usize> = (0..a0)
        .filter(|&i| tk.sec[i] == const { schema::sec("ENEMY") })
        .collect();
    let imp = impaled(player);
    for (j, &ti) in em.iter().enumerate() {
        if let Some(&(_, n)) = imp.iter().find(|(e, _)| *e == j) {
            setc(&mut xcat, ti, const { xc("X_FOOL1") }, n);
        }
        xcont[ti * fw + const { xf("E_MAXDMG") } - fo] =
            md.get(j).map_or(0.0, |m| (m / 50.0) as f32);
        xcont[ti * fw + const { xf("E_KILLABLE") } - fo] = kill.get(j).map_or(0.0, |k| *k as f32);
        if let Some(x) = doomed.get(j) {
            xcont[ti * fw + const { xf("E_DOOMED") } - fo] = *x as f32;
        }
        if let Some(x) = first.get(j) {
            xcont[ti * fw + const { xf("E_DIES_FIRST") } - fo] = *x as f32;
        }
        let dead = enemies
            .get(j)
            .is_some_and(|e| get(e, "is_dead").is_some_and(truthy));
        if !dead {
            let (cats, conts) = intent_cols(j, &tele, &fc);
            for (col, v) in cats {
                xcat[ti * xw + col - xo] |= v;
            }
            for (col, v) in conts {
                xcont[ti * fw + col - fo] += v;
            }
        }
    }
    xcont[const { xf("S_HP_LOSS_END") } - fo] = (loss / 50.0) as f32;

    for ti in 0..t {
        let at = cat.len();
        cat.extend_from_slice(tk.cat_row(ti));
        if let Some(rare) = rare {
            rare.apply(&mut cat[at..at + SCTX_N_CAT]);
        }
        cat.extend_from_slice(&xcat[ti * xw..(ti + 1) * xw]);
    }
    let mut cont = hb.cont;
    cont.reserve(t * N_CONT);
    for ti in 0..t {
        let r = &tk.cont[ti * SCTX_N_CONT..(ti + 1) * SCTX_N_CONT];
        cont.extend(r.iter().map(|&x| to_f16(x)));
        cont.extend(xcont[ti * fw..(ti + 1) * fw].iter().map(|&x| to_f16(x)));
    }
    let mut sec = hb.sec;
    sec.reserve(t);
    sec.extend_from_slice(&tk.sec);
    let mut flags = hb.flags;
    flags.reserve(t);
    flags.extend(std::iter::repeat_n(TF_TEACHER, t));
    let a0n = n - n_mem;
    for f in &mut flags[a0n..] {
        *f |= TF_OPTION | TF_HIDDEN;
    }
    let reps: Vec<usize> = d.members.iter().map(|m| m[0]).collect();
    for &r in &reps {
        flags[a0n + r] = TF_TEACHER | TF_OPTION | TF_REP;
    }
    let u16_of = |x: usize| u16::try_from(x).unwrap_or(u16::MAX);
    let mem_tok: Vec<u16> = (0..n_mem).map(|i| u16_of(a0n + i)).collect();
    let cls_tok: Vec<u16> = reps.iter().map(|&r| mem_tok[r]).collect();
    let row = TokRow {
        cat,
        cont,
        sec,
        tok_flags: flags,
        mem_tok,
        mem_class: d.classes.iter().map(|&c| u16_of(c)).collect(),
        cls_tok,
        cls_kind: reps.iter().map(|&r| d.kinds[r]).collect(),
        pool_tok: hb.pool_tok,
        pool_vid: hb.pool_vid,
        pool_w: hb.pool_w.iter().map(|&w| w_to_f16(w)).collect(),
        sctx_lo: lo,
        n_sctx: t,
        dtype: d.dtype,
        is_combat: true,
        ..TokRow::default()
    };
    Ok(row)
}

/// `check_members_identical`: the members of one combat class tokenize
/// identically except in `hand_slot`. Only the training row runs it
/// ([`encode_with`]'s `check`): inference ([`encode`], the driver, the
/// workbench) never did, and must not start failing positions it served.
fn check_members_identical(r: &TokRow, members: &[Vec<usize>]) -> Result<(), String> {
    if members.len() == r.mem_tok.len() {
        return Ok(());
    }
    const HS: usize = const { slot("hand_slot") };
    for (i, &mt) in r.mem_tok.iter().enumerate() {
        let rf = r.cls_tok[usize::from(r.mem_class[i])];
        if mt == rf {
            continue;
        }
        let (a, b) = (usize::from(mt), usize::from(rf));
        let ca = &r.cat[a * N_CAT..(a + 1) * N_CAT];
        let cb = &r.cat[b * N_CAT..(b + 1) * N_CAT];
        let cat_diff = (0..N_CAT).any(|c| c != HS && ca[c] != cb[c]);
        if cat_diff || r.cont[a * N_CONT..(a + 1) * N_CONT] != r.cont[b * N_CONT..(b + 1) * N_CONT]
        {
            let bad: Vec<&Vec<usize>> = members.iter().filter(|m| m.len() > 1).collect();
            return Err(format!(
                "SchemaError: members of one class tokenize differently: {bad:?}"
            ));
        }
    }
    Ok(())
}

// ── out of combat ────────────────────────────────────────────────────────

fn card_cats(buf: &mut Buf, t: usize, cid: &Value, up: bool, ench: Option<&Value>) {
    let tv = sctx::vocab();
    buf.c(
        t,
        const { slot("upgraded") },
        tv.table(const { slot("upgraded") })
            .index(if up { "1" } else { "0" }),
    );
    let ct = if truthy(cid) {
        tv.card_type_any(&py_str(cid))
    } else {
        ""
    };
    buf.c(
        t,
        const { slot("card_type") },
        tv.table(const { slot("card_type") }).index(ct),
    );
    buf.c(t, const { xc("X_ID_MAIN") }, vid(Reg::Card, Some(cid)));
    let en = ench_name(ench);
    buf.c(
        t,
        const { xc("X_ID_MOD") },
        vid_s(Reg::Enchantment, en.as_deref()),
    );
}

fn deck_tokens(buf: &mut Buf, run: &Run<'_>) {
    // One DECK token per distinct (card, upgraded, enchantment), first-seen
    // order; the cards an open pick-N deck select picked (the "deck-select"
    // event, GH #1790: `deck_select_picked_deck`) are their own groups, with
    // K_PICKED.
    let chosen: Vec<usize> = run
        .obs
        .and_then(|o| get(o, "deck_select_picked_deck"))
        .map(|v| {
            list_or_empty_v(v)
                .iter()
                .filter_map(py_int)
                .filter_map(|i| usize::try_from(i).ok())
                .collect()
        })
        .unwrap_or_default();
    let mut groups: Vec<(String, bool, Value, bool, usize)> = Vec::new();
    for (i, (cid, up)) in run.deck.iter().enumerate() {
        let e = run.ench.get(i).cloned().unwrap_or(Value::Null);
        let p = chosen.contains(&i);
        if let Some(g) = groups
            .iter_mut()
            .find(|g| g.0 == *cid && g.1 == *up && g.2 == e && g.3 == p)
        {
            g.4 += 1;
        } else {
            groups.push((cid.clone(), *up, e, p, 1));
        }
    }
    for (cid, up, e, p, n) in groups {
        let t = buf.new_tok(const { schema::sec("DECK") }, 0);
        let e = (!e.is_null()).then_some(e);
        card_cats(buf, t, &Value::String(cid), up, e.as_ref());
        buf.f(t, const { sc("ENCH_AMT") }, ench_amount(e.as_ref()) / 5.0);
        #[allow(clippy::cast_precision_loss)]
        buf.f(t, const { sc("COUNT") }, n as f64 / 5.0);
        if p {
            buf.f(t, const { xf("K_PICKED") }, 1.0);
        }
    }
}

fn list_or_empty_v(v: &Value) -> &[Value] {
    v.as_array().map_or(&[], Vec::as_slice)
}

type Coord = (i64, i64);

struct MapNodes<'a> {
    order: Vec<Coord>,
    nodes: BTreeMap<Coord, &'a Value>,
}

fn map_nodes(fm: &Value) -> MapNodes<'_> {
    let mut order = Vec::new();
    let mut nodes = BTreeMap::new();
    for r in list_or_empty(fm, "rows") {
        for n in r.as_array().map_or(&[][..], Vec::as_slice) {
            let k = (
                get(n, "col").and_then(py_int).unwrap_or(0),
                get(n, "row").and_then(py_int).unwrap_or(0),
            );
            if nodes.insert(k, n).is_none() {
                order.push(k);
            }
        }
    }
    MapNodes { order, nodes }
}

fn kids(n: &Value) -> Vec<Coord> {
    list_or_empty(n, "children")
        .iter()
        .map(|c| {
            (
                get(c, "col").and_then(py_int).unwrap_or(0),
                get(c, "row").and_then(py_int).unwrap_or(0),
            )
        })
        .collect()
}

fn node_type(n: &Value) -> String {
    get(n, "type").map_or_else(|| "None".to_owned(), py_str)
}

/// `_route(nodes, boss_row)`: per node, the route summary to the boss.
#[allow(clippy::cast_precision_loss)]
fn route(mn: &MapNodes<'_>, boss_row: i64) -> BTreeMap<Coord, [f64; 8]> {
    let mut memo: BTreeMap<Coord, [f64; 8]> = BTreeMap::new();
    let mut keys = mn.order.clone();
    keys.sort_by_key(|k| -k.1); // stable, as Python's `sorted`
    for key in keys {
        let n = mn.nodes[&key];
        let typ = node_type(n);
        let b = |x: bool| f64::from(u8::from(x));
        let e = b(typ == "Elite");
        let r = b(typ == "RestSite");
        let sh = b(typ == "Shop");
        let un = b(typ == "Unknown" || typ == "Event");
        let fight = b(typ == "Monster" || typ == "Elite");
        let ks: Vec<[f64; 8]> = kids(n)
            .iter()
            .filter_map(|k| memo.get(k).copied())
            .collect();
        let st = if ks.is_empty() {
            [
                e,
                e,
                r,
                r,
                sh,
                un,
                if r == 0.0 { fight } else { 0.0 },
                (boss_row - key.1) as f64,
            ]
        } else {
            let mn_ = |i: usize| ks.iter().map(|k| k[i]).fold(f64::INFINITY, f64::min);
            let mx_ = |i: usize| ks.iter().map(|k| k[i]).fold(f64::NEG_INFINITY, f64::max);
            [
                e + mn_(0),
                e + mx_(1),
                r + mn_(2),
                r + mx_(3),
                sh + mx_(4),
                un + mx_(5),
                if r == 0.0 { fight + mn_(6) } else { 0.0 },
                (boss_row - key.1) as f64,
            ]
        };
        memo.insert(key, st);
    }
    memo
}

/// `_map_body`: MAPNODE tokens (the reachable cone, nearest rows first, at
/// most 40) and each move column's route summary.
#[allow(clippy::cast_precision_loss)]
fn map_body(buf: &mut Buf, fm: &Value, moves: &[Value]) -> BTreeMap<i64, [f64; 8]> {
    let mn = map_nodes(fm);
    let br = boss_row(fm);
    let rt = route(&mn, br);
    let cur = get(fm, "current_coord").filter(|c| truthy(c));
    let mut cr = cur
        .and_then(|c| get(c, "row"))
        .and_then(py_int)
        .unwrap_or(-1);
    let mut cur_key = cur.map(|c| (get(c, "col").and_then(py_int).unwrap_or(0), cr));
    if cur.is_none() {
        // An act's first move (GH #1616): no node is current yet and the
        // moves are the start node's children (`next_map_children_cols`),
        // so the player stands on the start node, the one node of row 0.
        let row0: Vec<Coord> = mn.order.iter().copied().filter(|k| k.1 == 0).collect();
        if let [k] = row0[..] {
            cr = 0;
            cur_key = Some(k);
        }
    }
    let start: Vec<Coord> = match cur_key.and_then(|k| mn.nodes.get(&k)) {
        Some(n) => kids(n),
        None => mn.order.iter().copied().filter(|k| k.1 == cr + 1).collect(),
    };
    // _paths_through
    let mut cnt: BTreeMap<Coord, i64> = BTreeMap::new();
    for k in &start {
        if mn.nodes.contains_key(k) {
            *cnt.entry(*k).or_insert(0) += 1;
        }
    }
    let mut keys = mn.order.clone();
    keys.sort_by_key(|k| k.1);
    for key in keys {
        let c = cnt.get(&key).copied().unwrap_or(0);
        if c == 0 {
            continue;
        }
        for k in kids(mn.nodes[&key]) {
            if mn.nodes.contains_key(&k) {
                *cnt.entry(k).or_insert(0) += c;
            }
        }
    }
    let nxt: Vec<i64> = moves
        .iter()
        .filter(|a| get(a, "action").and_then(Value::as_str) == Some("move"))
        .filter_map(|a| get(a, "col").and_then(py_int))
        .collect();
    let mut cone: Vec<Coord> = cnt.keys().copied().collect();
    cone.sort_by_key(|k| (k.1, k.0));
    cone.truncate(MAX_MAPNODES);
    for k in cone {
        let n = mn.nodes[&k];
        let t = buf.new_tok(const { schema::sec("MAPNODE") }, 0);
        buf.c(t, const { xc("X_ROOM") }, room_of_node(&node_type(n)));
        buf.c(t, const { xc("X_POS") }, pos(k.0));
        buf.f(t, const { xf("N_ROW_OFF") }, (k.1 - cr) as f64 / 17.0);
        buf.f(t, const { xf("N_COL") }, k.0 as f64 / 6.0);
        buf.f(
            t,
            const { xf("N_NEXT") },
            f64::from(u8::from(k.1 == cr + 1 && nxt.contains(&k.0))),
        );
        buf.f(t, const { xf("N_PATHS") }, (cnt[&k] as f64).ln_1p() / 5.0);
    }
    let mut out = BTreeMap::new();
    for col in nxt {
        if let Some(st) = rt.get(&(col, cr + 1)) {
            out.insert(col, *st);
        }
    }
    out
}

fn room_of_node(typ: &str) -> i16 {
    let r = match typ {
        "Monster" => "monster",
        "Elite" => "elite",
        "Boss" => "boss",
        "Shop" => "shop",
        "RestSite" => "rest_site",
        "Treasure" => "treasure",
        "Ancient" => "ancient",
        "Event" => "event",
        _ => "unknown",
    };
    schema::room_id(r).unwrap_or(2)
}

/// `honest_event_deltas` -> `event_delta_columns`: the O_EV_* values.
fn event_delta_columns(info: &Value) -> [(usize, f64); 9] {
    const F: [&str; 9] = [
        "gold_delta",
        "hp_delta",
        "max_hp_delta",
        "relics_gained",
        "relics_lost",
        "potions_gained",
        "potions_lost",
        "cards_gained",
        "cards_lost",
    ];
    let mut d: BTreeMap<&str, i64> = BTreeMap::new();
    let has_preview = F[..3]
        .iter()
        .all(|k| get(info, k).is_some_and(|v| !v.is_null()));
    if has_preview {
        for k in F {
            d.insert(
                k,
                get(info, k)
                    .filter(|v| truthy(v))
                    .and_then(py_int)
                    .unwrap_or(0),
            );
        }
        if d["relics_gained"] > 0 {
            for k in [
                "gold_delta",
                "hp_delta",
                "max_hp_delta",
                "potions_gained",
                "cards_gained",
            ] {
                d.insert(k, 0);
            }
            d.insert("relics_gained", 1);
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let g = |k: &str| d.get(k).copied().unwrap_or(0) as f64;
    [
        (const { xf("O_EV_GOLD") }, g("gold_delta") / 100.0),
        (const { xf("O_EV_HP") }, g("hp_delta") / 20.0),
        (const { xf("O_EV_MAXHP") }, g("max_hp_delta") / 10.0),
        (const { xf("O_EV_RELICS_GAIN") }, g("relics_gained") / 1.0),
        (const { xf("O_EV_POTIONS_GAIN") }, g("potions_gained") / 3.0),
        (const { xf("O_EV_CARDS_GAIN") }, g("cards_gained") / 3.0),
        (const { xf("O_EV_CARDS_LOSE") }, g("cards_lost") / 3.0),
        (const { xf("O_EV_RELICS_LOSE") }, g("relics_lost") / 3.0),
        (const { xf("O_EV_POTIONS_LOSE") }, g("potions_lost") / 3.0),
    ]
}

/// `_neow_relic((label, option_id))`.
fn neow_relic(opt: &Value) -> i16 {
    let v = vocab::load();
    for k in ["label", "option_id"] {
        if let Some(s) = get(opt, k).filter(|s| truthy(s)) {
            let s = py_str(s);
            if v.has(Reg::Relic, &s) {
                return vid_s(Reg::Relic, Some(&s));
            }
        }
    }
    0
}

struct OptCtx<'a, 'r> {
    d: &'a Decision,
    run: &'a Run<'r>,
    copies: BTreeMap<String, i64>,
    route: BTreeMap<i64, [f64; 8]>,
    fm: &'a Value,
}

/// `_option`: the token of option `i` (its class's representative).
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn option(buf: &mut Buf, cx: &OptCtx<'_, '_>, i: usize, a: &Value, kind: u8) {
    let run = cx.run;
    let og = |k: &str| run.og(k);
    let name = kind_name(kind);
    let flags = TF_OPTION | TF_REP;
    let card_opt = |buf: &mut Buf, cid: &Value, up: bool, ench: Option<&Value>| -> usize {
        let t = buf.new_tok(const { schema::sec("OPT_CARD") }, flags);
        card_cats(buf, t, cid, up, ench);
        buf.f(t, const { sc("ENCH_AMT") }, ench_amount(ench) / 5.0);
        let copies = cx.copies.get(&py_str(cid)).copied().unwrap_or(0);
        buf.f(t, const { xf("K_DECK_COPIES") }, copies as f64 / 5.0);
        t
    };
    let deck_opt = |buf: &mut Buf, deck_i: Option<&Value>| -> usize {
        let di = deck_i
            .and_then(py_int)
            .and_then(|x| usize::try_from(x).ok());
        let ent = di.and_then(|x| run.deck.get(x));
        let e = at(og("deck_enchantments"), deck_i);
        match ent {
            Some((cid, up)) => card_opt(buf, &Value::String(cid.clone()), *up, e),
            None => card_opt(buf, &Value::Null, false, e),
        }
    };
    let pair = |ent: Option<&Value>| -> (Value, bool) {
        match ent {
            Some(Value::Array(x)) => (
                x.first().cloned().unwrap_or(Value::Null),
                x.get(1).is_some_and(truthy),
            ),
            Some(v) => (v.clone(), false),
            None => (Value::Null, false),
        }
    };
    let idx = get(a, "idx");
    let t = match name {
        "PICK_CARD_REWARD" => {
            let cid = at(og("card_reward_option_ids"), idx)
                .cloned()
                .unwrap_or(Value::Null);
            let up = at(og("card_reward_option_upgraded"), idx).is_some_and(truthy);
            let e = at(og("card_reward_option_enchantments"), idx);
            card_opt(buf, &cid, up, e)
        }
        "PICK_CARD_BUNDLE" => {
            let pack = at(og("card_reward_bundles"), idx)
                .and_then(Value::as_array)
                .map_or(&[][..], Vec::as_slice);
            let first = pack.first().cloned().unwrap_or(Value::Null);
            let t = card_opt(buf, &first, false, None);
            buf.f(t, const { sc("COUNT") }, pack.len() as f64 / 5.0);
            t
        }
        "SMITH_CARD" => {
            let (cid, up) = pair(at(og("smith_options"), idx));
            card_opt(buf, &cid, up, at(og("smith_option_enchantments"), idx))
        }
        "REMOVE_DECK_CARD" => {
            let (cid, up) = pair(at(og("card_removal_options"), idx));
            card_opt(
                buf,
                &cid,
                up,
                at(og("card_removal_option_enchantments"), idx),
            )
        }
        "GRANT_DECK_CARD" => {
            let (cid, up) = pair(at(og("card_grant_options"), idx));
            card_opt(buf, &cid, up, at(og("card_grant_option_enchantments"), idx))
        }
        "UPGRADE_DECK_CARD" | "TRANSFORM_DECK_CARD" | "ENCHANT_DECK_CARD" => {
            let key = match name {
                "UPGRADE_DECK_CARD" => "upgrade_select_deck_indices",
                "TRANSFORM_DECK_CARD" => "transform_select_deck_indices",
                _ => "enchant_select_deck_indices",
            };
            let di = at(og(key), idx).cloned();
            deck_opt(buf, di.as_ref())
        }
        "SHOP_REMOVE_CARD" => {
            let t = deck_opt(buf, get(a, "deck_idx"));
            let cost = og("shop").and_then(|s| get(s, "removal_cost"));
            buf.f(t, const { xf("O_PRICE") }, ff(cost) / 300.0);
            t
        }
        "SHOP_BUY_CARD" | "SHOP_BUY_RELIC" | "SHOP_BUY_POTION" => {
            let shelf = match name {
                "SHOP_BUY_CARD" => "cards",
                "SHOP_BUY_RELIC" => "relics",
                _ => "potions",
            };
            let want = idx.and_then(py_int);
            let items = og("shop").map_or(&[][..], |s| list_or_empty(s, shelf));
            let empty = Value::Object(serde_json::Map::new());
            let e = items
                .iter()
                .rev()
                .find(|x| get(x, "idx").and_then(py_int) == want && want.is_some())
                .unwrap_or(&empty);
            let t = if name == "SHOP_BUY_CARD" {
                let cid = get(e, "id").cloned().unwrap_or(Value::Null);
                card_opt(
                    buf,
                    &cid,
                    get(e, "upgraded").is_some_and(truthy),
                    get(e, "enchantment"),
                )
            } else {
                let (sec, reg) = if name == "SHOP_BUY_RELIC" {
                    ("OPT_RELIC", Reg::Relic)
                } else {
                    ("OPT_POTION", Reg::Potion)
                };
                let t = buf.new_tok(schema::sec(sec), flags);
                buf.c(t, const { xc("X_ID_MAIN") }, vid(reg, get(e, "id")));
                t
            };
            buf.f(t, const { xf("O_PRICE") }, ff(get(e, "price")) / 300.0);
            t
        }
        "PICK_RELIC_REWARD" | "PICK_BOSS_RELIC" => {
            let lst = og(if name == "PICK_RELIC_REWARD" {
                "relic_reward_ids"
            } else {
                "boss_relic_options"
            });
            let t = buf.new_tok(const { schema::sec("OPT_RELIC") }, flags);
            let zero = Value::from(0);
            let ii = get(a, "idx").unwrap_or(&zero);
            buf.c(
                t,
                const { xc("X_ID_MAIN") },
                vid(Reg::Relic, at(lst, Some(ii))),
            );
            t
        }
        "POTION_SWAP_DISCARD" => {
            let t = buf.new_tok(const { schema::sec("OPT_POTION") }, flags);
            let p = get(a, "discard_slot")
                .and_then(py_int)
                .and_then(|s| usize::try_from(s).ok())
                .and_then(|s| run.potions.get(s));
            buf.c(
                t,
                const { xc("X_ID_MAIN") },
                vid_s(Reg::Potion, p.map(String::as_str)),
            );
            t
        }
        // The "ooc-potion" fill event (SCHEMA.md section 14): the belt's potion.
        "USE_POTION_OOC" | "DISCARD_POTION" => {
            let t = buf.new_tok(const { schema::sec("RES_OPT_POTION_USE") }, flags);
            let p = get(a, "potion_slot")
                .and_then(py_int)
                .and_then(|s| usize::try_from(s).ok())
                .and_then(|s| run.potions.get(s));
            buf.c(
                t,
                const { xc("X_ID_MAIN") },
                vid_s(Reg::Potion, p.map(String::as_str)),
            );
            t
        }
        // The "#1069" fill event (SCHEMA.md section 17): the reward the option
        // takes or leaves, as the reward button shows it.
        _ if kind != ak::PROCEED_REWARDS
            && crate::contracts::REWARD_SCREEN_KINDS.contains(&kind) =>
        {
            let t = buf.new_tok(const { schema::sec("RES_OPT_REWARD") }, flags);
            let reward = get(a, "reward").and_then(Value::as_str);
            let reg = match reward {
                Some("potion") => Some(Reg::Potion),
                Some("relic") => Some(Reg::Relic),
                Some("special_card") => Some(Reg::Card),
                _ => None,
            };
            if let Some(reg) = reg {
                let id = get(a, "id").map(py_str);
                buf.c(t, const { xc("X_ID_MAIN") }, vid_s(reg, id.as_deref()));
            }
            if reward == Some("gold") {
                buf.f(t, const { xf("O_PRICE") }, ff(get(a, "amount")) / 300.0);
            }
            t
        }
        "MOVE" => {
            let t = buf.new_tok(const { schema::sec("OPT_MOVE") }, flags);
            let col = get(a, "col").and_then(py_int).unwrap_or(0);
            let mn = map_nodes(cx.fm);
            let cr = cur_row(cx.fm);
            let typ = mn
                .nodes
                .get(&(col, cr + 1))
                .map_or_else(|| "None".to_owned(), |n| node_type(n));
            buf.c(t, const { xc("X_ROOM") }, room_of_node(&typ));
            if let Some(st) = cx.route.get(&col) {
                for (k, c) in [
                    "M_ELITE_MIN",
                    "M_ELITE_MAX",
                    "M_REST_MIN",
                    "M_REST_MAX",
                    "M_SHOP_MAX",
                    "M_UNKNOWN_MAX",
                    "M_FIGHTS_TO_REST",
                ]
                .iter()
                .enumerate()
                {
                    buf.f(t, xf(c), st[k] / 5.0);
                }
                buf.f(t, const { xf("M_ROWS_LEFT") }, st[7] / 17.0);
            }
            buf.c(t, const { xc("X_KIND") }, i16::from(kind));
            buf.c(t, const { xc("X_POS") }, pos(col));
            return;
        }
        "EVENT_CHOICE" => {
            let infos_v;
            let infos = if let Some(v) = og("event_options").filter(|v| !v.is_null()) {
                v
            } else {
                infos_v = emit_rm::event_option_infos(run.rm);
                &infos_v
            };
            let empty = Value::Object(serde_json::Map::new());
            let opt = at(Some(infos), idx).filter(|o| truthy(o)).unwrap_or(&empty);
            let t = buf.new_tok(const { schema::sec("OPT_EVENT") }, flags);
            let ev = event_name(cx.d, run);
            buf.c(
                t,
                const { xc("X_ID_MAIN") },
                vid_s(Reg::Event, ev.as_deref()),
            );
            buf.c(t, const { xc("X_ID_MOD") }, neow_relic(opt));
            for (col, v) in event_delta_columns(opt) {
                buf.f(t, col, v);
            }
            t
        }
        "REST_OPTION" => {
            let t = buf.new_tok(const { schema::sec("OPT_REST") }, flags);
            let opts: Value = og("rest_site_options")
                .cloned()
                .unwrap_or_else(|| serde_json::json!(emit_rm::rest_site_options(run.rm)));
            let zero = Value::from(0);
            let ii = get(a, "idx").unwrap_or(&zero);
            let opt = at(Some(&opts), Some(ii));
            let rid = match opt {
                Some(Value::Array(x)) => x.first(),
                o => o,
            };
            let id = rid
                .filter(|r| truthy(r))
                .map_or(0, |r| vid(Reg::Rest, Some(r)));
            buf.c(t, const { xc("X_ID_MAIN") }, id);
            t
        }
        _ => buf.new_tok(const { schema::sec("OPT_FIXED") }, flags),
    };
    buf.c(t, const { xc("X_KIND") }, i16::from(kind));
    buf.c(
        t,
        const { xc("X_POS") },
        pos(i64::try_from(i).unwrap_or(62)),
    );
}

/// `_offer`: the potion a swap would add, the enchantment an enchant pick
/// stamps, the chest's relic.
fn offer(buf: &mut Buf, d: &Decision, run: &Run<'_>) {
    if d.dtype == dt::TREASURE_CHOICE {
        // The "#1069" fill event (SCHEMA.md section 17): the chest's relic.
        let relic = d
            .obs_actions
            .iter()
            .find(|a| get(a, "reward").and_then(Value::as_str) == Some("chest_relic"))
            .and_then(|a| get(a, "id"))
            .map(py_str)
            .filter(|r| !r.is_empty());
        if let Some(r) = relic {
            let t = buf.new_tok(const { schema::sec("OFFER") }, 0);
            buf.c(t, const { xc("X_KIND") }, i16::from(ak::COLLECT_TREASURE));
            buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Relic, Some(&r)));
        }
    } else if d.dtype == dt::POTION_SWAP {
        let pot = match run.og("pending_potion_swap").filter(|v| !v.is_null()) {
            Some(v) => Some(py_str(v)),
            None => run
                .rm
                .run_state
                .pending_potion_swaps
                .first()
                .map(|k| format!("{k:?}")),
        };
        if let Some(p) = pot.filter(|p| !p.is_empty()) {
            let t = buf.new_tok(const { schema::sec("OFFER") }, 0);
            buf.c(
                t,
                const { xc("X_KIND") },
                i16::from(ak::POTION_SWAP_DISCARD),
            );
            buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Potion, Some(&p)));
        }
    } else if d.dtype == dt::CARD_ENCHANT {
        let e: Option<Value> = match run.og("pending_enchantment").filter(|v| !v.is_null()) {
            Some(v) => Some(v.clone()),
            None => run
                .rm
                .run_state
                .pending_deck_enchants
                .first()
                .map(|p| Value::String(p.enchantment.python_name().to_owned())),
        };
        if let Some(e) = e.filter(truthy) {
            let t = buf.new_tok(const { schema::sec("OFFER") }, 0);
            buf.c(t, const { xc("X_KIND") }, i16::from(ak::ENCHANT_DECK_CARD));
            let en = ench_name(Some(&e));
            buf.c(
                t,
                const { xc("X_ID_MAIN") },
                vid_s(Reg::Enchantment, en.as_deref()),
            );
        }
    }
}

fn encode_ooc(d: &Decision, rm: &RunManager, cache: &mut TokCache) -> Result<TokRow, String> {
    let ov = d
        .ooc
        .as_ref()
        .ok_or("ooc decision without a run observation")?;
    let run = Run::new(rm, Some(&ov.run_obs));
    let (mut buf, fm) = head(d, &run, cache, None, None, None, None);
    deck_tokens(&mut buf, &run);
    for (j, r) in run.relics.iter().enumerate() {
        let t = buf.new_tok(const { schema::sec("RELIC") }, 0);
        buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Relic, Some(r)));
        if cache.route_relic {
            if let Some(&rid) = rm.run_state.relics.get(j) {
                let shown = sts2_core::relic_status::run_relic_display(&rm.run_state, rid);
                if let Some(ctr) = shown.counter {
                    buf.f(t, const { sc("R_CTR") }, f64::from(ctr) / 10.0);
                    buf.f(t, const { sc("R_HAS") }, 1.0);
                }
                if rm.run_state.wax_relics.contains(&rid) {
                    buf.f(t, const { sc("R_WAX") }, 1.0);
                }
                if rm.run_state.melted_relics.contains(&rid) {
                    buf.f(t, const { sc("R_MELT") }, 1.0);
                }
            }
        }
    }
    for (j, p) in run.potions.iter().enumerate() {
        if !p.is_empty() {
            let t = buf.new_tok(const { schema::sec("POTION") }, 0);
            buf.c(t, const { xc("X_ID_MAIN") }, vid_s(Reg::Potion, Some(p)));
            buf.c(
                t,
                const { xc("X_POS") },
                pos(i64::try_from(j).unwrap_or(62)),
            );
        }
    }
    offer(&mut buf, d, &run);
    let route = if d.dtype == dt::MAP {
        map_body(&mut buf, &fm.fm, &d.obs_actions)
    } else {
        BTreeMap::new()
    };
    let mut copies: BTreeMap<String, i64> = BTreeMap::new();
    for (c, _) in &run.deck {
        *copies.entry(c.clone()).or_insert(0) += 1;
    }
    let cx = OptCtx {
        d,
        run: &run,
        copies,
        route,
        fm: &fm.fm,
    };
    let reps: Vec<usize> = d.members.iter().map(|m| m[0]).collect();
    let mut cls_tok = Vec::with_capacity(reps.len());
    for (c, &r) in reps.iter().enumerate() {
        cls_tok.push(u16::try_from(buf.len()).unwrap_or(u16::MAX));
        option(&mut buf, &cx, c, &d.obs_actions[r], d.kinds[r]);
    }
    let u16_of = |x: usize| u16::try_from(x).unwrap_or(u16::MAX);
    Ok(TokRow {
        cont: buf.cont,
        cat: buf.cat,
        sec: buf.sec,
        tok_flags: buf.flags,
        mem_tok: d.classes.iter().map(|&c| cls_tok[c]).collect(),
        mem_class: d.classes.iter().map(|&c| u16_of(c)).collect(),
        cls_kind: reps.iter().map(|&r| d.kinds[r]).collect(),
        cls_tok,
        pool_tok: buf.pool_tok,
        pool_vid: buf.pool_vid,
        pool_w: buf.pool_w.iter().map(|&w| w_to_f16(w)).collect(),
        sctx_lo: 0,
        n_sctx: 0,
        dtype: d.dtype,
        is_combat: false,
        ..TokRow::default()
    })
}

/// Fill `cache` as [`encode`] would at `d` without building the row: a host
/// that replays a run without the net calls it at every decision so the
/// per-floor map read is the one the floor's first decision made.
pub fn prime(d: &Decision, rm: &RunManager, cache: &mut TokCache) {
    let obs = d.ooc.as_ref().map(|ov| &ov.run_obs);
    let run = Run::new(rm, obs);
    let _ = static_of(cache, &run);
}

/// `tokens.encode(d, rare=None, priv=False)`: decision `d`'s policy row.
/// `rm` is the live run (`E2eEnv::rm`) at `d`; `cache` is this run's
/// [`TokCache`].
///
/// # Errors
///
/// A decision without its view, an S_ctx block not aligned with the
/// members, or a telegraph the wire cannot emit.
pub fn encode(d: &Decision, rm: &RunManager, cache: &mut TokCache) -> Result<TokRow, String> {
    encode_with(d, rm, cache, None, false, false)
}

/// [`encode`] for `net`: the row `net` reads. Whether an Ironclad row
/// carries the "chars" fill event is a property of the net (its launch's
/// `filled`, GH #1197), so it is taken from `net` here on every call rather
/// than left to each host's cache; so is the build whose tables it reads
/// (its header's `game_version`, [`crate::net::E2eNet::build`]). Use this for
/// any row a net evaluates.
///
/// # Errors
///
/// As [`encode`].
pub fn encode_for(
    net: &crate::net::E2eNet,
    d: &Decision,
    rm: &RunManager,
    cache: &mut TokCache,
) -> Result<TokRow, String> {
    cache.set_chars(net.fills("chars"));
    cache.set_run_history(net.fills("run-history"));
    cache.set_route_relic(net.fills("route-relic"));
    let _tables = crate::build::Scope::enter(net.build()?);
    let row = encode(d, rm, cache)?;
    dump_row(d, &row);
    Ok(row)
}

thread_local! {
    static DUMP_MUTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` without dumping its rows (`STS2_E2E_ROW_DUMP`): for encodes of
/// positions no decision is taken at, such as the map screen's projected
/// route, which would otherwise interleave with the real rows.
pub fn without_row_dump<T>(f: impl FnOnce() -> T) -> T {
    let was = DUMP_MUTED.with(|m| m.replace(true));
    let out = f();
    DUMP_MUTED.with(|m| m.set(was));
    out
}

/// Debug: with `STS2_E2E_ROW_DUMP=<path>`, append every policy row the net
/// is fed as one JSON line (floor, decision type, the fight's turn and the
/// tokens), so a native run and a real-game run of the same seed can be
/// diffed input by input.
fn dump_row(d: &Decision, row: &TokRow) {
    use std::io::Write as _;
    if DUMP_MUTED.with(std::cell::Cell::get) {
        return;
    }
    let Some(path) = std::env::var_os("STS2_E2E_ROW_DUMP") else {
        return;
    };
    let n = row.n_tok();
    let w_cat = row.cat.len().checked_div(n).unwrap_or(0);
    let w_cont = row.cont.len().checked_div(n).unwrap_or(0);
    let toks: Vec<serde_json::Value> = (0..n)
        .map(|t| {
            let cont: Vec<f32> = row.cont[t * w_cont..(t + 1) * w_cont]
                .iter()
                .map(|b| half::f16::from_bits(*b).to_f32())
                .collect();
            serde_json::json!([
                row.sec[t],
                row.tok_flags[t],
                &row.cat[t * w_cat..(t + 1) * w_cat],
                cont
            ])
        })
        .collect();
    let pool_w: Vec<f32> = row
        .pool_w
        .iter()
        .map(|b| half::f16::from_bits(*b).to_f32())
        .collect();
    let line = serde_json::json!({
        "act": d.act,
        "floor": d.floor,
        "dtype": row.dtype,
        "turn": d.combat.as_ref().map(|c| c.turn),
        "fight": d.combat.as_ref().map(|c| c.fight),
        "toks": toks,
        "cls_tok": row.cls_tok,
        "cls_kind": row.cls_kind,
        "pool_tok": row.pool_tok,
        "pool_vid": row.pool_vid,
        "pool_w": pool_w,
    });
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        // One write per row: `Value`'s Display writes token by token, and
        // an unbuffered File turned that into ~22k syscalls a row.
        let _ = f.write_all(format!("{line}\n").as_bytes());
    }
}

/// Debug: with `STS2_E2E_ROW_DUMP=<path>`, append the net's greedy class for
/// the row just dumped (`{"pick": class, "n_cls": classes}`), so a diff of
/// two runs can tell a difference the net acted on from one it did not.
pub(crate) fn dump_pick(pick: usize, n_cls: usize) {
    use std::io::Write as _;
    if DUMP_MUTED.with(std::cell::Cell::get) {
        return;
    }
    let Some(path) = std::env::var_os("STS2_E2E_ROW_DUMP") else {
        return;
    };
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(
            format!("{}\n", serde_json::json!({"pick": pick, "n_cls": n_cls})).as_bytes(),
        );
    }
}

/// `tokens.encode(d, rare=rare, priv=priv_, check=check)`: the training
/// worker's row. `rare` maps the combat S_ctx content slots (and
/// PRIV_DRAW's); `priv_` adds the PRIV tokens (PRIV_DRAW, PRIV_ENEMY,
/// PRIV_RUN), read from `rm`; `check` runs `check_members_identical` on a
/// combat row.
///
/// # Errors
///
/// As [`encode`]; more than `MAX_PRIV` PRIV tokens; with `check`, members
/// of one class that tokenize differently.
pub fn encode_with(
    d: &Decision,
    rm: &RunManager,
    cache: &mut TokCache,
    rare: Option<&RareMap>,
    priv_: bool,
    check: bool,
) -> Result<TokRow, String> {
    let mut r = if d.is_combat() {
        let r = encode_combat(d, rm, cache, rare)?;
        if check {
            check_members_identical(&r, &d.members)?;
        }
        r
    } else {
        encode_ooc(d, rm, cache)?
    };
    if priv_ {
        privs(
            &mut r,
            d,
            rm,
            cache,
            if d.is_combat() { rare } else { None },
        )?;
    }
    Ok(r)
}

// ── PRIV (the value path's tokens) ───────────────────────────────────────

/// `contracts.MAX_PRIV`.
pub const MAX_PRIV: usize = 16;
/// `contracts.PRIV_DRAW_K`.
pub const PRIV_DRAW_K: usize = 10;
/// `contracts.PRIV_ENEMY_K`.
pub const PRIV_ENEMY_K: usize = 5;

/// The combat teacher's `RareMap` (`combat_ctx.data.RareMap`): per S_ctx
/// content slot, a universe row → mapped row table.
#[derive(Clone, Debug, Default)]
pub struct RareMap {
    maps: Vec<(usize, Vec<i64>)>,
}

impl RareMap {
    /// `RareMap.from_json(d)`: `{slot name: [row, ...]}`.
    ///
    /// # Errors
    ///
    /// Not an object of integer lists, or an unknown slot.
    pub fn from_value(v: &Value) -> Result<Self, String> {
        let o = v.as_object().ok_or("RareMap: not an object")?;
        let mut maps = Vec::with_capacity(o.len());
        for (k, m) in o {
            let s = schema::SCTX_SLOTS
                .iter()
                .position(|x| *x == k.as_str())
                .ok_or_else(|| format!("RareMap: unknown slot {k:?}"))?;
            let m = m
                .as_array()
                .ok_or("RareMap: a slot's map is not a list")?
                .iter()
                .map(|x| x.as_i64().ok_or("RareMap: a non-integer row"))
                .collect::<Result<Vec<i64>, _>>()?;
            maps.push((s, m));
        }
        Ok(Self { maps })
    }

    /// `RareMap.apply` on one S_ctx row (its first `SCTX_N_CAT` columns),
    /// cast to int16 as `astype(np.int16)` does.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn apply(&self, row: &mut [i16]) {
        for (s, m) in &self.maps {
            let v = i64::from(row[*s]);
            let n = m.len() as i64;
            let i = if v < 0 { v + n } else { v };
            row[*s] = m[i as usize] as i16;
        }
    }
}

/// PRIV_RUN of one `(act, floor)`: its row, its continuous row and its
/// encounter pool.
#[derive(Clone, Debug)]
struct PrivRun {
    cat: [i16; N_CAT],
    cont: Vec<u16>,
    vids: Vec<u16>,
    ws: Vec<u16>,
}

/// `_priv_arrays(d, rare)` into `r`'s PRIV fields.
fn privs(
    r: &mut TokRow,
    d: &Decision,
    rm: &RunManager,
    cache: &mut TokCache,
    rare: Option<&RareMap>,
) -> Result<(), String> {
    let mut n = 0usize;
    if d.is_combat() {
        if let Some(cs) = rm.combat.as_ref() {
            n += priv_draw(r, cs, rare)?;
            let snap = d.combat.as_ref().map(|c| &c.snap);
            n += priv_enemy(r, cs, snap)?;
        }
    }
    // PRIV_RUN: cached with the run-static reads of this (act, floor).
    let st = static_of_rm(cache, rm).clone();
    let pr = st
        .priv_run
        .get_or_init(|| priv_run_static(rm, rm.run_state.act_index, &st.fm));
    let pos = u16::try_from(n).unwrap_or(u16::MAX);
    r.pcat.extend_from_slice(&pr.cat);
    r.pcont.extend_from_slice(&pr.cont);
    r.psec.push(const { schema::sec("PRIV_RUN") });
    n += 1;
    for (&v, &w) in pr.vids.iter().zip(&pr.ws) {
        r.ppool_tok.push(pos);
        r.ppool_vid.push(v);
        r.ppool_w.push(w);
    }
    if n > MAX_PRIV {
        return Err(format!("SchemaError: {n} PRIV tokens > {MAX_PRIV}"));
    }
    Ok(())
}

/// `_priv_draw`: the true top-10 draw (`COUNT` = rank).
fn priv_draw(r: &mut TokRow, cs: &CombatState, rare: Option<&RareMap>) -> Result<usize, String> {
    let draw =
        sts2_wire::emit::combat::true_draw_top(cs, PRIV_DRAW_K).map_err(|e| e.to_string())?;
    let draw = draw.as_array().map_or(&[][..], Vec::as_slice);
    if draw.is_empty() {
        return Ok(0);
    }
    let cards: Vec<Value> = draw.iter().map(crate::snapshot::card).collect();
    let tk = sctx::draw_top_tokens(&cards);
    let luts = sctx::luts();
    const CARD: usize = const { slot("card") };
    const ENCH: usize = const { slot("enchantment") };
    for ti in 0..tk.len() {
        let raw = tk.cat_row(ti);
        let mut row = [0i16; N_CAT];
        row[..SCTX_N_CAT].copy_from_slice(raw);
        if let Some(rare) = rare {
            rare.apply(&mut row[..SCTX_N_CAT]);
        }
        let lut = |s: usize| {
            let i = usize::try_from(raw[s]).unwrap_or(0);
            i16_of(luts[s][i])
        };
        row[const { xc("X_ID_MAIN") }] = lut(CARD);
        row[const { xc("X_ID_MOD") }] = lut(ENCH);
        r.pcat.extend_from_slice(&row);
        let c = &tk.cont[ti * SCTX_N_CONT..(ti + 1) * SCTX_N_CONT];
        r.pcont.extend(c.iter().map(|&x| to_f16(x)));
        r.pcont
            .extend(std::iter::repeat_n(0u16, N_CONT - SCTX_N_CONT));
        r.psec.push(const { schema::sec("PRIV_DRAW") });
    }
    Ok(tk.len())
}

/// `_priv_enemy`: per live enemy, the true next three moves.
fn priv_enemy(r: &mut TokRow, cs: &CombatState, snap: Option<&Value>) -> Result<usize, String> {
    let fc = sts2_wire::emit::combat::enemy_intent_forecast(cs, 3).map_err(|e| e.to_string())?;
    let enemies = snap.map_or(&[][..], |s| list_or_empty(s, "enemies"));
    let fc = fc.as_array().map_or(&[][..], Vec::as_slice);
    let mut n = 0;
    for (j, steps) in fc.iter().take(PRIV_ENEMY_K).enumerate() {
        let steps = steps.as_array().map_or(&[][..], Vec::as_slice);
        let dead = enemies
            .get(j)
            .is_some_and(|e| get(e, "is_dead").is_some_and(truthy));
        if steps.is_empty() || dead {
            continue;
        }
        let mut row = absent_cat();
        const ES: usize = const { slot("enemy_slot") };
        row[ES] = sctx::vocab().tables[ES].index(&j.to_string());
        let kind = enemies
            .get(j)
            .and_then(|e| get(e, "kind"))
            .filter(|k| truthy(k))
            .map(py_str);
        for (col, st) in [
            const { xc("X_ID_MAIN") },
            const { xc("X_ID_MOD") },
            const { xc("X_ID_REL") },
        ]
        .into_iter()
        .zip(steps)
        {
            let mid = get(st, "move_id").filter(|m| truthy(m)).map(py_str);
            row[col] = match (&mid, &kind) {
                (Some(m), Some(k)) => vid_s(Reg::Move, Some(&format!("{k}.{m}"))),
                _ => 0,
            };
        }
        row[const { xc("X_ID_AUX") }] = kind.as_deref().map_or(0, |k| vid_s(Reg::Monster, Some(k)));
        r.pcat.extend_from_slice(&row);
        r.pcont.extend(std::iter::repeat_n(0u16, N_CONT));
        r.psec.push(const { schema::sec("PRIV_ENEMY") });
        n += 1;
    }
    Ok(n)
}

/// `_priv_run_static`: this act's room queues and the later acts' bosses.
#[allow(clippy::many_single_char_names)]
fn priv_run_static(rm: &RunManager, act: u8, fm: &Value) -> PrivRun {
    let rooms = emit_rm::generated_rooms(rm);
    let rooms = rooms.as_array().map_or(&[][..], Vec::as_slice);
    let a = usize::from(rm.run_state.act_index);
    let empty = Value::Object(serde_json::Map::new());
    let g = if a >= 1 && a - 1 < rooms.len() {
        &rooms[a - 1]
    } else {
        &empty
    };
    let later: &[Value] = rooms.get(a..).unwrap_or(&[]);
    let mut row = absent_cat();
    let mut f = vec![0f32; N_CONT];
    let len10 = |k: &str| {
        #[allow(clippy::cast_precision_loss)]
        let n = list_or_empty(g, k).len() as f64;
        (n / 10.0) as f32
    };
    f[const { xf("P_ROOMS_MONSTER") }] = len10("normal");
    f[const { xf("P_ROOMS_ELITE") }] = len10("elite");
    f[const { xf("P_ROOMS_EVENT") }] = len10("events_shuffled");
    let cur = cur_row(fm);
    let mut ahead: BTreeMap<String, i64> = BTreeMap::new();
    for rr in list_or_empty(fm, "rows") {
        for x in rr.as_array().map_or(&[][..], Vec::as_slice) {
            if get(x, "row").and_then(py_int).unwrap_or(0) > cur {
                let t = get(x, "type").map_or_else(|| "None".to_owned(), py_str);
                *ahead.entry(t).or_insert(0) += 1;
            }
        }
    }
    for (col, typ) in [
        (const { xf("P_ROOMS_SHOP") }, "Shop"),
        (const { xf("P_ROOMS_REST") }, "RestSite"),
        (const { xf("P_ROOMS_TREASURE") }, "Treasure"),
    ] {
        #[allow(clippy::cast_precision_loss)]
        let n = ahead.get(typ).copied().unwrap_or(0) as f64;
        f[col] = (n / 10.0) as f32;
    }
    let boss = |v: &Value, k: &str| vid(Reg::Encounter, get(v, k));
    if let Some(first) = later.first() {
        row[const { xc("X_ID_MAIN") }] = boss(first, "boss");
        if act < 3 && later.len() == usize::from(3 - act) {
            let last = later.last().expect("non-empty");
            row[const { xc("X_ID_REL") }] = boss(last, "boss");
            row[const { xc("X_ID_MOD") }] = boss(last, "second_boss");
        }
    }
    // Counter(vid of normal + elite), first-occurrence order, nonzero vids.
    let mut ent: Vec<(i16, u32)> = Vec::new();
    for e in list_or_empty(g, "normal")
        .iter()
        .chain(list_or_empty(g, "elite"))
    {
        let v = vid(Reg::Encounter, Some(e));
        match ent.iter_mut().find(|(x, _)| *x == v) {
            Some((_, c)) => *c += 1,
            None => ent.push((v, 1)),
        }
    }
    ent.retain(|(v, _)| *v != 0);
    #[allow(clippy::cast_sign_loss)]
    PrivRun {
        cat: row,
        cont: f.iter().map(|&x| to_f16(x)).collect(),
        vids: ent.iter().map(|(v, _)| *v as u16).collect(),
        ws: ent.iter().map(|(_, w)| w_to_f16(f64::from(*w))).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// In-range values cast exactly as a plain cast does (the lane's checkpoints and
    /// the parity fixtures don't move); past ±65504 they saturate instead of going
    /// infinite (an edited save's ~1e9 gold, allchar it 7806).
    #[test]
    fn f16_saturates_and_leaves_in_range_bits_alone() {
        let mut x = 1e-8_f32;
        while x < 65_520.0 {
            for v in [x, -x] {
                assert_eq!(to_f16(v), f16::from_f32(v).to_bits(), "{v}");
                assert_eq!(
                    w_to_f16(f64::from(v)),
                    f16::from_f64(f64::from(v)).to_bits()
                );
            }
            x *= 1.000_37;
        }
        let max = f16::from_f32(F16_MAX).to_bits();
        let min = f16::from_f32(-F16_MAX).to_bits();
        for v in [65_520.0, 3.3e6, 1e30, f32::INFINITY] {
            assert_eq!(to_f16(v), max, "{v}");
            assert_eq!(to_f16(-v), min, "{v}");
            assert_eq!(w_to_f16(f64::from(v)), max, "{v}");
        }
        assert!(f16::from_bits(to_f16(f32::NAN)).is_nan());
    }

    fn col(x: &[f32], t: usize, c: usize) -> f32 {
        x[t * (N_CONT - SCTX_N_CONT) + c - SCTX_N_CONT]
    }

    /// `chars_trailing` on a hand-built row: star cost (fixed, star-X, none,
    /// and the class representative's on ACT_PLAY), the STATE counters and
    /// Doom, armed relics.
    #[test]
    fn chars_trailing_columns() {
        // STATE, HAND x3, RELIC x2, ACT_PLAY x2.
        let sec: Vec<u8> = [
            "STATE", "HAND", "HAND", "HAND", "RELIC", "RELIC", "ACT_PLAY", "ACT_PLAY",
        ]
        .iter()
        .map(|s| schema::sec(s))
        .collect();
        let snap = json!({
            "player": {"hp": 10, "stars": 4},
            "powers": [{"name": "DOOM", "amount": 12}],
            "hand": [{"star_cost_live": 2}, {"star_cost_live": -1}, {}],
        });
        let acts = vec![
            json!({"action": "play", "card_index": 0}),
            json!({"action": "play", "card_index": 2}),
        ];
        let player = json!({
            "discards_this_turn": 3,
            "attacks_played_this_turn": 5,
            "relics": [{"id": "MINI_REGENT", "armed": true}, {"id": "ANCHOR"}],
        });
        let mut x = vec![0f32; sec.len() * (N_CONT - SCTX_N_CONT)];
        // One class: member 1 carries member 0's (the representative's) star cost.
        chars_trailing(
            &mut x,
            &sec,
            6,
            &snap,
            &acts,
            &player,
            &[0, 0],
            list_or_empty(&snap, "hand"),
        );
        let sc = const { xf("C_STAR_COST") };
        assert_eq!(
            [col(&x, 1, sc), col(&x, 2, sc), col(&x, 3, sc)],
            [0.4, 0.8, 0.0]
        );
        assert_eq!([col(&x, 6, sc), col(&x, 7, sc)], [0.4, 0.4]);
        assert!((col(&x, 0, const { xf("S_DISCARDS_TURN") }) - 0.3).abs() < 1e-6);
        assert!((col(&x, 0, const { xf("S_ATTACKS_TURN") }) - 0.5).abs() < 1e-6);
        assert_eq!(col(&x, 0, const { xf("S_PLAYER_DOOMED") }), 1.0);
        let ra = const { xf("R_ARMED") };
        assert_eq!([col(&x, 4, ra), col(&x, 5, ra)], [1.0, 0.0]);
    }

    /// The "fool" event's tokens from a hand-built `$.player` (the same board
    /// as `test_e2e_fool.py::test_the_fool_tokens_from_a_player_dict`): Osty and
    /// Wuppy, three arrow slots plus a pending one, the melody, capped counts.
    #[test]
    fn fool_tokens_from_a_player_dict() {
        let player = json!({
            "osty": {"alive": true, "hp": 7, "max_hp": 12, "block": 0},
            "wuppy": {"alive": true, "hp": 3, "max_hp": 6, "block": 0},
            "fool": {
                "arrows": [[1, 0], [2, 1], [3, 0]],
                "pending": true,
                "next": 0,
                "melody": [2, 0, 40, 3],
                "impaled": [[1, 1]],
            },
        });
        let mut buf = Buf::new(16);
        chars_tokens(&mut buf, &player);
        let secs: Vec<u8> = ["ALLY", "ALLY", "ARROW", "ARROW", "ARROW", "ARROW", "MELODY"]
            .iter()
            .map(|s| schema::sec(s))
            .collect();
        assert_eq!(buf.sec, secs);
        let c = |t: usize, name: &str| buf.cat[t * N_CAT + xc(name)];
        assert_eq!(c(0, "X_ID_MAIN"), vid_s(Reg::Monster, Some("Osty")));
        assert_eq!(c(1, "X_ID_MAIN"), vid_s(Reg::Monster, Some("Wuppy")));
        let hpf = f16::from_bits(buf.cont[N_CONT + schema::sc("E_HPF")]).to_f32();
        assert!((hpf - 0.5).abs() < 1e-6);
        let arrows: Vec<[i16; 3]> = (2..6)
            .map(|t| [c(t, "X_POS"), c(t, "X_FOOL1"), c(t, "X_FOOL2")])
            .collect();
        assert_eq!(arrows, [[1, 1, 3], [2, 2, 2], [3, 3, 1], [4, 1, 1]]);
        let m = [
            c(6, "X_FOOL1"),
            c(6, "X_FOOL2"),
            c(6, "X_FOOL3"),
            c(6, "X_POS"),
        ];
        assert_eq!(m, [2, 0, 15, 4]);
        assert_eq!(impaled(Some(&player)), [(1, 1)]);
        // A pending slot with no ready arrow is the next one.
        let mut lone = Buf::new(4);
        chars_tokens(
            &mut lone,
            &json!({"fool": {"arrows": [], "pending": true, "next": -1}}),
        );
        assert_eq!(lone.cat[xc("X_FOOL2")], 3);
        assert_eq!(lone.sec.len(), 2);
    }
}
