//! `PyO3` binding for [`sts2_core::run_manager::RunManager`].
//!
//! Bead `sts2-rs-8xlqe` (P9-PY). Exposes a thin Python surface so the
//! sister `../sts2-pycli` project can drive Rust-side full runs the same
//! way it drives combat via the existing `sts2_hint` adapter. Only
//! Ironclad is supported today — that's the only character with
//! wired-up `sts2_content::run_callbacks::ContentCallbacks` at this
//! pin. Adding Silent/Defect/Regent/Necrobinder is a follow-up once
//! their `*_content_callbacks()` constructors land.
//!
//! Action dict shape mirrors [`crate::action_to_pydict`]:
//! `{"action": "<name>", ...payload}`. Phase/result strings are
//! lowercase `snake_case`. See the integration test
//! `crates/sts2-cli/tests/full_run_act1to3_ironclad.rs` for the
//! canonical Rust-side driver this mirrors.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

use sts2_core::cards::CardId;
use sts2_core::map::MapPointType;
use sts2_core::run_manager::{ActionResult, RunAction, RunManager};
use sts2_wire::emit::names::{character_str, result_str};
use sts2_wire::emit::run_manager as emit_rm;

/// The `phase()` vocabulary, re-exported so the agent modules keep reading it
/// from here.
pub(crate) use sts2_wire::emit::names::phase_str;

/// A `sts2_wire::graft` rejection, raised as `ValueError`.
#[allow(clippy::needless_pass_by_value)] // the `map_err` shape
fn graft_err(e: String) -> PyErr {
    PyValueError::new_err(e)
}

fn card_id_from_str(s: &str) -> PyResult<CardId> {
    // Accept both `CARD.STRIKE` (sts2log / scraped `.run` shape) and
    // `STRIKE` (canonical python_name). `names::card_id_from_str`
    // additionally tolerates the `_CARD` suffix used by some sts2log
    // entries (bead `sts2-rs-u5zc`).
    let stripped = s.strip_prefix("CARD.").unwrap_or(s);
    sts2_content::names::card_id_from_str(stripped)
        .ok_or_else(|| PyValueError::new_err(format!("unknown card id {s:?}")))
}

/// Parse a `take_action` dict: the Python dict is read into a
/// `serde_json::Value` and handed to
/// [`sts2_wire::emit::run_action_from_value`], the ONE parser of this shape.
/// Faults raise `ValueError` with that parser's message.
fn action_from_pydict(d: &Bound<'_, PyDict>) -> PyResult<RunAction> {
    let value: serde_json::Value = pythonize::depythonize(d.as_any())?;
    sts2_wire::emit::run_action_from_value(&value).map_err(crate::emit_err)
}

/// The `{"action": "<name>", …}` dict for a [`RunAction`], built by
/// [`sts2_wire::emit::run_action_to_value`].
pub(crate) fn run_action_to_pydict<'py>(
    py: Python<'py>,
    a: &RunAction,
) -> PyResult<Bound<'py, PyDict>> {
    crate::value_to_pydict(py, &sts2_wire::emit::run_action_to_value(a))
}

/// JSON has no tuples. The wire emitters spell a `(col, row)` pair as a
/// two-element array; this restores the tuple the Python surface has always
/// presented (`act_map()[i]["children"]`, `current_room()["map_coord"]`).
/// A dialect concern — the numbers come from the emitter untouched.
fn pair_to_tuple<'py>(py: Python<'py>, v: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let pair: Vec<i32> = v.extract()?;
    PyTuple::new(py, pair)
}

/// [`pair_to_tuple`] over every `children` entry of an `act_map()` dump.
fn tuplize_act_map_children<'py>(py: Python<'py>, list: &Bound<'py, PyList>) -> PyResult<()> {
    for point in list.iter() {
        let point = point.downcast::<PyDict>()?;
        if let Some(children) = point.get_item("children")? {
            let children = children.downcast::<PyList>()?;
            let tuples = children
                .iter()
                .map(|c| pair_to_tuple(py, &c))
                .collect::<PyResult<Vec<_>>>()?;
            point.set_item("children", PyList::new(py, tuples)?)?;
        }
    }
    Ok(())
}

/// An `act_map()` / `act_map_for()` dump as Python: `None` for `Null`,
/// otherwise the point list with tuple children.
fn act_map_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    if value.is_null() {
        return Ok(py.None());
    }
    let list = crate::value_to_pylist(py, value)?;
    tuplize_act_map_children(py, &list)?;
    Ok(list.into_any().unbind())
}

/// Python wrapper around [`sts2_core::run_manager::RunManager`].
///
/// Bead `sts2-rs-8xlqe`. Only Ironclad is wired today — passing any
/// other character to the constructor raises `NotImplementedError`.
#[pyclass(name = "RunManager", module = "sts2_rs")]
#[derive(Clone, Debug)]
pub struct PyRunManager {
    pub(crate) inner: RunManager,
    seed: i32,
    /// When `true`, the live combat records its card play-log (workbench event
    /// log). Default false; only the workbench enables it. Propagated onto the
    /// live `CombatState` so it survives combat-start resets of `TurnEvents`.
    record_card_plays: bool,
    /// When `true`, the live combat records the FULL game-style event log
    /// (`sts2_core::event_log`) — every hit, block, power, draw, orb and
    /// potion, with the card or move that caused it. Same sticky-flag
    /// discipline as `record_card_plays`: `TurnEvents` resets at combat start,
    /// so the opt-in is re-asserted before every action.
    record_combat_log: bool,
}

impl PyRunManager {
    /// Wrap a run built in Rust (the e2e campaign run, `e2e::e2e_new_run`).
    pub(crate) fn from_inner(inner: RunManager) -> Self {
        let seed = inner.seed;
        Self {
            inner,
            seed,
            record_card_plays: false,
            record_combat_log: false,
        }
    }

    /// Re-assert the sticky play-log recording flag onto the live combat
    /// before stepping the engine. A freshly-started combat resets
    /// `TurnEvents` to its default (`record_card_play_log = false`), so the
    /// workbench's opt-in must be re-applied on every action. Display-only
    /// side channel — never affects `state_to_dict` / parity.
    pub(crate) fn ensure_play_log_flag(&mut self) {
        if self.record_card_plays {
            if let Some(c) = self.inner.combat.as_mut() {
                c.combat_log.record_card_play_log = true;
            }
        }
        if self.record_combat_log {
            if let Some(c) = self.inner.combat.as_mut() {
                c.combat_log.event_log.set_recording(true);
            }
        }
    }
}

#[pymethods]
impl PyRunManager {
    #[new]
    #[pyo3(signature = (seed = 0, character = "Ironclad", deck = None, max_hp = None, string_seed = None, ascension_level = 0, neow_start = false, interactive_card_removal = None, direct_event_relic_grant = None, interactive_card_upgrade = None, interactive_card_transform = None, interactive_potion_swap = false, act1 = "roll", game_version = None, mode = None, game_mode = None, ooc_potion_actions = false, deck_select_screens = false, reward_screen = false))]
    // A PyO3 constructor mirroring the optional-kwarg surface; the arg list
    // tracks the run's configurable knobs (seed forms, deck/hp overrides,
    // neow-start, C#-faithful UI toggles) rather than a bundled options struct.
    // The several `bool` UI toggles map 1:1 to Python kwargs — bundling them
    // into enums would break that surface, so the excessive-bools lint is
    // allowed here alongside too-many-arguments.
    #[allow(clippy::too_many_arguments, clippy::fn_params_excessive_bools)]
    fn new(
        seed: i32,
        character: &str,
        deck: Option<Vec<String>>,
        max_hp: Option<i32>,
        string_seed: Option<&str>,
        ascension_level: u8,
        neow_start: bool,
        interactive_card_removal: Option<bool>,
        direct_event_relic_grant: Option<bool>,
        interactive_card_upgrade: Option<bool>,
        interactive_card_transform: Option<bool>,
        interactive_potion_swap: bool,
        act1: &str,
        game_version: Option<&str>,
        mode: Option<&str>,
        game_mode: Option<&str>,
        ooc_potion_actions: bool,
        deck_select_screens: bool,
        reward_screen: bool,
    ) -> PyResult<Self> {
        // The one constructor, shared with the native advisor (GH #1426):
        // `sts2_wire::run_builder` carries the rationale for every knob.
        let (inner, effective_seed) =
            sts2_wire::run_builder::build_run(&sts2_wire::run_builder::RunOptions {
                seed,
                character,
                deck,
                max_hp,
                string_seed,
                ascension_level,
                neow_start,
                interactive_card_removal,
                direct_event_relic_grant,
                interactive_card_upgrade,
                interactive_card_transform,
                interactive_potion_swap,
                ooc_potion_actions,
                deck_select_screens,
                reward_screen,
                act1,
                game_version,
                mode,
                game_mode,
            })
            .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            seed: effective_seed,
            record_card_plays: false,
            record_combat_log: false,
        })
    }

    #[getter]
    fn seed(&self) -> i32 {
        self.seed
    }

    /// The agent-decision bundle this run was built with (GH #981; the four
    /// deck-decision flags plus the Crystal Sphere digger):
    /// `"agent"` (every flag `RunState::set_agent_decisions` sets is on),
    /// `"parity"` (all off — the headless C# runner's auto-resolution), or
    /// `"custom"` (a hand-picked mix of the individual flags).
    #[getter]
    fn mode(&self) -> &'static str {
        if self.inner.run_state.has_agent_decisions() {
            "agent"
        } else if self.inner.run_state.has_parity_decisions() {
            "parity"
        } else {
            "custom"
        }
    }

    /// The game build this run simulates, as `"v0.107.1"` / `"v0.111.0"`
    /// (GH #787).
    #[getter]
    fn game_version(&self) -> String {
        self.inner.game_version.to_string()
    }

    /// The run's game mode: `"standard"`, `"dread"` (GH #1346) or `"blitz"`
    /// (GH #1347).
    #[getter]
    fn game_mode(&self) -> &'static str {
        self.inner.run_state.game_mode.as_str()
    }

    /// The Dread dominion of the current act as its model entry
    /// (`"QUEEN_DOMINION"`), or `None` in a standard run (GH #1346). The
    /// act's boss fights drop it; see the combat state's `dominion`.
    #[getter]
    fn act_dominion(&self) -> Option<&'static str> {
        self.inner
            .run_state
            .act_dominion()
            .map(sts2_core::Dominion::entry)
    }

    /// The Dread dominion in force where the run stands (GH #1346), as its
    /// model entry, or `None`: the act's, except in a boss room (the game
    /// removes it on entering one), and the next act's on that act's
    /// Ancient screen. `emit::run_manager::current_dominion`.
    #[getter]
    fn current_dominion(&self) -> Option<&'static str> {
        emit_rm::current_dominion(&self.inner)
    }

    /// The run's own hashed master seed, as `u32` — the value every RNG
    /// stream salts from, and the one the wire spells `$.rng.run_seed`
    /// (C# `RunRngSet.Seed` is a uint).
    ///
    /// Distinct from [`Self::seed`], which is the pre-hash i32 this binding
    /// was constructed with; for a `string_seed` run the two differ and only
    /// this one lines up with a producer's `run_seed`. Read it from the run
    /// rather than re-deriving it from the text seed — canonicalisation alone
    /// is enough to make a second derivation disagree.
    #[getter]
    fn run_seed(&self) -> u64 {
        emit_rm::run_seed(&self.inner)
    }

    /// Which Act-1 model this run ACTUALLY walks (GH #544): `"overgrowth"` or
    /// `"underdocks"`.
    ///
    /// The RESOLVED act, not the `act1=` argument — construct with
    /// `act1="roll"` and this reports which of the two the seed landed on.
    /// Read it from here rather than re-deriving it from the seed: the run is
    /// the authority, and a second derivation is a second thing that can be
    /// wrong (`canonicalize_seed` alone is enough to make them disagree).
    ///
    /// The workbench surfaces this so a bug report against "act 1" says WHICH
    /// act 1; STS2 ships two of them.
    #[getter]
    fn act1(&self) -> &'static str {
        emit_rm::act1(&self.inner)
    }

    /// Number of master-deck cards the player still owes an interactive
    /// removal pick for (non-zero only when the run was constructed with
    /// `interactive_card_removal=True`). While `> 0` the legal action set
    /// is `remove_deck_card` picks regardless of `phase()`, so a UI host
    /// should render a deck card-select.
    #[getter]
    fn pending_deck_removals(&self) -> u32 {
        self.inner.run_state.pending_deck_removals
    }

    /// Number of non-upgraded master-deck cards the player still owes an
    /// interactive upgrade pick for (non-zero only when the run was
    /// constructed with `interactive_card_upgrade=True`). While `> 0` the
    /// legal action set is `upgrade_deck_card` picks (non-upgraded deck
    /// indices) regardless of `phase()`, so a UI host should render a deck
    /// card-select. Bead `sts2-rs-1hiht`.
    #[getter]
    fn pending_deck_upgrades(&self) -> u32 {
        self.inner.run_state.pending_deck_upgrades
    }

    /// Potion kind (debug name, e.g. `"EnergyPotion"`) awaiting a
    /// full-belt swap decision, or `None` when no swap is pending
    /// (non-`None` only when the run was constructed with
    /// `interactive_potion_swap=True`). While pending, the legal action
    /// set is `potion_swap` picks (`discard_slot=None` declines) regardless
    /// of `phase()`. GH #252.
    /// Whether full-belt potion rewards surface interactive `potion_swap`
    /// decisions on this run (construction flag readback — the training
    /// env's flag-parity test pins it against `resolve_potion_swap_flag`).
    #[getter]
    fn interactive_potion_swap(&self) -> bool {
        self.inner.run_state.interactive_potion_swap
    }

    /// Whether the run offers the potion popup (GH #1606): `use_potion_ooc`
    /// on the potions the game lets you drink out of combat (Foul Potion
    /// only in a shop, for +100 gold) and `discard_potion` on every potion,
    /// in and out of combat. Off by default (the parity mode); a host turns
    /// it on only when its policy scores these actions.
    #[getter]
    fn ooc_potion_actions(&self) -> bool {
        self.inner.run_state.ooc_potion_actions
    }

    #[setter]
    fn set_ooc_potion_actions(&mut self, on: bool) {
        self.inner.run_state.ooc_potion_actions = on;
    }

    /// Whether a card reward offers Driftwood's REROLL button (GH #1608):
    /// `reroll_card_reward`, once per reward, while the player owns
    /// Driftwood. Off by default (the parity mode); a host turns it on only
    /// when its policy scores the action (no trained net does).
    #[getter]
    fn card_reward_reroll(&self) -> bool {
        self.inner.run_state.card_reward_reroll
    }

    #[setter]
    fn set_card_reward_reroll(&mut self, on: bool) {
        self.inner.run_state.card_reward_reroll = on;
    }

    /// Whether an agent-mode run still offers the event options that would
    /// kill the player, as the game shows them to a human
    /// (`RunState::offer_lethal_event_options`; Trial's Double Down stays
    /// withheld). Off by default; the workbench's human play turns it on.
    #[getter]
    fn offer_lethal_event_options(&self) -> bool {
        self.inner.run_state.offer_lethal_event_options
    }

    #[setter]
    fn set_offer_lethal_event_options(&mut self, on: bool) {
        self.inner.run_state.offer_lethal_event_options = on;
    }

    /// The `event_choice` indices agent mode would withhold on a run that
    /// offers them anyway (`offer_lethal_event_options`): a policy acting on
    /// such a run drops these. Empty on every other run.
    fn agent_withheld_event_options(&self) -> Vec<usize> {
        sts2_content::events::dispatch::agent_withheld_event_options(&self.inner.run_state)
    }

    /// Whether the deck selects behave as the game's select screens (GH
    /// #1619, #1621): Smith's and Cook's selects can be cancelled
    /// (`confirm_deck_selection` with nothing picked), and a pick-N deck select
    /// is one select over the deck as it was when it opened, applied on its
    /// last pick. Off by default (the parity mode).
    #[getter]
    fn deck_select_screens(&self) -> bool {
        self.inner.run_state.deck_select_screens
    }

    #[setter]
    fn set_deck_select_screens(&mut self, on: bool) {
        self.inner.run_state.deck_select_screens = on;
    }

    /// Whether a won combat room's rewards and the treasure chest's relic are
    /// offered on the game's reward screen (GH #1620): phase `"rewards"`,
    /// `take_reward {idx}` / `skip_reward {idx}` per reward, then
    /// `proceed_rewards`. Off by default (the parity mode: auto-collect).
    #[getter]
    fn reward_screen(&self) -> bool {
        self.inner.run_state.reward_screen
    }

    #[setter]
    fn set_reward_screen(&mut self, on: bool) {
        self.inner.run_state.reward_screen = on;
    }

    /// The open reward screen (GH #1620), or `None`: one dict per reward still
    /// on it, in screen order, as `{"index", "type", ...}` with `type` one of
    /// `gold` (`amount`), `potion` (`id`), `relic` (`id`, `wax`),
    /// `special_card` (`id`, `upgraded`), `card` (`options`, `upgraded`),
    /// `card_removal` (`count`), `chest_relic` (`id`). `index` is what
    /// `take_reward` / `skip_reward` name. It stays set while a taken card
    /// reward's pick is open.
    fn reward_screen_entries(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::reward_screen(&self.inner)).map(Bound::unbind)
    }

    /// Whether `confirm_deck_selection` now cancels the open Smith or Cook
    /// select, back to the campfire (GH #1619; only on a
    /// `deck_select_screens` run), or a card removal taken off the reward
    /// screen, back to the screen with the reward still listed (GH #2087; on
    /// a `reward_screen` run).
    #[getter]
    fn deck_select_cancelable(&self) -> bool {
        self.inner.deck_select_cancelable()
    }

    /// Picks made so far in the open pick-N deck select (GH #1621), as
    /// positions in its offer when it opened; empty when none is open.
    #[getter]
    fn deck_select_picked(&self) -> Vec<usize> {
        self.inner.deck_select_picked().to_vec()
    }

    /// The open pick-N deck select's kind once a pick is made (`"removal"`,
    /// `"upgrade"`, `"transform"`, `"enchant"`), else `None` (GH #1790).
    #[getter]
    fn deck_select_picked_kind(&self) -> Option<&'static str> {
        self.inner.deck_select_picked_kind()
    }

    /// Master-deck positions of the open pick-N select's picks (GH #1790).
    #[getter]
    fn deck_select_picked_deck_indices(&self) -> Vec<usize> {
        self.inner.deck_select_picked_deck_indices()
    }

    /// Debug/test helper (plan 2026-08-20-ppo-potion-bootstrap P2),
    /// `set_player`-style: replace the run belt with `potions` and enqueue
    /// `pending` as full-belt swap offers, both as UPPER_SNAKE python
    /// names (e.g. `"FIRE_POTION"`). Never call on a recorded or
    /// parity-pinned run — it perturbs run state out-of-band.
    #[pyo3(signature = (potions, pending = Vec::new()))]
    fn debug_set_potion_state(
        &mut self,
        potions: Vec<String>,
        pending: Vec<String>,
    ) -> PyResult<()> {
        sts2_wire::graft::set_potion_state(&mut self.inner, &potions, &pending).map_err(graft_err)
    }

    #[getter]
    fn pending_potion_swap(&self) -> Option<String> {
        self.inner
            .run_state
            .pending_potion_swaps
            .first()
            .map(|k| format!("{k:?}"))
    }

    /// Potions irrecoverably lost to a full belt this run — silent drops
    /// plus declined `potion_swap` decisions (GH #252).
    #[getter]
    fn potions_overflow_dropped(&self) -> u32 {
        self.inner.run_state.potions_overflow_dropped
    }

    /// Number of master-deck cards the player still owes an interactive
    /// transform pick for (non-zero only when the run was constructed with
    /// `interactive_card_transform=True`). While `> 0` the legal action set
    /// is `transform_deck_card` picks (raw master-deck indices) regardless
    /// of `phase()`, so a UI host should render a deck card-select. Bead
    /// 6ynt.4.deck-add / GH #34.
    #[getter]
    fn pending_deck_transforms(&self) -> u32 {
        u32::try_from(self.inner.run_state.pending_deck_transforms.len()).unwrap_or(u32::MAX)
    }

    /// `True` while Claws' optional "up to `claws_select_max` cards into
    /// Maul" select is open (GH #1353). The legal actions are then one
    /// `transform_deck_card` per card still offered (indexing
    /// `transform_select_deck_indices()`) plus `confirm_deck_selection`, which
    /// transforms every pick at once; the deck changes only on the confirm.
    #[getter]
    fn pending_claws_select(&self) -> bool {
        self.inner.run_state.pending_claws_selection.is_some()
    }

    /// Most cards the open Claws select takes (C# `MaxSelect`), 0 when none
    /// is open.
    #[getter]
    fn claws_select_max(&self) -> usize {
        self.inner
            .run_state
            .pending_claws_selection
            .as_ref()
            .map_or(0, |s| s.max_count)
    }

    /// Cards already picked in the open Claws select, 0 when none is open.
    #[getter]
    fn claws_select_picked(&self) -> usize {
        self.inner
            .run_state
            .pending_claws_selection
            .as_ref()
            .map_or(0, |s| s.selected.len())
    }

    /// Number of master-deck cards the player still owes an interactive
    /// ENCHANT pick for (Wood Carvings' Snake → Slither). While `> 0` the
    /// legal action set is `enchant_deck_card` picks indexed into
    /// `enchant_select_deck_indices()`.
    #[getter]
    fn pending_deck_enchants(&self) -> u32 {
        u32::try_from(self.inner.run_state.pending_deck_enchants.len()).unwrap_or(u32::MAX)
    }

    /// WHICH enchantment the front queued deck-enchant pick will stamp
    /// (`"GOOPY"`, `"PERFECT_FIT"`, …), or `None` when nothing is queued.
    ///
    /// GH #545: `pending_deck_enchants` is a bare COUNT, so every enchant
    /// option featurized identically to a removal option — and the
    /// enchantments are not interchangeable (Goopy adds Exhaust; Perfect Fit
    /// is a shuffle hint). The FRONT entry is the one being decided:
    /// `do_enchant_deck_card_at` pops index 0 (`run_manager.rs:3374`).
    #[getter]
    fn pending_enchantment(&self) -> Option<&'static str> {
        self.inner
            .run_state
            .pending_deck_enchants
            .first()
            .map(|p| p.enchantment.python_name())
    }

    /// `True` when the front queued deck-enchant pick belongs to an "up to
    /// N" screen (Kifuda / Gnarled Hammer): the select may be confirmed with
    /// fewer cards, then `decline_optional_deck_enchants` drops the rest.
    #[getter]
    fn pending_enchant_optional(&self) -> bool {
        self.inner
            .run_state
            .pending_deck_enchants
            .first()
            .is_some_and(|p| p.optional)
    }

    /// Drop the rest of the front optional deck-enchant batch (confirming an
    /// "up to N" screen early). Returns how many queued picks were dropped.
    fn decline_optional_deck_enchants(&mut self) -> usize {
        self.inner.decline_optional_deck_enchants()
    }

    /// Master-deck positions eligible for the front pending interactive
    /// transform — the option pool a UI host must render, in order; the
    /// `transform_deck_card` action's `idx` is the position in THIS list
    /// (matching the C# headless card_select index space).
    fn transform_select_deck_indices(&self) -> Vec<usize> {
        self.inner.transform_eligible_deck_indices()
    }

    /// Master-deck positions eligible for the front pending interactive
    /// enchant (`enchant_deck_card`'s `idx` indexes this list).
    fn enchant_select_deck_indices(&self) -> Vec<usize> {
        self.inner.enchant_eligible_deck_indices()
    }

    /// Master-deck positions eligible for a pending interactive upgrade —
    /// C# `FromDeckForUpgrade`'s `Where(IsUpgradable)` subset (curses /
    /// statuses / quest cards excluded, NOT merely non-upgraded). The
    /// `upgrade_deck_card` action's `idx` is the position in THIS list;
    /// a picker that offers merely non-upgraded cards over-offers (e.g.
    /// GUILTY in AromaOfChaos' upgrade select, census seed 1010) and
    /// desyncs the pick index space vs the engine + the DLL.
    fn upgrade_select_deck_indices(&self) -> Vec<usize> {
        self.inner
            .run_state
            .master_deck
            .iter()
            .enumerate()
            .filter(|(_, c)| c.is_upgradable())
            .map(|(i, _)| i)
            .collect()
    }

    /// Number of picks the FRONT pending multi-pick card grant still requires
    /// (RoomFullOfCheese Gorge → 2). `0` when no grant is open. While `> 0` the
    /// legal action set is `grant_deck_card` picks indexed into
    /// `card_grant_options()`, and a UI host should render a mandatory pick-N
    /// `card_select` (`min == max ==` this value). Bead `sts2-rs-gorge-select`.
    #[getter]
    fn pending_card_grants(&self) -> u32 {
        self.inner
            .run_state
            .pending_card_grants
            .first()
            .map_or(0, |g| u32::try_from(g.pick).unwrap_or(u32::MAX))
    }

    /// Picks the FRONT pending card grant still REQUIRES before it may be
    /// confirmed (C# `prefs.MinSelect`): equal to `pending_card_grants` for a
    /// mandatory pick-N (Gorge), `0` for an optional 0..=N grid (SeaGlass),
    /// where `grant_deck_card` at `idx == len(card_grant_options())` confirms.
    /// `0` when no grant is open.
    #[getter]
    fn pending_card_grant_min(&self) -> u32 {
        self.inner
            .run_state
            .pending_card_grants
            .first()
            .map_or(0, |g| u32::try_from(g.min_pick).unwrap_or(u32::MAX))
    }

    /// `(PascalCase id, upgraded)` of the FRONT pending card grant's generated
    /// options, in C# generation order — the option pool a UI host renders and
    /// the index space `grant_deck_card`'s `idx` selects. Empty when no grant
    /// is open. Bead `sts2-rs-gorge-select`.
    fn card_grant_options(&self) -> Vec<(String, bool)> {
        emit_rm::card_grant_options(&self.inner)
    }

    /// Enchantment per grant option, index-aligned with
    /// [`Self::card_grant_options`]. GH #947.
    fn card_grant_option_enchantments(&self) -> Vec<Option<(String, i64)>> {
        emit_rm::card_grant_option_enchantments(&self.inner)
    }

    /// `true` while the current card offering is a *choose screen* (C#
    /// `FromChooseACardScreen` — HeftyTablet's 3 Rares, LeadPaperweight's
    /// 2 Colorless): a UI host should render a skippable 1-of-N
    /// `card_select` (min 0 / max 1) instead of a `card_reward`, while
    /// still resolving picks through `pick_card_reward`. Bead
    /// 6ynt.4.deck-add / GH #34.
    #[getter]
    fn card_offer_choose_screen(&self) -> bool {
        self.inner.card_offer_choose_screen()
    }

    /// Whether the open choose screen may be skipped:
    /// `False` for a pick the game forces, Brain Leech's Share Knowledge grid
    /// (C# `FromSimpleGridForRewards`, `Cancelable = false`), whose actions
    /// then hold no `pick_card_reward` skip and no sacrifice.
    fn card_offer_can_skip(&self) -> bool {
        self.inner.card_offer_can_skip()
    }

    /// Card ids (PascalCase `Debug` form, e.g. `"Anger"`) of the
    /// upgradeable cards offered by an open Smith rest-site choice, in the
    /// order a `SmithCard{idx}` action indexes them. Empty when no
    /// `CardSelect` pending choice is open (the candidates are the deck's
    /// not-yet-upgraded cards). Lets a UI host render the Smith pick as a
    /// proper card list (names / art / text) instead of bare buttons.
    /// Relic ids (PascalCase `Debug` form, e.g. `"LostWisp"`) currently
    /// offered as relic rewards (head of the `relic_rewards` queue first), so a
    /// UI host can name the relic on the reward screen instead of a bare "Take
    /// relic". Empty when no relic reward is pending.
    fn relic_reward_ids(&self) -> Vec<String> {
        emit_rm::relic_reward_ids(&self.inner)
    }

    /// Relic ids (PascalCase `Debug` form, e.g. `"SneckoEye"`) offered
    /// on the post-boss boss-relic-choice screen, in the order a
    /// `PickBossRelic{idx}` action indexes them. Empty when no
    /// `BossRelic` phase is active. Lets a UI host render the offers as
    /// proper relic cards (art + name + description) instead of bare
    /// "Relic 0 / Relic 1 / Relic 2" buttons.
    fn boss_relic_options(&self) -> Vec<String> {
        emit_rm::boss_relic_options(&self.inner)
    }

    /// Stamp the live fight won at the player's current HP and run its real
    /// reward bridge (`RunManager::resolve_combat_fast(0.0, true)`), for
    /// tests that are about the rooms rather than the fights. Returns the
    /// action result (`"advanced"`), or `"invalid_for_phase"` outside combat.
    fn debug_win_combat(&mut self) -> &'static str {
        sts2_wire::emit::names::result_str(&self.inner.resolve_combat_fast(0.0, true))
    }

    /// The Blitz merchant while its room is open (GH #1347), else `None`:
    /// `{"choices_remaining": n, "entries": [{"kind", "status", "cursed",
    /// "rare", "title", "description", "enchantment", "enchantment_amount",
    /// "character"}, ..]}`,
    /// `entries[i]` being the ware `blitz_choice {"idx": i}` takes.
    fn blitz_shop(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::blitz_shop(&self.inner)).map(Bound::unbind)
    }

    /// The relics still in an open Blitz chest, `[{"index", "id"}, ..]`
    /// (`take_chest_relic {"idx": index}`), else `None`.
    fn blitz_chest(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::blitz_chest(&self.inner)).map(Bound::unbind)
    }

    /// `True` while a Blitz ware's cancelable deck pick is open: the pick's
    /// `card_select` may be cancelled with `confirm_deck_selection`, which
    /// leaves the ware available.
    #[getter]
    fn blitz_pick_open(&self) -> bool {
        self.inner.blitz_pick_open()
    }

    /// `(option_id, enabled)` for every rest-site option the site
    /// offers, in the order a `RestOption{idx}` action indexes them.
    /// `option_id` is the game's own `RestSiteOption.OptionId`
    /// (`"HEAL"` / `"SMITH"` / `"KINDLE"` / ...), so a UI host can look
    /// up the real plaque art + `rest_site_ui` loc row instead of
    /// numbering the buttons. Empty outside `Phase::RestSite`.
    ///
    /// The offered set is dynamic (Shovel appends Dig, Girya Lift,
    /// PumpkinCandle Kindle, MeatCleaver Cook, a ByrdonisEgg Hatch), so
    /// an index-keyed label table in the host is wrong the moment a
    /// relic adds a third option — which is what shipped a bare
    /// "Option 2" plaque for Kindle (`wb-500a91f0d29256f6`).
    fn rest_site_options(&self) -> Vec<(String, bool)> {
        emit_rm::rest_site_options(&self.inner)
    }

    fn smith_options(&self) -> Vec<String> {
        emit_rm::smith_options(&self.inner)
    }

    /// Enchantment per Smith option, index-aligned with
    /// [`Self::smith_options`]. GH #947.
    fn smith_option_enchantments(&self) -> Vec<Option<(String, i64)>> {
        emit_rm::smith_option_enchantments(&self.inner)
    }

    /// 3-tuple of `SCREAMING_SNAKE_CASE` relic ids `(positive_1,
    /// positive_2, cursed)` rolled for the run-start Neow event, or
    /// `None` if `neow_start=False` was passed to the constructor. Bead
    /// `sts2-rs-k8z6m` (R3.1.4 under `sts2-rs-nr8l4`).
    fn neow_offers(&self) -> Option<(String, String, String)> {
        emit_rm::neow_offers(&self.inner)
    }

    /// Set Neow's three offers to the given relics (`Id.Entry` names, an
    /// optional `RELIC.` prefix allowed), in the screen's order: the two
    /// positive offers, then the curse.
    ///
    /// For rebuilding a co-op run's Neow, which the engine cannot roll: the
    /// game seeds each player's Neow with their player slot
    /// (`EventModel.cs:234`) and keeps Massive Scroll in the pool when there
    /// is more than one player (`MassiveScroll.IsAllowed`), while the engine
    /// rolls single player's (slot 0, no Massive Scroll). Reconstruction
    /// surface, NOT a parity surface.
    ///
    /// Raises `ValueError` for a name that is not a Neow relic.
    fn debug_set_neow_offers(
        &mut self,
        positive_1: &str,
        positive_2: &str,
        cursed: &str,
    ) -> PyResult<()> {
        sts2_wire::graft::set_neow_offers(&mut self.inner, positive_1, positive_2, cursed)
            .map_err(graft_err)
    }

    #[getter]
    fn character(&self) -> &'static str {
        character_str(self.inner.character_id)
    }

    fn phase(&self) -> &'static str {
        phase_str(self.inner.phase())
    }

    fn is_over(&self) -> bool {
        self.inner.is_over()
    }

    /// Run-level RNG stream cursors (read counts so far), for whole-run
    /// parity diagnostics (`run_parity.py`). Keyed to line up with the C#
    /// `RunSimulator.RngCounters()` dump — except `run_manager`, which is a
    /// Python-pin stream with no C# `RunRngType` analog (its non-zero count
    /// vs C#'s advanced `up_front` is the run-RNG divergence signal).
    fn rng_counters(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        crate::value_to_pydict(py, &emit_rm::rng_counters(&self.inner)).map(Bound::unbind)
    }

    /// Restore this run's RNG cursors from a live-game snapshot.
    ///
    /// `counters` is the `{stream: read_count}` block SpireMentor stamps onto
    /// every outbound message (`SimStateExtractor.RngState`), keyed by the
    /// same snake_case stream names this crate uses. Each named stream is
    /// fast-forwarded to its recorded count, which is what makes an imported
    /// run roll the SAME next card reward, shop stock, event and monster
    /// intent as the game it was copied from. Without it an import shares
    /// only the seed, and every downstream roll is a different run's.
    ///
    /// `run_seed` is the producer's once-hashed master seed. It must equal
    /// this run's own: counters from a different seed describe a different
    /// run's dice, and restoring those is strictly worse than restoring
    /// nothing.
    ///
    /// Returns the names it did NOT apply — streams that belong to a
    /// `CombatState` (`state_from_dict` restores those) or that this engine
    /// does not carry. Reported rather than dropped silently, because a
    /// half-restored lineage looks exactly like a whole one.
    ///
    /// Debug/reconstruction surface, not a parity surface: never call it on
    /// a recorded or parity-pinned run.
    ///
    /// Raises `ValueError` when `run_seed` disagrees, when `counters` is
    /// empty, or when a counter would move a stream BACKWARDS — the dotnet
    /// Rng can only fast-forward, and a lower count means this snapshot does
    /// not belong to this run.
    fn debug_set_rng_counters(
        &mut self,
        run_seed: u64,
        counters: &Bound<'_, PyDict>,
    ) -> PyResult<Vec<String>> {
        let counters = counters
            .iter()
            .map(|(k, v)| Ok((k.extract::<String>()?, v.extract::<u32>()?)))
            .collect::<PyResult<Vec<_>>>()?;
        sts2_wire::graft::set_rng_counters(&mut self.inner, run_seed, &counters).map_err(graft_err)
    }

    /// Place this run on `act`'s map at `(col, row)` without walking to it.
    ///
    /// The positioning half of a live-state import — see
    /// [`sts2_core::run_manager::RunManager::debug_place_on_map`] for what
    /// placement does and does not do. `visited` is the world's own
    /// visited-coord list as `(col, row)` pairs, recorded verbatim rather
    /// than inferred, because the live wire carries it exactly.
    ///
    /// Debug/reconstruction surface, not a parity surface.
    ///
    /// Raises `ValueError` for an act outside this run's range, an act the
    /// run has already passed, or a coord that is not a live node on that
    /// act's map.
    /// Build this run's act maps the way a co-op run does: one room fewer
    /// per act (C# `ActModel.GetNumberOfRooms(isMultiplayer)`), same map RNG.
    /// Call right after constructing the run, before `debug_place_on_map`.
    /// See [`sts2_core::run_manager::RunManager::debug_use_coop_maps`].
    ///
    /// Reconstruction surface, NOT a parity surface.
    ///
    /// Raises `ValueError` when the maps are already co-op sized.
    fn debug_use_coop_maps(&mut self) -> PyResult<()> {
        self.inner
            .debug_use_coop_maps()
            .map_err(|e| PyValueError::new_err(format!("debug_use_coop_maps: {e}")))
    }

    #[pyo3(signature = (act, col, row, visited, act_floor, total_floor))]
    fn debug_place_on_map(
        &mut self,
        act: u8,
        col: i32,
        row: i32,
        visited: Vec<(i32, i32)>,
        act_floor: i32,
        total_floor: i32,
    ) -> PyResult<()> {
        self.inner
            .debug_place_on_map(
                act,
                sts2_core::map::MapCoord::new(col, row),
                visited
                    .into_iter()
                    .map(|(c, r)| sts2_core::map::MapCoord::new(c, r))
                    .collect(),
                act_floor,
                total_floor,
            )
            .map_err(|e| PyValueError::new_err(format!("debug_place_on_map: {e}")))
    }

    /// Per-act pre-generated room contents (`run_room_gen::generate_all_rooms`):
    /// the C#-faithful `up_front` GenerateRooms output. Each entry is
    /// `{"normal": [id, ...], "elite": [id, ...], "boss": id}` with `UPPER_SNAKE`
    /// encounter ids matching the headless `dump_rooms` `Id.Entry`s. Ground truth
    /// for `run_parity.py --encounter-parity`. Bead `sts2-rs-jenwp` (M3).
    fn generated_rooms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::generated_rooms(&self.inner))
    }

    /// Roll one card reward off the fresh `rewards` stream (counter 0)
    /// and return each option's `{id, upgraded}`. Mirrors the C#
    /// `dump_card_reward` headless command (`CardFactory.CreateForReward`
    /// via `CardCreationOptions.ForRoom`) so `run_parity.py
    /// --reward-parity` can compare the reward RNG + character-pool
    /// ordering with no combat plumbing. MUTATES the rewards stream +
    /// pity counter — call once per fresh `RunManager`. `room_type` is
    /// `"Monster"` (regular) / `"Elite"` / `"Boss"`. M4.
    #[pyo3(signature = (count = 3, room_type = "Monster"))]
    fn dump_card_reward<'py>(
        &mut self,
        py: Python<'py>,
        count: u8,
        room_type: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let context = match room_type {
            "Elite" | "elite" => "elite",
            "Boss" | "boss" => "boss",
            _ => "regular",
        };
        let opts = sts2_core::runstate::CardRewardGenerationOptions {
            context,
            num_cards: count,
            ..Default::default()
        };
        let character = self.inner.character_id;
        let cards = sts2_content::cards::spec_index::roll_card_reward_cards(
            &mut self.inner.run_state,
            opts,
            character,
        );
        let list = PyList::empty(py);
        for c in &cards {
            let d = PyDict::new(py);
            d.set_item("id", c.card_id.to_python_name())?;
            d.set_item("upgraded", c.upgraded)?;
            list.append(d)?;
        }
        Ok(list)
    }

    /// Roll `count` relic rewards off the fresh `rewards` stream (counter 0),
    /// returning each relic's `{id}` (PascalCase `Debug` form). Mirrors the C#
    /// `dump_relic_reward` headless command (`RelicFactory.PullNextRelicFromFront`
    /// per pull: `RollRarity(player.PlayerRng.Rewards)` then a front-of-bucket
    /// grab-bag pop). Lets `run_parity.py --relic-reward-parity` compare the
    /// reward-stream rarity roll + grab-bag ordering with no combat plumbing.
    /// MUTATES the rewards stream + grab bag — call once per fresh `RunManager`.
    /// M4.
    #[pyo3(signature = (count = 1))]
    fn dump_relic_reward<'py>(
        &mut self,
        py: Python<'py>,
        count: u32,
    ) -> PyResult<Bound<'py, PyList>> {
        let rs = &mut self.inner.run_state;
        let list = PyList::empty(py);
        for _ in 0..count {
            let rarity = rs.roll_reward_relic_rarity();
            if let Some(id) = rs.pop_relic_from_grab_bag(rarity) {
                let d = PyDict::new(py);
                d.set_item("id", format!("{id:?}"))?;
                list.append(d)?;
            }
        }
        Ok(list)
    }

    /// Generate a full normal-merchant inventory off the fresh `shops` +
    /// `rewards` streams and return its card / colorless / relic / potion
    /// rows + the Shops/Rewards read counts. Mirrors the C# `dump_shop`
    /// headless command (`MerchantInventory.CreateForNormalMerchant`) so
    /// `run_parity.py --shop-parity` can compare item identities, prices,
    /// on-sale slot, and per-stream read counts with no combat plumbing.
    /// MUTATES both streams — call once per fresh `RunManager`. M4.
    fn dump_shop<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let character = self.inner.run_state.character_id;
        let shops0 = self.inner.run_state.rng.shops.counter();
        let rewards0 = self.inner.run_state.rng.rewards.counter();
        let inv = sts2_content::cards::spec_index::generate_merchant_inventory(
            &mut self.inner.run_state,
            character,
        );
        let shops_reads = self.inner.run_state.rng.shops.counter() - shops0;
        let rewards_reads = self.inner.run_state.rng.rewards.counter() - rewards0;

        let card_dict =
            |py: Python<'py>, e: &sts2_core::shop::ShopCardEntry| -> PyResult<Py<PyDict>> {
                let d = PyDict::new(py);
                d.set_item("id", e.card.as_ref().map(|c| c.card_id.to_python_name()))?;
                d.set_item("upgraded", e.card.as_ref().is_some_and(|c| c.upgraded))?;
                d.set_item("on_sale", e.on_sale)?;
                d.set_item("price", e.price)?;
                Ok(d.into())
            };

        let cards = PyList::empty(py);
        for e in &inv.cards {
            cards.append(card_dict(py, e)?)?;
        }
        let colorless = PyList::empty(py);
        for e in &inv.colorless_cards {
            colorless.append(card_dict(py, e)?)?;
        }
        let relics = PyList::empty(py);
        for e in &inv.relics {
            let d = PyDict::new(py);
            d.set_item("id", e.relic_id.map(|r| format!("{r:?}")))?;
            d.set_item("price", e.price)?;
            relics.append(d)?;
        }
        let potions = PyList::empty(py);
        for e in &inv.potions {
            let d = PyDict::new(py);
            d.set_item("id", e.potion_kind.map(|k| format!("{k:?}")))?;
            d.set_item("price", e.price)?;
            potions.append(d)?;
        }

        let out = PyDict::new(py);
        out.set_item("cards", cards)?;
        out.set_item("colorless", colorless)?;
        out.set_item("relics", relics)?;
        out.set_item("potions", potions)?;
        out.set_item("removal_cost", inv.removal_cost)?;
        out.set_item("shops_reads", shops_reads)?;
        out.set_item("rewards_reads", rewards_reads)?;
        Ok(out)
    }

    /// Spawn `encounter_id`'s roster off the fresh `niche` stream (counter 0
    /// on a just-constructed `RunManager`) and return each enemy's
    /// `{id, max_hp, current_hp}` in spawn order. Mirrors the C# ground truth
    /// (`enter_room` + `get_state` on a fresh run, `niche@0`) used by
    /// `run_parity.py --roster-parity`: C# `CombatState.CreateCreature` rolls
    /// every enemy's HP off `RunState.Rng.Niche`. `id` is the canonical
    /// monster id (`MonsterKind::python_name`, matching C# `Monster.Id.Entry`
    /// after normalization). MUTATES the `niche` stream — call once per fresh
    /// `RunManager`. Returns an empty list for an unknown encounter id. M3b.
    fn dump_roster<'py>(
        &mut self,
        py: Python<'py>,
        encounter_id: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        if let Some(roster) = sts2_content::run_callbacks::dump_roster_for_encounter(
            &mut self.inner.run_state,
            encounter_id,
        ) {
            for (id, max_hp, current_hp) in roster {
                let d = PyDict::new(py);
                d.set_item("id", id)?;
                d.set_item("max_hp", max_hp)?;
                d.set_item("current_hp", current_hp)?;
                list.append(d)?;
            }
        }
        Ok(list)
    }

    #[getter]
    fn current_hp(&self) -> i32 {
        self.inner.run_state.current_hp
    }

    #[getter]
    fn max_hp(&self) -> i32 {
        self.inner.run_state.max_hp
    }

    #[getter]
    fn gold(&self) -> i32 {
        emit_rm::gold(&self.inner)
    }

    #[getter]
    fn act_index(&self) -> u8 {
        self.inner.run_state.act_index
    }

    #[getter]
    fn ascension_level(&self) -> u8 {
        self.inner.run_state.ascension_level
    }

    /// Debug/coverage override mirroring the C# headless `set_player`
    /// scalar subset (HP / max-HP / gold). Used by the invincible-lockstep
    /// act-2/3 sampling driver to pin both engines to identical HP so a
    /// random-policy run survives into the later acts. Propagates HP into
    /// the live combat creature when a fight is active. Never call on a
    /// trace-recorded run — it perturbs combat state.
    #[pyo3(signature = (hp = None, max_hp = None, gold = None))]
    fn set_player(&mut self, hp: Option<i32>, max_hp: Option<i32>, gold: Option<i32>) {
        self.inner.debug_set_player(hp, max_hp, gold);
    }

    /// Debug/coverage override mirroring the C# headless `set_player`
    /// `deck` / `relics` keys: REPLACE the master deck and the relic list,
    /// silently. Unlike [`Self::force_add_relic`] it fires no `after_obtained`
    /// (so no RNG draw and no on-obtain effect), because C# `set_player`
    /// doesn't either, and an asymmetry here would diverge the streams of a
    /// lockstep run. Relics do leave the grab bags, on both engines. Deck entries are `ID` or `ID+1`, as in the C# command.
    /// Used by `act23_state_parity.py --random-loadout`. Never call on a
    /// trace-recorded run.
    #[pyo3(signature = (deck = None, relics = None))]
    fn debug_set_loadout(
        &mut self,
        deck: Option<Vec<String>>,
        relics: Option<Vec<String>>,
    ) -> PyResult<()> {
        // Build each card for the run's game build, as every real deck add
        // does (`build_card_for_version`): the unversioned factory minted
        // v0.107.1 PODs, so a grafted v0.111.0 Outbreak stayed a Power in the
        // master deck and WarPaint's Skill filter skipped it (loadout Silent
        // v0.111.0 2028: one fewer `Rng.Niche` read, wrong Axebot HP).
        let version = self.inner.run_state.game_version;
        let deck = deck
            .map(|names| {
                names
                    .iter()
                    .map(|name| {
                        let (base, upgraded) = match name.strip_suffix("+1") {
                            Some(base) => (base, true),
                            None => (name.as_str(), false),
                        };
                        sts2_core::build_card_for_version(
                            card_id_from_str(base)?,
                            upgraded,
                            version,
                        )
                        .ok_or_else(|| PyValueError::new_err(format!("no card spec for {name:?}")))
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        let relics = relics
            .map(|names| {
                names
                    .iter()
                    .map(|name| {
                        let stripped = name.strip_prefix("RELIC.").unwrap_or(name);
                        // The parser's roster omits the build-only relics
                        // (`RelicId::V0111_ONLY` / `V0113_ONLY`): resolve against
                        // the run's build. A run can also already own one
                        // (Neow's Sacrifice).
                        sts2_wire::graft::resolve_relic_id(stripped, version)
                            .or_else(|| {
                                let owned = self.inner.run_state.relics.iter();
                                owned.copied().find(|r| r.to_python_name() == stripped)
                            })
                            .ok_or_else(|| {
                                PyValueError::new_err(format!("unknown relic id {name:?}"))
                            })
                    })
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        // Parsed in full first: a bad id must not leave half a loadout.
        let rs = &mut self.inner.run_state;
        if let Some(deck) = deck {
            rs.master_deck = deck.into_iter().collect();
        }
        if let Some(relics) = relics {
            for &relic in &relics {
                rs.remove_relic_from_grab_bags(relic);
            }
            rs.relics = relics.into_iter().collect();
        }
        Ok(())
    }

    /// Install `state` (e.g. from `build_scenario_state`) as this run's live
    /// fight in a `room_type` room ("monster" / "elite" / "boss"), so a run
    /// agent (`MctsCombatAgent.step`) plays it with the deployed combat
    /// policy and the tier's budget (read from `current_room`, which the core
    /// hook sets only when the run has none — true of a fresh run).
    /// Diagnostics only (GH #777): the run's deck, relics and map position
    /// are NOT made consistent with the fight.
    ///
    /// `encounter` names the fight's encounter (`CombatState.Encounter.Id.Entry`,
    /// e.g. `"TUNNELER_WEAK"`): the run then reports it as
    /// `combat_state().encounter_id`, which the e2e student reads (RUNCTX
    /// `X_ID_AUX`, GH #1197). An event fight's id (`PUNCH_OFF_EVENT_ENCOUNTER`)
    /// stages that event fight's request, as the event does
    /// (`sts2_wire::graft::set_combat_encounter`, GH #1477). An id the sim has
    /// no fight for raises `ValueError` and installs nothing.
    #[pyo3(signature = (state, room_type, encounter = None))]
    fn debug_enter_combat(
        &mut self,
        state: &crate::PyCombatState,
        room_type: &str,
        encounter: Option<&str>,
    ) -> PyResult<()> {
        use sts2_core::runstate::RoomType;
        let rt = match room_type {
            "monster" => RoomType::Monster,
            "elite" => RoomType::Elite,
            "boss" => RoomType::Boss,
            other => {
                return Err(PyValueError::new_err(format!(
                    "debug_enter_combat: room_type must be monster/elite/boss, got {other:?}"
                )))
            }
        };
        // First: a bad id writes nothing (the setter fails before any write),
        // and entering the fight leaves the encounter alone.
        if let Some(id) = encounter {
            sts2_wire::graft::set_combat_encounter(&mut self.inner, id)
                .map_err(|e| PyValueError::new_err(format!("debug_enter_combat: {e}")))?;
        }
        self.inner.debug_enter_combat(state.inner.clone(), rt);
        Ok(())
    }

    // ---- Graft setters (`sts2_wire::graft`) ---------------------------------
    //
    // Park a rebuilt run AT the decision the live game shows. Each takes data
    // in the shape its matching getter emits, so `setter(getter())` on a real
    // run reproduces `get_available_actions()`. Reconstruction surfaces: no
    // RNG read, no on-obtain hook — never call one on a recorded or
    // parity-pinned run. Card specs are `{"id", "upgraded" (bool | level),
    // "enchantment" (str | (str, amount) | None), "enchantment_amount"}` or
    // a bare id (`"BASH"`, `"BASH+1"`); ids in any getter / mod spelling.

    /// Replace the master deck with `cards` (card specs, deck order), each
    /// built for the run's game version with its enchantment stamped. No
    /// relic / on-obtain / deck-add hook fires. Returns the ids it could not
    /// build (left out of the deck).
    fn debug_set_master_deck(&mut self, cards: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let cards: serde_json::Value = pythonize::depythonize(cards)?;
        sts2_wire::graft::set_master_deck(&mut self.inner, &cards).map_err(graft_err)
    }

    /// Set the current room's type (`current_room()["room_type"]` names:
    /// monster / elite / boss / event / shop / rest_site / treasure), keeping
    /// its map node; a coord-less room is made when there is none. The
    /// reward chain reads it (a card reward after a `?` fight).
    fn debug_set_room_type(&mut self, room_type: &str) -> PyResult<()> {
        sts2_wire::graft::set_room_type(&mut self.inner, room_type).map_err(graft_err)
    }

    /// Open the card-reward phase with `cards` (card specs; upgrade and
    /// enchantment are kept by the pick). `choose_screen` marks a run-effect
    /// choose screen (`card_offer_choose_screen`), `can_skip=False` a forced
    /// pick (no skip, no Pael's Wing). With `bundles` (`card_reward_bundles()`
    /// shape: a list of packs of card ids/specs) it is a Scroll Boxes pack
    /// pick instead and `cards` is ignored. Raises `ValueError` on an unknown
    /// id or an empty offer.
    #[pyo3(signature = (cards, can_skip = true, choose_screen = false, bundles = None))]
    fn debug_open_card_offer(
        &mut self,
        cards: &Bound<'_, PyAny>,
        can_skip: bool,
        choose_screen: bool,
        bundles: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let cards: serde_json::Value = pythonize::depythonize(cards)?;
        let bundles: Option<serde_json::Value> = bundles.map(pythonize::depythonize).transpose()?;
        sts2_wire::graft::open_card_offer(
            &mut self.inner,
            &cards,
            can_skip,
            choose_screen,
            bundles.as_ref(),
        )
        .map_err(graft_err)
    }

    /// Stand in an Event room bound to `event_id` at page 0, phase `event`,
    /// as real room entry leaves it. Accepts the game's C# `Id.Entry`
    /// (`TEA_MASTER`, `NEOW`), the engine name (`TeaMaster`), an `EVENT.`
    /// prefix, a missing/extra `THE_`, and the loc aliases `MR_STRUGGLES` /
    /// `PROCEED`. Returns the bound event's python name; `ValueError` when
    /// unknown. Does not advance the act's visited-events cursor and leaves
    /// every RNG cursor as it was; later pages are reached by replaying
    /// `take_action(event_choice)` from page 0.
    fn debug_enter_event(&mut self, event_id: &str) -> PyResult<String> {
        sts2_wire::graft::enter_event(&mut self.inner, event_id).map_err(graft_err)
    }

    /// Advance the current act's event cursor by one, as C# entering any
    /// top-level event room does (`RunManager.EnterRoom` →
    /// `Act.MarkRoomVisited(RoomType.Event)`, `RunManager.cs:1340`,
    /// `RoomSet.cs:99`). The engine advances it when it pulls an event, so a
    /// room it entered without a pull ([`Self::debug_enter_event`]) leaves it
    /// one behind the C# oracle's `enter_room {type: event}`. The parity
    /// walk's `--force-event` calls this after that entry (GH #1522).
    fn debug_mark_event_room_visited(&mut self) {
        let rs = &mut self.inner.run_state;
        let act_idx = rs.act_index() as usize;
        if let Some(act) = act_idx.checked_sub(1).and_then(|i| rs.acts.get_mut(i)) {
            act.events_visited = act.events_visited.wrapping_add(1);
        }
    }

    /// Stand at a rest site (phase `rest_site`) and return the offered option
    /// ids (`rest_site_options()` ids, `rest_option` index order). `taken`
    /// lists options already used this visit (MiniatureTent's second pick):
    /// they are not offered again, and leaving becomes legal.
    #[pyo3(signature = (taken = Vec::new()))]
    fn debug_enter_rest_site(&mut self, taken: Vec<String>) -> PyResult<Vec<String>> {
        sts2_wire::graft::enter_rest_site(&mut self.inner, &taken).map_err(graft_err)
    }

    /// Drop every queued player choice and the effects deferred until one
    /// resolves. A run rebuilt from a live screen calls it after
    /// `force_add_relic`: the live run already made the pickups' choices
    /// (Lead Paperweight's choose screen, GH #1183).
    fn debug_clear_pending_choices(&mut self) {
        self.inner.debug_clear_pending_choices();
    }

    /// Queue `n` interactive deck removals (`remove_deck_card` preempts).
    fn debug_queue_deck_removals(&mut self, n: u32) {
        self.inner.debug_queue_deck_removals(n);
    }

    /// Queue `n` interactive deck upgrades (`upgrade_deck_card` preempts).
    fn debug_queue_deck_upgrades(&mut self, n: u32) {
        self.inner.debug_queue_deck_upgrades(n);
    }

    /// Queue `n` interactive deck transforms (NewLeaf shape: the replacement
    /// is rolled after the pick). `basic_only` limits the pool to Basic cards
    /// (Wood Carvings), whose fixed replacement is not modelled.
    #[pyo3(signature = (n, basic_only = false))]
    fn debug_queue_deck_transforms(&mut self, n: u32, basic_only: bool) {
        self.inner.debug_queue_deck_transforms(n, basic_only);
    }

    /// Queue `count` interactive deck enchants stamping `amount` of
    /// `enchantment` (`GOOPY`, `ENCHANTMENT.SHARP`, …); `optional` for an
    /// "up to N" screen; `card_type` (`attack` / `skill` / `power`) to
    /// restrict the pool (Self-Help Book).
    #[pyo3(signature = (enchantment, amount = 1, optional = false, count = 1, card_type = None))]
    fn debug_queue_deck_enchant(
        &mut self,
        enchantment: &str,
        amount: i32,
        optional: bool,
        count: u32,
        card_type: Option<&str>,
    ) -> PyResult<()> {
        sts2_wire::graft::queue_deck_enchant(
            &mut self.inner,
            enchantment,
            amount,
            optional,
            count,
            card_type,
        )
        .map_err(graft_err)
    }

    /// Queue a multi-pick card grant over `cards` (card specs): pick up to
    /// `pick`, at least `min_pick` (`card_grant_options()` /
    /// `pending_card_grants` / `pending_card_grant_min` read it back).
    #[pyo3(signature = (cards, pick = 1, min_pick = 1))]
    fn debug_queue_card_grant(
        &mut self,
        cards: &Bound<'_, PyAny>,
        pick: usize,
        min_pick: usize,
    ) -> PyResult<()> {
        let cards: serde_json::Value = pythonize::depythonize(cards)?;
        sts2_wire::graft::queue_card_grant(&mut self.inner, &cards, pick, min_pick)
            .map_err(graft_err)
    }

    /// Queue a full-belt potion reward of `potion_id` (`FIRE_POTION`,
    /// `FirePotion`, `POTION.X`): the `potion_swap` decision (decline first,
    /// then one per belt slot) preempts. Needs `interactive_potion_swap=True`
    /// only for the engine to RAISE swaps itself; a queued one always shows.
    fn debug_queue_potion_swap(&mut self, potion_id: &str) -> PyResult<()> {
        sts2_wire::graft::queue_potion_swap(&mut self.inner, potion_id).map_err(graft_err)
    }

    /// Open the reward screen (phase `"rewards"`) over `rewards`, listed in
    /// the given order: dicts in `reward_screen_entries()` shape, of `type`
    /// `gold` (`amount`) or `card_removal` (`count`, default 1). Leaving it
    /// routes on as after a combat room's rewards.
    fn debug_open_reward_screen(&mut self, rewards: &Bound<'_, PyAny>) -> PyResult<()> {
        use sts2_core::runstate::ScreenReward;
        let rewards: Vec<serde_json::Value> = pythonize::depythonize(rewards)?;
        let int = |r: &serde_json::Value, k: &str, default: Option<i64>| {
            r.get(k)
                .and_then(serde_json::Value::as_i64)
                .or(default)
                .ok_or_else(|| PyValueError::new_err(format!("reward {r} needs `{k}`")))
        };
        let mut items = Vec::with_capacity(rewards.len());
        for r in &rewards {
            items.push(match r.get("type").and_then(serde_json::Value::as_str) {
                Some("gold") => ScreenReward::Gold(
                    i32::try_from(int(r, "amount", None)?)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                Some("card_removal") => ScreenReward::CardRemoval(
                    u32::try_from(int(r, "count", Some(1))?)
                        .map_err(|e| PyValueError::new_err(e.to_string()))?,
                ),
                other => {
                    return Err(PyValueError::new_err(format!(
                        "unsupported reward type {other:?}"
                    )))
                }
            });
        }
        self.inner.debug_open_reward_screen(items);
        Ok(())
    }

    /// Open the boss-relic phase with `relic_ids` (`boss_relic_options()`
    /// PascalCase, `RELIC.X`, `X`) — also the Act 2/3 Ancient's choice. The
    /// player counts as already healed (no Ancient heal, no DustyTome read,
    /// no MawBank). The pick advances the act first iff the run stands in a
    /// Boss room below act 3 (`debug_place_on_map` at the previous act's boss
    /// node); placed on the new act's map, it keeps the act.
    fn debug_open_boss_relic(&mut self, relic_ids: Vec<String>) -> PyResult<()> {
        sts2_wire::graft::open_boss_relic(&mut self.inner, &relic_ids).map_err(graft_err)
    }

    /// Open the shop with `inventory` in exactly `shop_inventory()`'s shape.
    /// Prices are the DISPLAYED ones (after Courier / Membership Card) and
    /// are inverted to the stored base the forward computation reproduces;
    /// a row may instead carry `"base_price"` (and the dict
    /// `"removal_base_cost"`) to set the stored value directly. Returns the
    /// rows no base price maps onto (`"cards[2]"`, `"removal_cost"`), which
    /// keep the displayed value.
    fn debug_open_shop(&mut self, inventory: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
        let inventory: serde_json::Value = pythonize::depythonize(inventory)?;
        sts2_wire::graft::open_shop(&mut self.inner, &inventory).map_err(graft_err)
    }

    #[getter]
    fn player_won(&self) -> bool {
        self.inner.run_state.player_won
    }

    /// List of owned relics as the C# game-style `RELIC.<UPPER_SNAKE>`
    /// identifiers — matches the format emitted by scraped `.run`
    /// files at `../sts2_run_scraper/data/files/`. Bead `sts2-rs-plrg2`.
    fn relics(&self) -> Vec<String> {
        emit_rm::relics(&self.inner)
    }

    /// Each owned relic as the game draws its icon (GH #1922), in owned
    /// order: `{"id": "VENERABLE_TEA_SET", "status": "active", "counter":
    /// None}`. `status` is `"normal"` / `"active"` (pulsing: the next
    /// trigger fires or an effect is pending) / `"disabled"` (greyed out:
    /// used up or melted), C# `RelicModel.Status`; `counter` is the number
    /// on the icon, `None` where the game shows none. Read off the live
    /// fight during combat. See `sts2_wire::emit::run_manager::relic_states`.
    fn relic_states<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::relic_states(&self.inner))
    }

    /// Potion belt — the potions the player currently holds, as
    /// `PascalCase` `PotionKind` debug names (e.g. `"FirePotion"`). The
    /// workbench's `display_maps.loc_id` normalizes these to the
    /// SCREAMING_SNAKE loc-key / art stem. Empty when the belt is empty.
    ///
    /// During combat the live belt is the combat-side
    /// `CombatState::player.potions` (seeded from the run belt at
    /// `enter_combat`, written back at `exit_combat`), so a potion drunk
    /// mid-fight disappears from this list immediately — without it, the
    /// UI would keep showing a spent potion until combat ended. Outside
    /// combat the run-level belt is authoritative. Bead `sts2-rs-01o`.
    ///
    /// The combat belt is only authoritative while combat is actually
    /// LIVE ([`Phase::Combat`]). After a non-boss fight, `self.inner.combat`
    /// is NOT torn down — it lingers (with `is_over == true`) through the
    /// card-reward / map / event phases until the next `enter_combat`
    /// replaces it. Reading that stale combat belt during those phases
    /// would shadow `run_state.potions`, hiding any potion the combat-end
    /// reward stream just dropped (it lands on the run belt, then seeds
    /// the next combat). So gate on the phase, not merely `combat.is_some()`.
    fn potions(&self) -> Vec<String> {
        emit_rm::potions(&self.inner)
    }

    /// Maximum potion-belt slots (run-side: A4 TightBelt and any
    /// `gain_potion_slots` effects included). The PPO env masks
    /// `shop_buy_potion` when the belt is full — the engine deliberately
    /// accepts that action as a C#-lockstep graceful no-op
    /// (`do_shop_buy_potion` `PotionBeltFull => Advanced`), which would
    /// deadlock a greedy argmax policy.
    fn max_potion_slots(&self) -> i32 {
        self.inner.run_state.max_potion_slots
    }

    fn master_deck(&self) -> Vec<String> {
        emit_rm::master_deck(&self.inner)
    }

    /// The live merchant inventory while in `Phase::Shop`, or `None`.
    ///
    /// Surfaces concrete ids + prices so a UI host can render names/costs
    /// (the `shop_buy_*` actions carry only an index). Card entries combine
    /// the character row then the colorless row, so `idx` matches the
    /// `shop_buy_card` index space. `available` is `true` for in-stock,
    /// payload-bearing slots (sold-out slots have a sentinel price).
    fn shop_inventory(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::shop_inventory(&self.inner)).map(Bound::unbind)
    }

    /// Master deck with per-card upgrade flag as `[(id_str, upgraded), …]`.
    /// Used by the R-Act1-Replay probe to verify that on-obtain relic
    /// listeners like Whetstone actually applied their upgrades, which
    /// the bare `master_deck()` string formatter elides.
    fn master_deck_detailed(&self) -> Vec<(String, bool)> {
        emit_rm::master_deck_detailed(&self.inner)
    }

    /// Each deck card's enchantment as `(UPPER_SNAKE id, amount)` or `None`,
    /// index-aligned with [`Self::master_deck_detailed`]. GH #947.
    fn master_deck_enchantments(&self) -> Vec<Option<(String, i64)>> {
        emit_rm::master_deck_enchantments(&self.inner)
    }

    /// `(card_id, upgraded)` for the pending deck-removal offer, in C#
    /// `FromDeckForRemoval` order (removable cards only, Curse-type sorted to
    /// the front). The workbench renders these as the removal `card_select`
    /// options; the chosen index is a position in THIS list, which
    /// `remove_deck_card` maps back to the raw master-deck position. Mirrors
    /// `RunState::removal_offer_order`. Bead: deck-removal curse-front parity.
    fn card_removal_options(&self) -> Vec<(String, bool)> {
        emit_rm::card_removal_options(&self.inner)
    }

    /// Enchantment per removal option, index-aligned with
    /// [`Self::card_removal_options`]. GH #947.
    fn card_removal_option_enchantments(&self) -> Vec<Option<(String, i64)>> {
        emit_rm::card_removal_option_enchantments(&self.inner)
    }

    /// Append a card to the master deck by id (e.g. `"CARD.STRIKE"` or
    /// `"STRIKE"`). Bypasses the card-reward sampler entirely so a
    /// replay driver can inject the human's actual picks even when the
    /// engine's reward RNG drifts from the C# pin (bead
    /// `sts2-rs-i6h9i.1.1`). Mirrors the deck-side effect of
    /// `RunManager::do_card_reward_pick` (see `run_manager.rs:1078`).
    ///
    /// Does NOT advance phase or consume a pending reward — call after
    /// taking a `pick_card_reward {idx: None}` (skip) so the engine's
    /// reward queue drains while the deck still matches the human's.
    /// Bead `sts2-rs-i6h9i.1`.
    fn force_add_card(&mut self, card_id: &str) -> PyResult<()> {
        let cid = card_id_from_str(card_id)?;
        // Build via the registered factory so spec stats (cost / damage /
        // block / keywords) are populated, matching the real card-reward
        // path; fall back to a bare POD only if no spec is known.
        let card = sts2_core::lookup_card_factory()
            .and_then(|f| f(cid, false))
            .unwrap_or_else(|| {
                let mut c = sts2_core::cards::Card::pod_defaults();
                c.card_id = cid;
                c
            });
        let mut card = card;
        card.normalize_for_version(self.inner.run_state.game_version);
        self.inner.run_state.master_deck.push(card);
        Ok(())
    }

    /// Upgrade the first un-upgraded master-deck entry matching
    /// `card_id`. Used by the `act1_replay` driver to mirror scraped
    /// smith picks when the engine's smith RNG / surface can't be
    /// driven to the exact human-chosen card. Returns `True` on a
    /// successful upgrade, `False` if no matching un-upgraded card
    /// exists. Bead `sts2-rs-i6h9i.1`.
    fn force_upgrade_card(&mut self, card_id: &str) -> PyResult<bool> {
        let cid = card_id_from_str(card_id)?;
        for c in &mut self.inner.run_state.master_deck {
            if c.card_id == cid && !c.upgraded {
                c.upgraded = true;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Remove the first master-deck entry matching `card_id`. Accepts the
    /// scraped `"CARD.DOUBT"` / bare `"DOUBT"` forms **and** the Debug
    /// enum name emitted by [`Self::master_deck_detailed`] (e.g.
    /// `"AscendersBane"`), because `card_id_from_str` falls through to a
    /// case/underscore-insensitive `normalize` match. This lets the
    /// `act1_replay` deck-reconcile both replay scraped `cards_removed`
    /// (shop / event card-removal services) and strip engine-side cards
    /// the human's run never carried — the missing inverse of
    /// [`Self::force_add_card`]. Prefers removing an un-upgraded copy so a
    /// later [`Self::force_upgrade_card`] reconcile still has an
    /// upgradable target. Returns `True` if a card was removed, `False`
    /// if no matching entry exists. Bead `sts2-rs-i6h9i.1`.
    fn force_remove_card(&mut self, card_id: &str) -> PyResult<bool> {
        let cid = card_id_from_str(card_id)?;
        let deck = &mut self.inner.run_state.master_deck;
        let pos = deck
            .iter()
            .position(|c| c.card_id == cid && !c.upgraded)
            .or_else(|| deck.iter().position(|c| c.card_id == cid));
        if let Some(pos) = pos {
            deck.remove(pos);
            return Ok(true);
        }
        Ok(false)
    }

    /// Grant a relic to the player by id (e.g. `"RELIC.WHETSTONE"` or
    /// `"WHETSTONE"`), bypassing the relic-reward sampler. Mirrors
    /// the side effect of `RunState::accept_relic_reward` (see
    /// `runstate.rs:1606`):
    ///
    /// 1. Pushes the [`RelicId`] onto `run_state.relics`.
    /// 2. Stashes `last_obtained_relic` so per-relic listeners can
    ///    self-gate (Astrolabe et al.).
    /// 3. Fires the `after_obtained` dispatch directly (no
    ///    `with_deferred_followup_rewards` wrap), so listeners that
    ///    grant follow-up effects apply them eagerly: Whetstone
    ///    auto-upgrades 2 random attacks, `WarPaint` auto-upgrades
    ///    Skills, etc. The deferred path (which queues a
    ///    player-pickable reward instead) is wrong for the replay
    ///    driver — there is no human pick to mirror, and the queued
    ///    reward never gets resolved by the dispatcher, silently
    ///    no-op'ing the relic.
    ///
    /// Returns `True` on success. Returns `False` if the player already
    /// owns the relic (idempotent — STS-style relics don't stack).
    ///
    /// Used by the R-Act1-Replay driver (`act1_replay.py` W8.5) to
    /// mirror scraped `relic_choices[was_picked]` across every floor
    /// type without going through the diverged relic-reward RNG.
    /// Bead `sts2-rs-i6h9i.1`.
    fn force_add_relic(&mut self, relic_id: &str) -> PyResult<bool> {
        sts2_wire::graft::force_add_relic(&mut self.inner, relic_id).map_err(graft_err)
    }

    /// Active-event option list as `[(option_id, label), …]`, or `None`
    /// when no event is currently materialized (i.e.
    /// `RunState::current_event` is `None`). Mirrors
    /// `sts2_content::events::dispatch::present`. Bead `sts2-rs-h9qn3`
    /// (W4): lets Python drivers map scraped `TextKey` strings
    /// (`<EVENT_ID>.pages.INITIAL.options.<OPT>.title`) to the engine
    /// option index by lower-casing the trailing path segment and
    /// looking it up against the returned `option_id` column.
    fn event_options(&self) -> Option<Vec<(String, String)>> {
        emit_rm::event_options(&self.inner)
    }

    /// Rich active-event option list as
    /// `[{"option_id", "label", "description", "enabled"}, …]`, or
    /// `None` when no event is materialized. Unlike
    /// [`Self::event_options`] (which returns only `(option_id, label)`
    /// tuples), this surfaces the per-choice long-form `description`
    /// (e.g. "Take 5 damage, gain a colorless card.") and the `enabled`
    /// gate so a UI can render the full choice screen the C# game
    /// shows on arrival.
    ///
    /// Also carries `loc_key` + `vars`: the game's own localization path
    /// for the choice and the values for its `{VarName}` placeholders. A
    /// display layer should PREFER those — `label` / `description` are
    /// developer shorthand written for logs, and read as such next to the
    /// real game ("Gain a random potion." vs "Procure 1 random Potion.").
    ///
    /// `masked=True` (#1181) returns the view a hidden-information policy
    /// may read: an option that gains a relic keeps `relics_gained = 1` and
    /// its losses, and its gold / HP / max-HP / potion / card gains read 0,
    /// because the raw preview includes the ROLLED relic's pickup. The
    /// default (`masked=False`) is the raw preview the deployed PPO
    /// champions were trained on, unchanged.
    #[pyo3(signature = (masked = false))]
    fn event_option_infos(&self, py: Python<'_>, masked: bool) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::event_option_infos_with(&self.inner, masked))
            .map(Bound::unbind)
    }

    /// Materialize the random event for the room the player is standing
    /// in: if `RunState::current_event` is `None`, roll the next allowed
    /// event from the act pool ([`dispatch::pick_event`]) and bind it via
    /// `enter_event_room`, so [`Self::event_options`] /
    /// [`Self::event_option_infos`] return the real choices immediately.
    ///
    /// The C# game presents the event (name, body, options) on arrival;
    /// the Rust port otherwise defers the pick until the first
    /// `EventChoice` resolves, leaving a UI with nothing to show. This
    /// lets a driver present the event up front. Idempotent — a no-op
    /// when an event is already bound (so it never double-advances the
    /// act's `events_visited` cursor). The deterministic, RNG-free pick
    /// matches what the lazy resolve path would have selected.
    ///
    /// Returns the bound event's Python class name (e.g. "LostWisp"),
    /// or `None` when no event is active and none could be picked.
    fn materialize_event(&mut self) -> Option<String> {
        sts2_content::events::dispatch::bind_pending_event_callback(&mut self.inner.run_state);
        // The Fake Merchant's page is its shop: the phase turns `shop`
        // (GH #1607).
        self.inner.open_fake_merchant_if_bound();
        self.inner
            .run_state
            .current_event
            .map(|id| id.python_name().to_string())
    }

    /// Python class name of the currently-bound event (e.g.
    /// "LostWisp"), or `None` outside an event room.
    fn current_event_name(&self) -> Option<String> {
        self.inner
            .run_state
            .current_event
            .map(|id| id.python_name().to_string())
    }

    /// Force-bind a SPECIFIC event by its Python class name (e.g.
    /// "LostWisp"), bypassing the act-pool draw, so
    /// [`Self::event_option_infos`] returns that event's options
    /// immediately. This is the Rust analogue of the C# headless
    /// `enter_room {type: event, event: <Id.Entry>}` command
    /// (`RunSimulator.EnterRoomImpl`) — it lets `event_parity.py`
    /// present any event's option list on either engine WITHOUT a map
    /// walk or combat, so option-level parity can be checked across all
    /// acts. Overwrites any currently-bound event (including the
    /// run-start Neow), and does NOT advance the act `events_visited`
    /// cursor (it is not a pool pick). Returns the bound event's Python
    /// class name, or `None` if `name` resolves to no known `EventId`.
    fn force_event(&mut self, name: &str) -> Option<String> {
        let id = sts2_core::EventId::from_python_name(name)?;
        sts2_content::events::dispatch::begin_event(&mut self.inner.run_state, id);
        Some(id.python_name().to_string())
    }

    fn card_reward_options<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::card_reward_options(&self.inner))
    }

    /// Currently-offered card-reward `CardId` list as
    /// `["CARD.<UPPER_SNAKE>", …]` strings — matches the format
    /// emitted by scraped `.run` files at
    /// `../sts2_run_scraper/data/files/`. Empty when no card-reward
    /// fan-out is pending (e.g. relic-only reward, or outside the
    /// `CardReward` phase entirely).
    ///
    /// Bead `sts2-rs-ze744` (W5a — R-Act1-Replay). Index aligns with
    /// `PickCardReward{Some(idx)}` — Python drivers can match scraped
    /// `card_choices[*].card_id` against this list to find `idx`, then
    /// dispatch the action. A scraped `card_choices` entry with no
    /// pick maps to `PickCardReward{idx: None}` (skip).
    fn card_reward_option_ids(&self) -> Vec<String> {
        emit_rm::card_reward_option_ids(&self.inner)
    }

    /// Per-option upgrade flags, index-aligned with
    /// [`Self::card_reward_option_ids`] — `roll_for_upgrade` pre-upgrades
    /// non-rare reward options in acts 2+ (`card_rewards.rs`), and
    /// SilverCrucible stamps its own. Shorter than the ids list (or empty)
    /// means "not upgraded": bundle and choose-screen offerings carry no
    /// upgrade state, per `RunManager::card_reward_upgraded_flags`.
    ///
    /// The heuristic run policy has always read this (`runai::view`); the PPO
    /// obs could not, so a free upgraded reward featurized as the base card
    /// (GH #545).
    fn card_reward_option_upgraded(&self) -> Vec<bool> {
        emit_rm::card_reward_option_upgraded(&self.inner)
    }

    /// Per-option enchantment (a relic stamp, GH #806), index-aligned with
    /// [`Self::card_reward_option_ids`]; shorter (or empty) means "not
    /// enchanted". GH #947.
    fn card_reward_option_enchantments(&self) -> Vec<Option<(String, i64)>> {
        emit_rm::card_reward_option_enchantments(&self.inner)
    }

    /// When the current `CardReward` offering is a Scroll Boxes bundle pick,
    /// returns the packs as `[["CARD.<UPPER_SNAKE>", …], …]` — one inner list
    /// per selectable pack, index-aligned with `PickCardReward{Some(i)}`.
    /// Returns `None` for an ordinary single-card reward, so a Python backend
    /// can branch to a `bundle_select` decision when this is present.
    fn card_reward_bundles(&self) -> Option<Vec<Vec<String>>> {
        emit_rm::card_reward_bundles(&self.inner)
    }

    fn map_coord(&self) -> Option<(i32, i32)> {
        emit_rm::map_coord(&self.inner)
    }

    fn act_floor(&self) -> i32 {
        self.inner.run_state.act_floor
    }

    fn total_floor(&self) -> i32 {
        self.inner.run_state.total_floor
    }

    fn run_history<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let h = self.inner.run_state.run_history();
        let d = PyDict::new(py);
        d.set_item("monster_combats_this_act", h.monster_combats_this_act)?;
        d.set_item("elite_combats_this_act", h.elite_combats_this_act)?;
        d.set_item("events_visited_this_act", h.events_visited_this_act)?;
        d.set_item("unk_monster_prob", h.unk_monster_prob)?;
        d.set_item("unk_shop_prob", h.unk_shop_prob)?;
        d.set_item("unk_treasure_prob", h.unk_treasure_prob)?;
        d.set_item("act_normal_encounters", h.act_normal_encounters)?;
        d.set_item("act_elite_encounters", h.act_elite_encounters)?;
        d.set_item("visited_events", h.visited_events)?;
        Ok(d)
    }

    /// Canonical `UPPER_SNAKE` encounter id of the pre-rolled act boss
    /// (`RunState::pinned_act_boss`), resolvable by
    /// `sts2_rs.build_scenario_state(encounter=…)`, or `None` when no
    /// boss is pinned / the pin has no content `EncounterDef` row.
    ///
    /// Act 1 pins index `ACT1_ENCOUNTERS` directly
    /// (`pre_roll_act_boss` enumerates before filtering, so
    /// `encounter_index` is a full-table index). Act 2/3 pins carry the
    /// boss-pool `EncounterSpec.name` (snake_case), which matches its
    /// `EncounterDef.id` uppercased. Lets a run-policy host simulate
    /// "this loadout vs the upcoming boss" candidate fights.
    fn pinned_boss_encounter_id(&self) -> Option<String> {
        let pin = self.inner.run_state.pinned_act_boss.as_ref()?;
        if pin.act_index == 1 {
            // GH #544: index the act-1 table THIS RUN walks. Hardcoding the
            // Overgrowth table here reported an Overgrowth boss for Underdocks
            // runs — a wrong answer, not an error, so a host asking "what am I
            // about to fight?" prepared for the wrong boss.
            return sts2_content::encounters::act1_encounters(self.inner.run_state.act1)
                .get(pin.encounter_index)
                .map(|d| d.id.to_string());
        }
        let upper = pin.display_name.to_uppercase();
        sts2_content::encounters::find(&upper).map(|d| d.id.to_string())
    }

    /// Fast-forward the combat this run is currently in through the combat
    /// surrogate, instead of playing it out.
    ///
    /// The PPO screening env's combat backend (`ppo/env.py`, `combat=
    /// "surrogate"`): one forward pass per fight in place of a 1000-sim MCTS
    /// search per decision. Rewards are unaffected — the fight is stamped
    /// terminal and the ordinary `exit_combat_and_transition` generates gold /
    /// potions / card rewards exactly as a played fight would.
    ///
    /// `outcome_base` seeds the Bernoulli survival draw; pass a per-run
    /// constant so a paired screen's two arms see the same outcome wherever
    /// they reach the same fight. Returns
    /// `{win_prob, hp_frac_lost, survived, hp_before, hp_after}`.
    ///
    /// Raises if the run is not in `Phase::Combat`.
    fn surrogate_resolve_combat<'py>(
        &mut self,
        py: Python<'py>,
        surrogate: &crate::combat_surrogate::PyCombatSurrogate,
        outcome_base: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        crate::combat_surrogate::resolve_current_combat(
            py,
            &mut self.inner,
            surrogate,
            outcome_base,
        )
    }

    fn current_room(&self, py: Python<'_>) -> PyResult<PyObject> {
        let value = emit_rm::current_room(&self.inner);
        if value.is_null() {
            return Ok(py.None());
        }
        let d = crate::value_to_pydict(py, &value)?;
        // `map_coord` is a `(col, row)` tuple on this surface; see `pair_to_tuple`.
        if let Some(coord) = d.get_item("map_coord")? {
            if !coord.is_none() {
                d.set_item("map_coord", pair_to_tuple(py, &coord)?)?;
            }
        }
        Ok(d.into_any().unbind())
    }

    /// Snapshot of the in-flight combat as a [`crate::PyCombatState`],
    /// or `None` outside [`Phase::Combat`]. Returns a CLONE — mutating
    /// the returned `CombatState` does not affect this `RunManager`.
    /// Callers wanting to advance combat should keep using
    /// `take_action({"action": "play_card", ...})` / `{"action":
    /// "end_turn"}` on the `RunManager`. The clone is intended for
    /// read-only inspection and for feeding `sts2_rs.Mcts(cs, …)` to
    /// get hint recommendations that the caller then translates back
    /// into `RunAction` dicts. Its `encounter_id` names the encounter
    /// this fight is against (GH #1097).
    ///
    /// A won non-boss fight's state is not torn down: it is still returned
    /// through the reward, map and event phases that follow, until the next
    /// fight replaces it. Check `phase() == "combat"` for a live fight; a
    /// lingering state's `encounter_id` is `None`.
    fn combat_state(&self) -> Option<crate::PyCombatState> {
        self.inner.combat.as_ref().map(|c| {
            let seed_u64 = u64::from(u32::from_ne_bytes(self.seed.to_ne_bytes()));
            crate::PyCombatState::from_inner(c.clone(), seed_u64)
                .with_encounter_id(emit_rm::combat_encounter_id(&self.inner))
        })
    }

    /// Run MCTS on a clone of the active combat and return the
    /// highest-visit action as a `RunAction` dict ready to feed back
    /// into [`Self::take_action`], or `None` when no combat is active
    /// or the action MCTS picks is not expressible at the run-action
    /// surface. `play_card` / `end_turn` / `drink_potion` /
    /// `combat_resolve_choice` all translate; only orb actions
    /// (`Channel` / `Evoke`, never emitted by `legal_actions`) fall
    /// through to `None`.
    ///
    /// Defaults track auto-memory `project_mcts_budget_knee`:
    /// `sims=1000` and `depth=10` is the published knee for Act-1
    /// normals/elites; bump `sims` to ~3000 for Act-1 bosses. Bead
    /// `sts2-rs-yb3cm` (W6).
    #[pyo3(signature = (sims = 1000, depth = 10, c_puct = std::f32::consts::SQRT_2, seed = 0, threads = 8))]
    fn mcts_pick_action(
        &self,
        py: Python<'_>,
        sims: u32,
        depth: u32,
        c_puct: f32,
        seed: u64,
        threads: u32,
    ) -> PyResult<PyObject> {
        let Some(combat) = self.inner.combat.as_ref() else {
            return Ok(py.None());
        };
        let cfg = sts2_mcts::MctsConfig {
            c_puct,
            max_simulations: sims,
            max_rollout_depth: depth,
            seed,
            ..sts2_mcts::MctsConfig::default()
        };
        let root = combat.clone();
        // Root-parallel by default (threads=8): independent trees on root
        // clones, merged root-child counters, argmax-Q best action — same
        // selection rule as the single-threaded path, deterministic in
        // (seed, threads, sims). `threads<=1` keeps the no-thread-pool path.
        let chosen = py.allow_threads(move || {
            if threads <= 1 {
                let mut mcts = sts2_mcts::Mcts::new(root, cfg);
                mcts.search()
            } else {
                sts2_mcts::par_search(root, cfg, threads).best_action
            }
        });
        crate::value_to_py(
            py,
            &sts2_wire::emit::run_action::combat_action_to_run_action_value(&chosen),
        )
        .map(Bound::unbind)
    }

    /// Dump the current act's `ActMap` as a list of point dicts. Used
    /// by R3.2 corpus parity tooling — a fresh `RunManager` already
    /// has the Act-1 map generated (see [`run_manager.rs:373`]'s
    /// `run_state.generate_map()` call). Each entry shape:
    ///
    /// ```python
    /// {
    ///   "col": int, "row": int,
    ///   "point_type": "monster" | "elite" | "boss" | "shop" | ...,
    ///   "children": [(col, row), ...],
    /// }
    /// ```
    ///
    /// Returns `None` if the run has no current act map (which
    /// shouldn't happen for a freshly-constructed `RunManager` but
    /// is possible mid-run between acts). Bead `sts2-rs-5hsqp`.
    fn act_map(&self, py: Python<'_>) -> PyResult<PyObject> {
        act_map_to_py(py, &emit_rm::act_map(&self.inner))
    }

    /// Generate the ActMap for an ARBITRARY 1-based act (1/2/3) on this
    /// run's seed and serialize it in the same flat schema as
    /// [`Self::act_map`], WITHOUT advancing the run. The map graph is a
    /// pure function of `(seed, act)` — C# seeds it `new Rng(seed,
    /// $"act_{act}_map")` (`StandardActMap.CreateFor`), independent of
    /// run progress — so acts 2/3 are fully determined at run start and
    /// need no combat to reach. This is the Rust oracle for
    /// `act23_map_parity.py`, the all-acts analogue of the Act-1-only
    /// `run_setup_parity.py` (which can only read `current_act_map`).
    ///
    /// Mirrors [`sts2_core::runstate::RunState::generate_map`] exactly —
    /// per-act `num_rooms` (15/14/13), the `act_{act}_map` named RNG, the
    /// `modify_generated_map` relic channel, and the A10 second-boss
    /// attach on the final act — but builds the RNG as a LOCAL stream
    /// (never touching `RunRngSet::map_rngs`, which `map_rng()` would
    /// mutate) and returns the map instead of storing it, so it is safe
    /// to call for any act in any order. Returns `None` for an out-of-
    /// range act. Intended for a throwaway `RunManager` used only to dump.
    fn act_map_for(&mut self, py: Python<'_>, act: u8) -> PyResult<PyObject> {
        act_map_to_py(py, &emit_rm::act_map_for(&mut self.inner, act))
    }

    /// Dump the current act's map in the C# `full_map` schema the sts2-pycli
    /// web UI consumes (`web/src/api.ts` `FullMap`, rendered by
    /// `MapView.tsx`). Shape:
    ///
    /// ```python
    /// {
    ///   "rows": [[{ "col": int, "row": int, "type": str,
    ///              "children": [{"col": int, "row": int}, ...],
    ///              "visited": bool, "current": bool }, ...], ...],
    ///   "boss": { "col": int, "row": int, "type": "Boss" } | None,
    ///   "second_boss": { "col": int, "row": int, "type": "Boss",
    ///                    "id": str } | None,
    ///   "current_coord": { "col": int, "row": int } | None,
    /// }
    /// ```
    ///
    /// The `boss` dict intentionally has NO `children` key (the boss is a
    /// terminal node with no forward edges) — downstream code must not
    /// expect one. `second_boss` is the A10 DoubleBoss node's IDENTITY
    /// (it is a real, selectable `rows` entry as well); `None` below A10.
    ///
    /// `rows` is indexed by row (row 0 = entrance, boss excluded — it is
    /// surfaced under `boss`, matching C# `GetFullMapImpl`). `type` is
    /// `PascalCase` to match the UI's `NODE` glyph table. Returns `None` when
    /// no act map is loaded (mid-act transition). Distinct from `act_map()`,
    /// which keeps its flat lowercase shape for corpus parity tooling.
    fn full_map(&self, py: Python<'_>) -> PyResult<PyObject> {
        crate::value_to_py(py, &emit_rm::full_map(&self.inner)).map(Bound::unbind)
    }

    /// Optionality-aware path plan for the current map, for the workbench
    /// overlay (`web/src/components/MapView.tsx`). The run-AI pathing surface
    /// plans the WHOLE route to the boss and replans every floor; this dumps
    /// that plan so the UI can draw it. Shape:
    ///
    /// ```python
    /// {
    ///   "best_col": int,            # optionality first-move column
    ///   "baseline_col": int,        # legacy hard-max first-move column
    ///   "diverged": bool,           # optionality re-routed vs the baseline
    ///   "route": [{"col": int, "row": int}, ...],  # planned route to boss
    ///   "first_col": int | None,    # the seeded first hop, if one was given
    ///   "columns": [{              # one per legal first move, ascending col
    ///       "col": int,
    ///       "score": float,         # optionality-aware column score
    ///       "baseline_score": float,# legacy hard-max column score
    ///       "n_paths": int,         # distinct routes to the boss through it
    ///       "min_elites": int, "max_elites": int,
    ///       "can_skip_elite": bool, # keeps both an elite-free and an
    ///                               # elite-bearing route open
    ///       "is_pick": bool,        # == best_col
    ///   }, ...],
    /// }
    /// ```
    ///
    /// `first_col` seeds the route's FIRST hop instead of letting the planner
    /// choose it (the rest of the route is planned normally from there). The
    /// workbench passes the column the *driving* run policy actually picked, so
    /// the line drawn on the map is the continuation of the move that will
    /// happen — with the PPO brain selected, this surface's own first pick can
    /// differ from the net's, and the map then argued with the policy panel
    /// beside it. An illegal or unknown column is ignored.
    ///
    /// Returns `None` when no act map is loaded or the map has no legal first
    /// move (e.g. mid-act transition). Uses the embedded default
    /// [`sts2_runai::eval::HeuristicV`] weights — the same the deployed
    /// tier-1 policy uses. Read-only; consumes no RNG.
    #[pyo3(signature = (first_col = None))]
    fn path_plan(&self, py: Python<'_>, first_col: Option<i32>) -> PyResult<PyObject> {
        use sts2_runai::eval::{HeuristicV, OptionalityWeights};
        use sts2_runai::policy::surfaces::pathing;
        use sts2_runai::view::VisibleRunView;

        let view = VisibleRunView::from_run_manager(&self.inner);
        if view.map.is_none() {
            return Ok(py.None());
        }
        let v = HeuristicV::default();
        let Some((best_col, opt_cols)) = pathing::scored_first_cols(&view, &v) else {
            return Ok(py.None());
        };
        // Baseline arm: the pre-feature hard-max aggregator (no flexibility
        // valuation) — surfaced so the UI can show what optionality changed.
        let baseline = pathing::scored_first_cols_opt(
            &view,
            &v,
            &std::collections::BTreeMap::new(),
            &OptionalityWeights::hard_max(),
        );
        let baseline_col = baseline.as_ref().map_or(best_col, |(c, _)| *c);
        let baseline_scores: std::collections::BTreeMap<i32, f64> = baseline
            .map(|(_, cols)| cols.into_iter().collect())
            .unwrap_or_default();
        let stats: std::collections::BTreeMap<i32, pathing::ColumnOptionality> =
            pathing::column_optionality(&view)
                .unwrap_or_default()
                .into_iter()
                .collect();

        let out = PyDict::new(py);
        // `best_col` stays THIS surface's own pick even when the route is
        // seeded elsewhere: it is what the columns table is scored against, and
        // the seeded first hop is reported by `route[0]` (plus `first_col`
        // below) so a caller can still see the two disagree.
        out.set_item("best_col", best_col)?;
        out.set_item("first_col", first_col)?;
        out.set_item("baseline_col", baseline_col)?;
        out.set_item("diverged", best_col != baseline_col)?;

        let route = PyList::empty(py);
        for c in pathing::planned_route_from(&view, &v, first_col) {
            let d = PyDict::new(py);
            d.set_item("col", c.col)?;
            d.set_item("row", c.row)?;
            route.append(d)?;
        }
        out.set_item("route", route)?;

        let columns = PyList::empty(py);
        for (col, score) in opt_cols {
            let st = stats.get(&col).copied().unwrap_or_default();
            let cd = PyDict::new(py);
            cd.set_item("col", col)?;
            cd.set_item("score", score)?;
            cd.set_item("baseline_score", baseline_scores.get(&col).copied())?;
            cd.set_item("n_paths", st.n_paths)?;
            cd.set_item("min_elites", st.min_elites)?;
            cd.set_item("max_elites", st.max_elites)?;
            cd.set_item("can_skip_elite", st.can_skip_elite())?;
            cd.set_item("is_pick", col == best_col)?;
            columns.append(cd)?;
        }
        out.set_item("columns", columns)?;
        Ok(out.into_any().unbind())
    }

    /// Infer the per-row column sequence for a scraped `(map_point_type)`
    /// walk through the **current** act map. `scraped_room_types` is a
    /// list of lowercase room-type strings (`"monster"`, `"elite"`,
    /// `"boss"`, `"shop"`, `"rest_site"`, `"treasure"`, `"ancient"`,
    /// `"unknown"`) — one entry per row, length must equal the act map's
    /// `map_length` (i.e. covers rows `1..=map_length` inclusive of the
    /// boss row).
    ///
    /// Returns the `Vec<i32>` column sequence the player visited. Raises
    /// `PyRuntimeError` on any [`sts2_core::InferenceError`] variant
    /// (length mismatch, no-match, unbound map). Ambiguous matches
    /// resolve to the "straightest" path (min sum |Δcol|, lex-smallest
    /// on further tie) per the W2 tie-breaker; callers wanting to
    /// detect ambiguity should compare engine output against the
    /// scraped `visited_cols` if available.
    ///
    /// Bead `sts2-rs-cr5xs` (W8 — R-Act1-Replay corpus harness needs
    /// this to convert scraped `(map_point_type)` sequences into the
    /// `Move{col}` actions the engine dispatches). Backed by
    /// [`sts2_core::infer_visited_cols`] (W2, sts2-rs-ed5nw).
    // `Vec<String>` is required by `pyo3`'s argument-extraction trait
    // bounds — `&[String]` doesn't implement `FromPyObject` at this
    // pyo3 version.
    #[allow(clippy::needless_pass_by_value)]
    fn infer_visited_cols(&self, scraped_room_types: Vec<String>) -> PyResult<Vec<i32>> {
        let Some(act_map) = self.inner.run_state.current_act_map.as_ref() else {
            return Err(PyRuntimeError::new_err(
                "infer_visited_cols: no active act_map (call after \
                 initialize_run or act-entry)",
            ));
        };
        let mut typed: Vec<MapPointType> = Vec::with_capacity(scraped_room_types.len());
        for (i, s) in scraped_room_types.iter().enumerate() {
            let t = match s.as_str() {
                "unassigned" => MapPointType::Unassigned,
                "unknown" => MapPointType::Unknown,
                "monster" => MapPointType::Monster,
                "elite" => MapPointType::Elite,
                "boss" => MapPointType::Boss,
                "shop" => MapPointType::Shop,
                "rest_site" => MapPointType::RestSite,
                "treasure" => MapPointType::Treasure,
                "ancient" => MapPointType::Ancient,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "infer_visited_cols: scraped_room_types[{i}] = {other:?} \
                         is not a known map_point_type"
                    )));
                }
            };
            typed.push(t);
        }
        match sts2_core::infer_visited_cols(act_map, &typed) {
            Ok(r) => Ok(r.visited_cols),
            Err(e) => Err(PyRuntimeError::new_err(format!(
                "infer_visited_cols failed: {e:?}"
            ))),
        }
    }

    fn available_actions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::available_actions(&self.inner))
    }

    fn take_action(&mut self, action: &Bound<'_, PyAny>) -> PyResult<&'static str> {
        let d: Bound<'_, PyDict> = action
            .downcast::<PyDict>()
            .map_err(|_| PyValueError::new_err("take_action expects a dict"))?
            .clone();
        // Explicit-index multi-pick combat-choice resolution. `RunAction` is
        // `Copy`, so it can't carry an arbitrary index list — this action is
        // routed directly to the core `resolve_combat_choice_selection` instead
        // of through `action_from_pydict`. Needed for parity/replay drivers that
        // must reproduce a SPECIFIC C# multi-select (e.g. Dredge picking discard
        // indices `[1, 2, 4]`, not the first 3). `selection` is a list of
        // non-negative ints; an empty list / absent key skips the choice.
        let kind: Option<String> = match d.get_item("action")? {
            Some(v) => Some(v.extract()?),
            None => None,
        };
        if kind.as_deref() == Some("combat_resolve_choice_selection") {
            let selection: smallvec::SmallVec<[u8; 4]> = match d.get_item("selection")? {
                Some(v) if !v.is_none() => v.extract::<Vec<u8>>()?.into_iter().collect(),
                _ => smallvec::SmallVec::new(),
            };
            self.ensure_play_log_flag();
            let r = self.inner.resolve_combat_choice_selection(selection);
            return Ok(result_str(&r));
        }
        let act = action_from_pydict(&d)?;
        self.ensure_play_log_flag();
        let r = self.inner.take_action(act);
        Ok(result_str(&r))
    }

    /// Enable/disable recording of the per-combat card play-log (workbench
    /// event log). Off by default; the workbench turns it on after starting a
    /// run. Idempotent. Display side-channel only — not a parity surface.
    fn set_record_card_plays(&mut self, on: bool) {
        self.record_card_plays = on;
        if let Some(c) = self.inner.combat.as_mut() {
            c.combat_log.record_card_play_log = on;
        }
    }

    /// The current combat's ordered card play-log as a list of dicts:
    /// `{"id": str, "upgraded": bool, "energy_spent": int, "auto_played": bool,
    ///  "target": int | None}`. Empty list outside combat. NOT part of
    /// `state_to_dict` and NOT a parity surface.
    fn card_play_log<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::card_play_log(&self.inner))
    }

    /// Enable/disable recording of the FULL game-style combat log — the port
    /// of the game's own log panel (`sts2_core::event_log`). Off by default;
    /// the workbench turns it on after starting a run. Idempotent. Display
    /// side-channel only — not a parity surface, and never seen by search
    /// (`MctsTree::new` disarms its root clone).
    fn set_record_combat_log(&mut self, on: bool) {
        self.record_combat_log = on;
        if let Some(c) = self.inner.combat.as_mut() {
            c.combat_log.event_log.set_recording(on);
        }
    }

    /// The current combat's ordered event log, oldest first.
    ///
    /// Each row is `{"kind": str, "round": int, "side": "player"|"enemy",
    /// "text": str, "source": {...} | None, ...kind-specific fields}`. `text`
    /// is the C# `CombatHistoryEntry.Description` verbatim (ids, not display
    /// names) — useful for debugging and for diffing against the world-side
    /// `[HISTTRACE]` stream; the workbench renders its own localized line from
    /// the structured fields instead.
    ///
    /// Empty outside combat, and empty unless [`Self::set_record_combat_log`]
    /// was called. NOT part of `state_to_dict` and NOT a parity surface.
    fn combat_log<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        crate::value_to_pylist(py, &emit_rm::combat_log(&self.inner))
    }

    /// Rows the current combat's event log refused after hitting its cap.
    /// Non-zero means [`Self::combat_log`] is a PREFIX of the fight, not the
    /// whole of it — surface it rather than showing a truncated log as
    /// complete.
    fn combat_log_dropped(&self) -> u32 {
        self.inner
            .combat
            .as_ref()
            .map_or(0, |c| c.combat_log.event_log.dropped())
    }

    /// Drive the run with a uniform-random policy over
    /// `available_actions()` until [`Phase::RunOver`] or `max_steps`
    /// is reached. Returns `{"steps": N, "player_won": bool,
    /// "final_phase": str, "final_hp": i32, "final_gold": i32,
    /// "act_index": i32}`. Convenience for benchmarks and smoke
    /// tests — production callers should drive the loop themselves
    /// to record per-step state.
    #[pyo3(signature = (max_steps = 100_000, policy_seed = None))]
    fn random_playout<'py>(
        &mut self,
        py: Python<'py>,
        max_steps: usize,
        policy_seed: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        use rand::seq::SliceRandom;
        use rand::SeedableRng;
        use rand_xoshiro::Xoshiro256PlusPlus;
        let seed_u64 = u64::from(u32::from_ne_bytes(self.seed.to_ne_bytes()));
        let mut rng: Xoshiro256PlusPlus = match policy_seed {
            Some(s) => Xoshiro256PlusPlus::seed_from_u64(s),
            None => Xoshiro256PlusPlus::seed_from_u64(seed_u64 ^ 0xA5A5_A5A5_DEAD_BEEF),
        };
        let mut steps = 0_usize;
        while steps < max_steps && !self.inner.is_over() {
            let actions = self.inner.get_available_actions();
            if actions.is_empty() {
                return Err(PyRuntimeError::new_err(format!(
                    "random_playout stalled at phase={} step={steps} — \
                     get_available_actions() returned empty",
                    phase_str(self.inner.phase())
                )));
            }
            let act = *actions.choose(&mut rng).unwrap();
            let r = self.inner.take_action(act);
            if matches!(r, ActionResult::NotImplemented) {
                return Err(PyRuntimeError::new_err(format!(
                    "random_playout hit NotImplemented at phase={} action={:?}",
                    phase_str(self.inner.phase()),
                    act
                )));
            }
            steps += 1;
        }
        let d = PyDict::new(py);
        d.set_item("steps", steps)?;
        d.set_item("player_won", self.inner.run_state.player_won)?;
        d.set_item("final_phase", phase_str(self.inner.phase()))?;
        d.set_item("final_hp", self.inner.run_state.current_hp)?;
        d.set_item("final_gold", self.inner.run_state.gold)?;
        d.set_item("act_index", self.inner.run_state.act_index)?;
        d.set_item("terminated", self.inner.is_over())?;
        Ok(d)
    }

    /// Deep-clone the whole run (engine state + RNG cursors + live combat).
    /// The inner `RunManager` derives `Clone` and holds no `Arc`/`Rc`
    /// aliases, so a shallow `clone()` is observationally a deep clone —
    /// the copy advances independently of the original. Used by the
    /// workbench card-pick advisor to fork the run at a decision point and
    /// play each candidate out in isolation without disturbing the live run.
    #[pyo3(name = "clone")]
    fn py_clone(&self) -> Self {
        self.clone()
    }

    /// Support `copy.copy(rm)`.
    fn __copy__(&self) -> Self {
        self.clone()
    }

    /// Support `copy.deepcopy(rm, memo)` (see [`Self::py_clone`]).
    #[pyo3(signature = (_memo))]
    fn __deepcopy__(&self, _memo: &Bound<'_, PyAny>) -> Self {
        self.clone()
    }

    /// Re-roll the room contents the player cannot see yet (the unfought
    /// tail of this act's encounter queues, the unvisited event order, later
    /// acts whole). Call after `reseed_run`: it follows the reseeded
    /// `up_front` stream. Research tool for honest rollouts; not C# behaviour.
    fn redeal_hidden_rooms(&mut self) {
        self.inner.run_state.redeal_hidden_rooms();
    }

    /// Re-seed the run-level RNG set in place, replacing every sub-stream
    /// cursor with a fresh draw from `seed`. The act map and current state
    /// (deck / HP / relics / phase) are left untouched — only *future* rolls
    /// (combat shuffles, monster AI, reward/event/shop generation) change.
    ///
    /// This is the Monte-Carlo lever the card-pick advisor pulls between
    /// rollouts: clone the run, reseed, then play the rest of the act out, so
    /// each rollout samples a different plausible future from the same
    /// decision point. Mirrors the in-test `run_state.rng = RunRngSet::new(s)`
    /// idiom (a documented, safe whole-set swap), but derives the streams in
    /// the run's own game build's arithmetic (`RunRngSet::new_for`), so a
    /// v0.111.0 rollout samples v0.111.0-shaped futures. On v0.107.1 this is
    /// exactly `RunRngSet::new(seed)`.
    fn reseed_run(&mut self, seed: i32) {
        self.inner.run_state.rng =
            sts2_core::RunRngSet::new_for(self.inner.game_version, u64::from(seed as u32));
    }

    fn __repr__(&self) -> String {
        format!(
            "RunManager(seed={}, character={}, phase={}, hp={}/{}, gold={}, act={})",
            self.seed,
            character_str(self.inner.character_id),
            phase_str(self.inner.phase()),
            self.inner.run_state.current_hp,
            self.inner.run_state.max_hp,
            self.inner.run_state.gold,
            self.inner.run_state.act_index,
        )
    }
}

#[cfg(test)]
mod reseed_tests {
    use super::*;
    use sts2_content::run_callbacks::new_run_manager_for_character;
    use sts2_core::potions::CharacterId;
    use sts2_core::{GameVersion, RunRngSet};

    fn rm_on(version: GameVersion) -> PyRunManager {
        PyRunManager {
            inner: new_run_manager_for_character(7, CharacterId::Ironclad)
                .with_game_version(version)
                .with_run_seed(7),
            seed: 7,
            record_card_plays: false,
            record_combat_log: false,
        }
    }

    /// `debug_set_loadout` builds each deck card for the run's build: Outbreak
    /// is a Power on v0.107.1 and a Skill on v0.111.0 (Outbreak.cs:23), and
    /// WarPaint's Skill filter keys on it (loadout Silent v0.111.0 2028).
    #[test]
    fn debug_set_loadout_builds_cards_for_the_run_game_version() {
        sts2_content::cards::dispatch::ensure_installed();
        sts2_content::relics::dispatch::ensure_installed();
        for (version, ty) in [
            (GameVersion::V0_107_1, sts2_core::cards::CardType::Power),
            (GameVersion::V0_111_0, sts2_core::cards::CardType::Skill),
        ] {
            let mut rm = rm_on(version);
            rm.debug_set_loadout(Some(vec!["OUTBREAK_CARD".to_owned()]), None)
                .expect("loadout");
            let deck = &rm.inner.run_state.master_deck;
            assert_eq!(deck.len(), 1, "{version:?}");
            assert_eq!(deck[0].card_type, ty, "{version:?}");
        }
    }

    /// `reseed_run` rebuilds the streams in the run's own build arithmetic:
    /// unchanged (`RunRngSet::new`) on v0.107.1, `new_for(V0_111_0, ..)` on
    /// v0.111.0, which is a different stream set for the same seed.
    #[test]
    fn reseed_run_follows_the_run_game_version() {
        let mut old = rm_on(GameVersion::V0_107_1);
        old.reseed_run(12_345);
        assert_eq!(old.inner.run_state.rng, RunRngSet::new(12_345));

        let mut new = rm_on(GameVersion::V0_111_0);
        new.reseed_run(12_345);
        assert_eq!(
            new.inner.run_state.rng,
            RunRngSet::new_for(GameVersion::V0_111_0, 12_345)
        );
        assert_ne!(new.inner.run_state.rng, RunRngSet::new(12_345));

        // A negative i32 seed keeps its u32 bit pattern, as `new` does.
        let mut neg = rm_on(GameVersion::V0_107_1);
        neg.reseed_run(-3);
        assert_eq!(neg.inner.run_state.rng, RunRngSet::new(-3));
    }
}
