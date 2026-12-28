//! The options of the solvers: one flat JavaScript object with the limits and the solver's
//! own settings. Unknown names are errors, so that a typo does not go unnoticed.

use mapf_search::{
    AdppConfig, CbsConfig, CbsHeuristic, GbLacamConfig, Lns2Config, LowLevel, MStarConfig,
    MoCbsConfig, Objective, Splitting, TargetRule, Weight, WhcaConfig,
};
use serde::Deserialize;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

use crate::graph::GraphInput;

/// When a solver stops without an answer.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LimitOptions {
    /// The most expansions, as counted in the result's `stats.expanded`.
    pub max_expansions: Option<u64>,
    /// The longest time in milliseconds.
    pub timeout_ms: Option<f64>,
}

/// Splits `options` into the limits and the settings `T` of one solver.
///
/// # Errors
///
/// Returns a message for an unknown option or a value that does not fit.
pub fn parse<T: DeserializeOwned>(
    mut options: Map<String, Value>,
) -> Result<(LimitOptions, T), String> {
    let limits = LimitOptions {
        max_expansions: take(&mut options, "maxExpansions")?,
        timeout_ms: take(&mut options, "timeoutMs")?,
    };
    if limits.timeout_ms.is_some_and(|ms| ms < 0.0) {
        return Err("option timeoutMs must not be negative".into());
    }

    let settings = serde_json::from_value(Value::Object(options))
        .map_err(|error| format!("invalid options: {error}"))?;

    Ok((limits, settings))
}

/// Takes the option `name`, if it is there. `null` is an error: `NaN` and `Infinity` arrive
/// as `null`, and a limit that is not a number must not mean "no limit".
fn take<T: DeserializeOwned>(
    options: &mut Map<String, Value>,
    name: &str,
) -> Result<Option<T>, String> {
    options
        .remove(name)
        .map(|value| serde_json::from_value(value).map_err(|e| format!("option {name}: {e}")))
        .transpose()
}

/// [`Objective`] for serde.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum ObjectiveOption {
    /// The sum of the agents' arrival times.
    #[default]
    SumOfCosts,
    /// The last arrival time.
    Makespan,
}

impl From<ObjectiveOption> for Objective {
    fn from(option: ObjectiveOption) -> Self {
        match option {
            ObjectiveOption::SumOfCosts => Self::SumOfCosts,
            ObjectiveOption::Makespan => Self::Makespan,
        }
    }
}

/// No settings but the limits.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoOptions {}

/// Only an objective.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ObjectiveOptions {
    /// What the search minimizes.
    #[serde(default)]
    objective: ObjectiveOption,
}

impl ObjectiveOptions {
    /// What the search minimizes.
    #[must_use]
    pub fn objective(self) -> Objective {
        self.objective.into()
    }
}

/// Only a seed.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedOptions {
    /// The seed of every random choice.
    #[serde(default)]
    pub seed: u64,
}

/// The base of a configuration with many switches.
#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
enum Preset {
    /// The algorithm without improvements.
    Plain,
    /// The recommended improvements.
    #[default]
    Improved,
}

/// [`Splitting`] for serde.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum SplittingOption {
    /// [`Splitting::Standard`].
    Standard,
    /// [`Splitting::Disjoint`].
    Disjoint,
}

impl From<SplittingOption> for Splitting {
    fn from(option: SplittingOption) -> Self {
        match option {
            SplittingOption::Standard => Self::Standard,
            SplittingOption::Disjoint => Self::Disjoint,
        }
    }
}

/// [`CbsHeuristic`] for serde.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum HeuristicOption {
    /// [`CbsHeuristic::None`].
    None,
    /// [`CbsHeuristic::Cg`].
    Cg,
    /// [`CbsHeuristic::Dg`].
    Dg,
    /// [`CbsHeuristic::Wdg`].
    Wdg,
}

impl From<HeuristicOption> for CbsHeuristic {
    fn from(option: HeuristicOption) -> Self {
        match option {
            HeuristicOption::None => Self::None,
            HeuristicOption::Cg => Self::Cg,
            HeuristicOption::Dg => Self::Dg,
            HeuristicOption::Wdg => Self::Wdg,
        }
    }
}

/// The settings of the CBS family: a preset and what differs from it.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct CbsOptions {
    /// The configuration to start from.
    #[serde(default)]
    preset: Preset,
    /// See [`CbsConfig::objective`].
    #[serde(default)]
    objective: ObjectiveOption,
    /// See [`CbsConfig::prioritize_conflicts`].
    prioritize_conflicts: Option<bool>,
    /// See [`CbsConfig::bypass`].
    bypass: Option<bool>,
    /// See [`CbsConfig::splitting`].
    splitting: Option<SplittingOption>,
    /// See [`CbsConfig::heuristic`].
    heuristic: Option<HeuristicOption>,
    /// See [`CbsConfig::conflict_avoidance`].
    conflict_avoidance: Option<bool>,
}

impl From<CbsOptions> for CbsConfig {
    fn from(options: CbsOptions) -> Self {
        let objective = options.objective.into();
        let base = match options.preset {
            Preset::Plain => Self::plain(objective),
            Preset::Improved => Self::improved(objective),
        };

        Self {
            objective,
            prioritize_conflicts: options
                .prioritize_conflicts
                .unwrap_or(base.prioritize_conflicts),
            bypass: options.bypass.unwrap_or(base.bypass),
            splitting: options.splitting.map_or(base.splitting, Into::into),
            heuristic: options.heuristic.map_or(base.heuristic, Into::into),
            conflict_avoidance: options
                .conflict_avoidance
                .unwrap_or(base.conflict_avoidance),
        }
    }
}

/// The settings of ECBS.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EcbsOptions {
    /// What the search minimizes.
    #[serde(default)]
    objective: ObjectiveOption,
    /// How much worse than optimal the plan may be, as a factor.
    weight: f64,
}

impl EcbsOptions {
    /// What the search minimizes.
    #[must_use]
    pub fn objective(self) -> Objective {
        self.objective.into()
    }

    /// The weight, rounded down to thousandths so that the plan keeps the bound asked for.
    ///
    /// # Errors
    ///
    /// Returns a message if the weight is not in `1..=1000`.
    pub fn weight(self) -> Result<Weight, String> {
        if !(1.0..=1000.0).contains(&self.weight) {
            return Err("option weight must be between 1 and 1000".into());
        }

        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "1000 <= x <= 1000000, checked above; rounds down on purpose"
        )]
        let thousandths = (self.weight * 1000.0) as u32;

        Ok(Weight::new(thousandths, 1000))
    }
}

/// The settings of M*.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MStarOptions {
    /// See [`MStarConfig::objective`].
    #[serde(default)]
    objective: ObjectiveOption,
    /// See [`MStarConfig::recursive`].
    recursive: Option<bool>,
    /// See [`MStarConfig::operator_decomposition`].
    operator_decomposition: Option<bool>,
}

impl From<MStarOptions> for MStarConfig {
    fn from(options: MStarOptions) -> Self {
        let base = Self::od_recursive(options.objective.into());

        Self {
            objective: base.objective,
            recursive: options.recursive.unwrap_or(base.recursive),
            operator_decomposition: options
                .operator_decomposition
                .unwrap_or(base.operator_decomposition),
        }
    }
}

/// The settings of WHCA*.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WhcaOptions {
    /// See [`WhcaConfig::window`].
    window: Option<u32>,
    /// See [`WhcaConfig::step`].
    step: Option<u32>,
}

impl WhcaOptions {
    /// The configuration.
    ///
    /// # Errors
    ///
    /// Returns a message if the step is 0 or longer than the window.
    pub fn config(self) -> Result<WhcaConfig, String> {
        let base = WhcaConfig::default();
        let config = WhcaConfig {
            window: self.window.unwrap_or(base.window),
            step: self.step.unwrap_or(base.step),
        };
        if config.step == 0 || config.step > config.window {
            return Err(format!(
                "option step must be between 1 and the window, {}",
                config.window
            ));
        }

        Ok(config)
    }
}

/// The settings of ADPP.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AdppOptions {
    /// See [`AdppConfig::max_delay`].
    max_delay: Option<u32>,
    /// See [`AdppConfig::seed`].
    #[serde(default)]
    seed: u64,
}

impl AdppOptions {
    /// The configuration.
    ///
    /// # Errors
    ///
    /// Returns a message if the longest delay is 0.
    pub fn config(self) -> Result<AdppConfig, String> {
        let max_delay = self.max_delay.unwrap_or(AdppConfig::default().max_delay);
        if max_delay == 0 {
            return Err("option maxDelay must be at least 1".into());
        }

        Ok(AdppConfig {
            max_delay,
            seed: self.seed,
        })
    }
}

/// [`TargetRule`] for serde.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum TargetRuleOption {
    /// [`TargetRule::Random`].
    Random,
    /// [`TargetRule::Corridor`].
    Corridor,
}

impl From<TargetRuleOption> for TargetRule {
    fn from(option: TargetRuleOption) -> Self {
        match option {
            TargetRuleOption::Random => Self::Random,
            TargetRuleOption::Corridor => Self::Corridor,
        }
    }
}

/// The settings of Goal-Branching `LaCAM`. A missing one has its default.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GbLacamOptions {
    /// See [`GbLacamConfig::seed`].
    #[serde(default)]
    seed: u64,
    /// See [`GbLacamConfig::rule`].
    rule: Option<TargetRuleOption>,
    /// See [`GbLacamConfig::first_plan`].
    first_plan: Option<bool>,
    /// See [`GbLacamConfig::stall_after`].
    stall_after: Option<u64>,
    /// See [`GbLacamConfig::hold_limit`].
    hold_limit: Option<u32>,
    /// See [`GbLacamConfig::blockers`].
    blockers: Option<usize>,
    /// See [`GbLacamConfig::targets`].
    targets: Option<usize>,
    /// See [`GbLacamConfig::samples`].
    samples: Option<usize>,
    /// See [`GbLacamConfig::hindrance`].
    hindrance: Option<bool>,
}

impl GbLacamOptions {
    /// The configuration.
    #[must_use]
    pub fn config(self) -> GbLacamConfig {
        let default = GbLacamConfig::default();

        GbLacamConfig {
            seed: self.seed,
            rule: self.rule.map_or(default.rule, TargetRule::from),
            first_plan: self.first_plan.unwrap_or(default.first_plan),
            stall_after: self.stall_after.unwrap_or(default.stall_after),
            hold_limit: self.hold_limit.unwrap_or(default.hold_limit),
            blockers: self.blockers.unwrap_or(default.blockers),
            targets: self.targets.unwrap_or(default.targets),
            samples: self.samples.unwrap_or(default.samples),
            hindrance: self.hindrance.unwrap_or(default.hindrance),
        }
    }
}

/// The settings of MAPF-LNS2.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Lns2Options {
    /// See [`Lns2Config::neighborhood_size`].
    neighborhood_size: Option<usize>,
    /// See [`Lns2Config::seed`].
    #[serde(default)]
    seed: u64,
}

impl Lns2Options {
    /// The configuration.
    ///
    /// # Errors
    ///
    /// Returns a message if a neighborhood has no agent.
    pub fn config(self) -> Result<Lns2Config, String> {
        let neighborhood_size = self
            .neighborhood_size
            .unwrap_or(Lns2Config::default().neighborhood_size);
        if neighborhood_size == 0 {
            return Err("option neighborhoodSize must be at least 1".into());
        }

        Ok(Lns2Config {
            neighborhood_size,
            seed: self.seed,
        })
    }
}

/// The settings of the rendezvous solver.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RendezvousOptions {
    /// Which vertices can communicate: a graph over the vertices of the instance.
    pub comm: GraphInput,
    /// How many steps may pass between two meetings.
    pub interval: u32,
}

/// The settings of PIBT with turns.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TurnOptions {
    /// The heading each agent starts with.
    pub headings: Vec<usize>,
    /// The seed of every random choice.
    #[serde(default)]
    pub seed: u64,
}

/// [`LowLevel`] for serde.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
enum LowLevelOption {
    /// [`LowLevel::Auto`].
    Auto,
    /// [`LowLevel::NamoaDr`].
    NamoaDr,
}

impl From<LowLevelOption> for LowLevel {
    fn from(option: LowLevelOption) -> Self {
        match option {
            LowLevelOption::Auto => Self::Auto,
            LowLevelOption::NamoaDr => Self::NamoaDr,
        }
    }
}

/// The settings of multi-objective CBS: a preset and what differs from it.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MoCbsOptions {
    /// The configuration to start from.
    #[serde(default)]
    preset: Preset,
    /// See [`MoCbsConfig::tree_by_tree`].
    tree_by_tree: Option<bool>,
    /// See [`MoCbsConfig::low_level`].
    low_level: Option<LowLevelOption>,
    /// See [`MoCbsConfig::feasibility_check`].
    feasibility_check: Option<bool>,
    /// See [`MoCbsConfig::prioritize_conflicts`].
    prioritize_conflicts: Option<bool>,
    /// See [`MoCbsConfig::bypass`].
    bypass: Option<bool>,
    /// See [`MoCbsConfig::splitting`].
    splitting: Option<SplittingOption>,
}

impl From<MoCbsOptions> for MoCbsConfig {
    fn from(options: MoCbsOptions) -> Self {
        let base = match options.preset {
            Preset::Plain => Self::plain(),
            Preset::Improved => Self::improved(),
        };

        Self {
            tree_by_tree: options.tree_by_tree.unwrap_or(base.tree_by_tree),
            low_level: options.low_level.map_or(base.low_level, Into::into),
            feasibility_check: options.feasibility_check.unwrap_or(base.feasibility_check),
            prioritize_conflicts: options
                .prioritize_conflicts
                .unwrap_or(base.prioritize_conflicts),
            bypass: options.bypass.unwrap_or(base.bypass),
            splitting: options.splitting.map_or(base.splitting, Into::into),
        }
    }
}
