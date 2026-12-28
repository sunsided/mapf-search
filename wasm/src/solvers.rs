//! One JavaScript function per solver.

use js_sys::Function;
use mapf_search::{CbsConfig, Instance, LacamStarConfig, MapfResult, Objective};
use serde::de::DeserializeOwned;
use wasm_bindgen::prelude::*;

use crate::bridge::{budget, error, expansion_limits, read, read_options, write};
use crate::costs::CostTable;
use crate::graph::AnyGraph;
use crate::input::{InstanceInput, TaskInstanceInput, UaInstanceInput};
use crate::options::{
    AdppOptions, CbsOptions, EcbsOptions, GbLacamOptions, LimitOptions, Lns2Options, MStarOptions,
    MoCbsOptions, NoOptions, ObjectiveOptions, RendezvousOptions, SeedOptions, TurnOptions,
    WhcaOptions,
};
use crate::output;

/// Reads the arguments of a solver.
fn arguments<T: DeserializeOwned>(
    instance: &JsValue,
    options: &JsValue,
) -> Result<(Instance<AnyGraph>, LimitOptions, T), JsValue> {
    let (limits, settings) = read_options(options)?;

    Ok((read_instance(instance)?, limits, settings))
}

/// Reads an instance with one goal per agent.
fn read_instance(instance: &JsValue) -> Result<Instance<AnyGraph>, JsValue> {
    read::<InstanceInput>("instance", instance)?
        .check()
        .map_err(|message| invalid_instance(&message))
}

/// The error for an instance that breaks a rule.
fn invalid_instance(message: &str) -> JsValue {
    error(&format!("invalid instance: {message}"))
}

/// Writes the result of a solver.
fn finish(result: &MapfResult) -> Result<JsValue, JsValue> {
    write(&output::mapf(result).map_err(|message| error(&message))?)
}

/// See [`mapf_search::cbs_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn cbs(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<CbsOptions>(instance, options)?;

    finish(&mapf_search::cbs_with(
        &instance,
        options.into(),
        budget(limits),
    ))
}

/// See [`mapf_search::cbs_star_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = cbsStar, skip_typescript)]
pub fn cbs_star(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<CbsOptions>(instance, options)?;

    finish(&mapf_search::cbs_star_with(
        &instance,
        options.into(),
        budget(limits),
    ))
}

/// See [`mapf_search::cbs_id`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = cbsId, skip_typescript)]
pub fn cbs_id(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<CbsOptions>(instance, options)?;

    finish(&mapf_search::cbs_id(
        &instance,
        options.into(),
        expansion_limits(limits)?,
    ))
}

/// See [`mapf_search::cbs_ta_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = cbsTa, skip_typescript)]
pub fn cbs_ta(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (limits, options) = read_options::<CbsOptions>(options)?;
    let instance = read::<TaskInstanceInput>("instance", instance)?
        .check()
        .map_err(|message| invalid_instance(&message))?;

    finish(&mapf_search::cbs_ta_with(
        &instance,
        options.into(),
        budget(limits),
    ))
}

/// See [`mapf_search::focbs_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn focbs(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (limits, options) = read_options::<CbsOptions>(options)?;
    let config = CbsConfig::from(options);
    if config.objective != Objective::SumOfCosts {
        return Err(error("focbs only supports the objective sumOfCosts"));
    }

    let instance = read::<UaInstanceInput>("instance", instance)?
        .check()
        .map_err(|message| invalid_instance(&message))?;

    write(&output::unassigned(&mapf_search::focbs_with(
        &instance,
        config,
        budget(limits),
    )))
}

/// See [`mapf_search::ecbs`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn ecbs(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<EcbsOptions>(instance, options)?;
    let weight = options.weight().map_err(|message| error(&message))?;

    finish(&mapf_search::ecbs(
        &instance,
        options.objective(),
        weight,
        budget(limits),
    ))
}

/// See [`mapf_search::icts`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn icts(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<ObjectiveOptions>(instance, options)?;

    finish(&mapf_search::icts(
        &instance,
        options.objective(),
        budget(limits),
    ))
}

/// See [`mapf_search::epea`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn epea(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<ObjectiveOptions>(instance, options)?;

    finish(&mapf_search::epea(
        &instance,
        options.objective(),
        budget(limits),
    ))
}

/// See [`mapf_search::mstar_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn mstar(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<MStarOptions>(instance, options)?;

    finish(&mapf_search::mstar_with(
        &instance,
        options.into(),
        budget(limits),
    ))
}

/// See [`mapf_search::pbs`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn pbs(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<ObjectiveOptions>(instance, options)?;

    finish(&mapf_search::pbs(
        &instance,
        options.objective(),
        budget(limits),
    ))
}

/// See [`mapf_search::pbs_lazy`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = pbsLazy, skip_typescript)]
pub fn pbs_lazy(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, _) = arguments::<NoOptions>(instance, options)?;

    finish(&mapf_search::pbs_lazy(&instance, budget(limits)))
}

/// See [`mapf_search::pibt`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn pibt(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, _) = arguments::<NoOptions>(instance, options)?;

    finish(&mapf_search::pibt(&instance, budget(limits)))
}

/// See [`mapf_search::pibt_turns`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = pibtTurns, skip_typescript)]
pub fn pibt_turns(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<TurnOptions>(instance, options)?;
    check_headings(&instance, &options.headings).map_err(|message| error(&message))?;
    let result =
        mapf_search::pibt_turns(&instance, &options.headings, options.seed, budget(limits));

    write(&output::turns(&result).map_err(|message| error(&message))?)
}

/// Checks that the graph has headings and that every agent has one of them.
fn check_headings(instance: &Instance<AnyGraph>, headings: &[usize]) -> Result<(), String> {
    use mapf_search::OrientedGraph;

    if matches!(instance.graph(), AnyGraph::Edges(_)) {
        return Err("pibtTurns needs a graph of type grid or oriented".into());
    }

    let (agents, count) = (instance.agents().len(), instance.graph().heading_count());
    if headings.len() != agents {
        return Err(format!(
            "option headings has {} entries for {agents} agents",
            headings.len()
        ));
    }

    match headings.iter().find(|&&heading| heading >= count) {
        Some(heading) => Err(format!(
            "option headings names heading {heading} outside 0..{count}"
        )),
        None => Ok(()),
    }
}

/// See [`mapf_search::lacam`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn lacam(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, _) = arguments::<NoOptions>(instance, options)?;

    finish(&mapf_search::lacam(&instance, budget(limits)))
}

/// See [`mapf_search::lacam_star_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = lacamStar, skip_typescript)]
pub fn lacam_star(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, SeedOptions { seed }) = arguments(instance, options)?;

    finish(&mapf_search::lacam_star_with(
        &instance,
        LacamStarConfig { seed },
        budget(limits),
    ))
}

/// See [`mapf_search::gb_lacam_with`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = gbLacam, skip_typescript)]
pub fn gb_lacam(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<GbLacamOptions>(instance, options)?;

    finish(&mapf_search::gb_lacam_with(
        &instance,
        options.config(),
        budget(limits),
    ))
}

/// See [`mapf_search::lns2`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn lns2(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<Lns2Options>(instance, options)?;
    let config = options.config().map_err(|message| error(&message))?;

    finish(&mapf_search::lns2(&instance, config, budget(limits)))
}

/// See [`mapf_search::ca_star`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = caStar, skip_typescript)]
pub fn ca_star(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, _) = arguments::<NoOptions>(instance, options)?;

    finish(&mapf_search::ca_star(&instance, budget(limits)))
}

/// See [`mapf_search::whca_star`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = whcaStar, skip_typescript)]
pub fn whca_star(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<WhcaOptions>(instance, options)?;
    let config = options.config().map_err(|message| error(&message))?;

    finish(&mapf_search::whca_star(&instance, config, budget(limits)))
}

/// See [`mapf_search::adpp`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn adpp(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<AdppOptions>(instance, options)?;
    let config = options.config().map_err(|message| error(&message))?;

    finish(&mapf_search::adpp(&instance, config, budget(limits)))
}

/// See [`mapf_search::rendezvous`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(skip_typescript)]
pub fn rendezvous(instance: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    use mapf_search::Graph;

    let (instance, limits, options) = arguments::<RendezvousOptions>(instance, options)?;
    let comm = AnyGraph::try_from(options.comm)
        .map_err(|message| error(&format!("invalid option comm: {message}")))?;
    if options.interval == 0 {
        return Err(error("option interval must be at least 1"));
    }

    let (found, expected) = (comm.vertex_count(), instance.graph().vertex_count());
    if found != expected {
        return Err(error(&format!(
            "option comm has {found} vertices, the instance's graph has {expected}"
        )));
    }

    finish(&mapf_search::rendezvous(
        &instance,
        &comm,
        options.interval,
        budget(limits),
    ))
}

/// See [`mapf_search::mo_cbs_with`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what `costs` throws.
#[wasm_bindgen(js_name = moCbs, skip_typescript)]
pub fn mo_cbs(instance: &JsValue, costs: &JsValue, options: &JsValue) -> Result<JsValue, JsValue> {
    multi_objective(instance, costs, options, false)
}

/// See [`mapf_search::mo_cbs_per_agent`].
///
/// # Errors
///
/// Throws if an argument is invalid, and what `costs` throws.
#[wasm_bindgen(js_name = moCbsPerAgent, skip_typescript)]
pub fn mo_cbs_per_agent(
    instance: &JsValue,
    costs: &JsValue,
    options: &JsValue,
) -> Result<JsValue, JsValue> {
    multi_objective(instance, costs, options, true)
}

/// [`mo_cbs`], or [`mo_cbs_per_agent`] if `per_agent`.
fn multi_objective(
    instance: &JsValue,
    costs: &JsValue,
    options: &JsValue,
    per_agent: bool,
) -> Result<JsValue, JsValue> {
    let (instance, limits, options) = arguments::<MoCbsOptions>(instance, options)?;
    let costs: &Function = costs
        .dyn_ref()
        .ok_or_else(|| error("costs must be a function"))?;
    let budget = budget(limits);
    let front = CostTable::new(&instance, costs, per_agent)?
        .solve(&instance, options.into(), budget)
        .map_err(|message| error(&message))?;

    write(&front)
}
