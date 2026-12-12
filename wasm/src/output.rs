//! The JSON forms of the results.

use mapf_search::{
    Conflict, MapfResult, Outcome, ParetoOutcome, ParetoResult, ScenarioEntry, Solution, Stats,
    TurnResult, UaOutcome, UaResult,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The counters of a search.
fn stats(stats: Stats) -> Value {
    json!({
        "expanded": stats.expanded,
        "generated": stats.generated,
        "reopened": stats.reopened,
        "evaluations": stats.evaluations,
    })
}

/// A plan with its costs.
fn solution(solution: &Solution) -> Value {
    json!({
        "paths": solution.paths,
        "sumOfCosts": solution.sum_of_costs,
        "makespan": solution.makespan,
    })
}

/// How a run ended, with the plan only if there is one.
///
/// # Errors
///
/// Returns a message for an outcome that this version of the bindings does not know.
pub fn mapf(result: &MapfResult) -> Result<Value, String> {
    let status = match &result.outcome {
        Outcome::Solved(_) => "solved",
        Outcome::Feasible(_) => "feasible",
        Outcome::Unsolvable => "unsolvable",
        Outcome::LimitReached => "limitReached",
        Outcome::Exhausted => "exhausted",
        other => return Err(format!("unknown outcome {other:?}")),
    };
    let mut output = json!({ "status": status, "stats": stats(result.stats) });
    if let Some(plan) = result.solution() {
        output["solution"] = solution(plan);
    }

    Ok(output)
}

/// [`mapf`], and the headings of each agent if there is a plan.
///
/// # Errors
///
/// See [`mapf`].
pub fn turns(result: &TurnResult) -> Result<Value, String> {
    let mut output = mapf(&result.result)?;
    if result.result.solution().is_some() {
        output["headings"] = json!(result.headings);
    }

    Ok(output)
}

/// The result of FOCBS, with the plan only if there is one.
#[must_use]
pub fn unassigned(result: &UaResult) -> Value {
    let status = match &result.outcome {
        UaOutcome::Solved(_) => "solved",
        UaOutcome::Unsolvable => "unsolvable",
        UaOutcome::LimitReached => "limitReached",
    };
    let mut output = json!({ "status": status, "stats": stats(result.stats) });
    if let Some(plan) = result.solution() {
        output["solution"] = json!({
            "assigned": solution(&plan.assigned),
            "unassigned": plan.unassigned,
            "unassignedMoves": plan.unassigned_moves,
        });
    }

    output
}

/// The Pareto front of a multi-objective run.
#[must_use]
pub fn pareto<const N: usize>(result: &ParetoResult<N>) -> Value {
    let status = match result.outcome {
        ParetoOutcome::Complete => "complete",
        ParetoOutcome::Unsolvable => "unsolvable",
        ParetoOutcome::LimitReached => "limitReached",
    };
    let front: Vec<Value> = result
        .front
        .iter()
        .map(|plan| json!({ "paths": plan.paths, "cost": plan.cost.as_slice() }))
        .collect();

    json!({ "status": status, "front": front, "stats": stats(result.stats) })
}

/// A collision of two agents.
#[must_use]
pub fn conflict(conflict: &Conflict) -> Value {
    match *conflict {
        Conflict::Vertex {
            agents,
            vertex,
            time,
        } => json!({ "type": "vertex", "agents": agents, "vertex": vertex, "time": time }),
        Conflict::Edge {
            agents,
            from,
            to,
            time,
        } => json!({ "type": "edge", "agents": agents, "from": from, "to": to, "time": time }),
    }
}

/// [`ScenarioEntry`] for serde.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(
    remote = "ScenarioEntry",
    rename_all = "camelCase",
    deny_unknown_fields
)]
struct ScenarioEntryDef {
    /// See [`ScenarioEntry::bucket`].
    bucket: u32,
    /// See [`ScenarioEntry::map`].
    map: String,
    /// See [`ScenarioEntry::map_width`].
    map_width: usize,
    /// See [`ScenarioEntry::map_height`].
    map_height: usize,
    /// See [`ScenarioEntry::start`].
    start: (usize, usize),
    /// See [`ScenarioEntry::goal`].
    goal: (usize, usize),
    /// See [`ScenarioEntry::optimal_length`].
    optimal_length: f64,
}

/// A [`ScenarioEntry`] in its JSON form.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioEntryJson(#[serde(with = "ScenarioEntryDef")] pub ScenarioEntry);
