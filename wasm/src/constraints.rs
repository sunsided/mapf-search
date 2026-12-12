//! The single-agent search under constraints.

use mapf_search::{Constraint, Graph};
use wasm_bindgen::prelude::*;

use crate::bridge::{error, read, write};
use crate::graph::{AnyGraph, GraphInput};
use crate::input::{AgentInput, ConstraintJson, check_paths};

/// See [`mapf_search::ConstraintSet`].
#[wasm_bindgen(skip_typescript)]
#[derive(Debug, Clone, Default)]
pub struct ConstraintSet(mapf_search::ConstraintSet);

#[wasm_bindgen]
impl ConstraintSet {
    /// See [`mapf_search::ConstraintSet::new`].
    #[wasm_bindgen(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// See [`mapf_search::ConstraintSet::for_agent`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(js_name = forAgent)]
    pub fn for_agent(agent: &JsValue, constraints: &JsValue) -> Result<Self, JsValue> {
        let constraints: Vec<Constraint> = read::<Vec<ConstraintJson>>("constraints", constraints)?
            .into_iter()
            .map(|ConstraintJson(constraint)| constraint)
            .collect();

        Ok(Self(mapf_search::ConstraintSet::for_agent(
            read("agent", agent)?,
            &constraints,
        )))
    }

    /// See [`mapf_search::ConstraintSet::insert`].
    ///
    /// # Errors
    ///
    /// Throws if `constraint` is invalid.
    pub fn insert(&mut self, constraint: &JsValue) -> Result<(), JsValue> {
        let ConstraintJson(constraint) = read("constraint", constraint)?;
        self.0.insert(&constraint);

        Ok(())
    }

    /// See [`mapf_search::ConstraintSet::block_from`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(js_name = blockFrom)]
    pub fn block_from(&mut self, vertex: &JsValue, time: &JsValue) -> Result<(), JsValue> {
        self.0
            .block_from(read("vertex", vertex)?, read("time", time)?);

        Ok(())
    }

    /// See [`mapf_search::ConstraintSet::allows`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    pub fn allows(&self, from: &JsValue, to: &JsValue, time: &JsValue) -> Result<bool, JsValue> {
        Ok(self
            .0
            .allows(read("from", from)?, read("to", to)?, read("time", time)?))
    }

    /// See [`mapf_search::ConstraintSet::allows_vertex`].
    ///
    /// # Errors
    ///
    /// Throws if an argument is invalid.
    #[wasm_bindgen(js_name = allowsVertex)]
    pub fn allows_vertex(&self, vertex: &JsValue, time: &JsValue) -> Result<bool, JsValue> {
        Ok(self
            .0
            .allows_vertex(read("vertex", vertex)?, read("time", time)?))
    }

    /// See [`mapf_search::ConstraintSet::latest_step`].
    #[wasm_bindgen(js_name = latestStep)]
    #[must_use]
    pub fn latest_step(&self) -> u32 {
        self.0.latest_step()
    }

    /// See [`mapf_search::ConstraintSet::blocked_until`]. `Infinity` for a vertex that is
    /// blocked forever, `undefined` for one that never is.
    ///
    /// # Errors
    ///
    /// Throws if `vertex` is invalid.
    #[wasm_bindgen(js_name = blockedUntil)]
    pub fn blocked_until(&self, vertex: &JsValue) -> Result<Option<f64>, JsValue> {
        let until = self.0.blocked_until(read("vertex", vertex)?);

        Ok(until.map(|time| match time {
            u32::MAX => f64::INFINITY,
            time => time.into(),
        }))
    }
}

/// See [`mapf_search::space_time_astar`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = spaceTimeAstar, skip_typescript)]
pub fn space_time_astar(
    graph: &JsValue,
    agent: &JsValue,
    constraints: &ConstraintSet,
) -> Result<JsValue, JsValue> {
    let graph = AnyGraph::try_from(read::<GraphInput>("graph", graph)?)
        .map_err(|message| error(&format!("invalid graph: {message}")))?;
    let agent: AgentInput = read("agent", agent)?;
    if agent.start.max(agent.goal) >= graph.vertex_count() {
        return Err(error("the agent starts or ends outside the graph"));
    }

    match mapf_search::space_time_astar(&graph, agent.into(), &constraints.0) {
        Some(path) => write(&path),
        None => Ok(JsValue::UNDEFINED),
    }
}

/// See [`Constraint::implied_for`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = impliedConstraints, skip_typescript)]
pub fn implied_constraints(constraint: &JsValue, agent: &JsValue) -> Result<JsValue, JsValue> {
    let ConstraintJson(constraint) = read("constraint", constraint)?;
    let implied: Vec<ConstraintJson> = constraint
        .implied_for(read("agent", agent)?)
        .into_iter()
        .map(ConstraintJson)
        .collect();

    write(&implied)
}

/// See [`Constraint::is_violated_by`].
///
/// # Errors
///
/// Throws if an argument is invalid.
#[wasm_bindgen(js_name = violatesConstraint, skip_typescript)]
pub fn violates_constraint(path: &JsValue, constraint: &JsValue) -> Result<bool, JsValue> {
    let ConstraintJson(constraint) = read("constraint", constraint)?;
    let path = [read::<Vec<usize>>("path", path)?];
    check_paths(&path).map_err(|message| error(&message))?;

    Ok(constraint.is_violated_by(&path[0]))
}
