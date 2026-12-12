//! The JSON forms of the instances and constraints, and their checked Rust values.

use mapf_search::{Agent, Constraint, Grid, Instance, TaskAgent, TaskInstance, UaInstance, Vertex};
use serde::{Deserialize, Serialize};

use crate::graph::{AnyGraph, GraphInput, grid_output};

/// An agent with one goal.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AgentInput {
    /// The vertex the agent starts at.
    pub start: Vertex,
    /// The vertex the agent must reach.
    pub goal: Vertex,
}

impl From<AgentInput> for Agent {
    fn from(AgentInput { start, goal }: AgentInput) -> Self {
        Self { start, goal }
    }
}

/// Agents with one goal each on a graph.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct InstanceInput {
    /// The graph the agents move on.
    graph: GraphInput,
    /// The agents, indexed by id.
    agents: Vec<AgentInput>,
}

impl InstanceInput {
    /// Checks the instance.
    ///
    /// # Errors
    ///
    /// Returns a message if the graph is invalid, or if an agent is outside of it or shares
    /// its start or goal with another one.
    pub fn check(self) -> Result<Instance<AnyGraph>, String> {
        let agents = self.agents.into_iter().map(Agent::from).collect();

        Instance::new(self.graph.try_into()?, agents).map_err(|error| error.to_string())
    }
}

/// The JSON form of an instance on a grid.
#[must_use]
pub fn instance_output(instance: &Instance<Grid>) -> InstanceInput {
    InstanceInput {
        graph: grid_output(instance.graph()),
        agents: instance
            .agents()
            .iter()
            .map(|&Agent { start, goal }| AgentInput { start, goal })
            .collect(),
    }
}

/// An agent that may go to any of several goals.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct TaskAgentInput {
    /// The vertex the agent starts at.
    start: Vertex,
    /// The goals the agent may be assigned.
    goals: Vec<Vertex>,
}

/// Agents whose goals the solver assigns.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskInstanceInput {
    /// The graph the agents move on.
    graph: GraphInput,
    /// The agents, indexed by id.
    agents: Vec<TaskAgentInput>,
}

impl TaskInstanceInput {
    /// Checks the instance.
    ///
    /// # Errors
    ///
    /// Returns a message if the graph is invalid, or if an agent is outside of it or shares
    /// its start with another one.
    pub fn check(self) -> Result<TaskInstance<AnyGraph>, String> {
        let agents = self
            .agents
            .into_iter()
            .map(|TaskAgentInput { start, goals }| TaskAgent { start, goals })
            .collect();

        TaskInstance::new(self.graph.try_into()?, agents).map_err(|error| error.to_string())
    }
}

/// Agents with and without a goal.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct UaInstanceInput {
    /// The graph the agents move on.
    graph: GraphInput,
    /// The agents with a goal.
    assigned: Vec<AgentInput>,
    /// The starts of the agents without a goal.
    unassigned: Vec<Vertex>,
}

impl UaInstanceInput {
    /// Checks the instance.
    ///
    /// # Errors
    ///
    /// Returns a message if the graph is invalid, or if an agent is outside of it or shares
    /// its start or goal with another one.
    pub fn check(self) -> Result<UaInstance<AnyGraph>, String> {
        let assigned = self.assigned.into_iter().map(Agent::from).collect();

        UaInstance::new(self.graph.try_into()?, assigned, self.unassigned)
            .map_err(|error| error.to_string())
    }
}

/// [`Constraint`] for serde.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(
    remote = "Constraint",
    tag = "type",
    rename_all = "camelCase",
    deny_unknown_fields
)]
enum ConstraintDef {
    /// The agent must not occupy a vertex.
    Vertex {
        /// The constrained agent.
        agent: usize,
        /// The forbidden vertex.
        vertex: Vertex,
        /// The time step.
        time: u32,
    },
    /// The agent must not make a move.
    Edge {
        /// The constrained agent.
        agent: usize,
        /// The vertex the move leaves.
        from: Vertex,
        /// The vertex the move enters.
        to: Vertex,
        /// The time step at which the move starts.
        time: u32,
    },
    /// The agent must occupy a vertex.
    PositiveVertex {
        /// The constrained agent.
        agent: usize,
        /// The required vertex.
        vertex: Vertex,
        /// The time step.
        time: u32,
    },
    /// The agent must make a move.
    PositiveEdge {
        /// The constrained agent.
        agent: usize,
        /// The vertex the move leaves.
        from: Vertex,
        /// The vertex the move enters.
        to: Vertex,
        /// The time step at which the move starts.
        time: u32,
    },
}

/// A [`Constraint`] in its JSON form.
#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct ConstraintJson(#[serde(with = "ConstraintDef")] pub Constraint);

/// Fails if a path of `paths` is empty: an agent is always somewhere.
///
/// # Errors
///
/// Returns a message that names the first empty path.
pub fn check_paths(paths: &[Vec<Vertex>]) -> Result<(), String> {
    match paths.iter().position(Vec::is_empty) {
        Some(agent) => Err(format!("the path of agent {agent} is empty")),
        None => Ok(()),
    }
}
