//! The edge costs of multi-objective CBS, read from a JavaScript function before the search.

use js_sys::{Array, Function};
use mapf_search::{AgentId, Budget, Graph, Instance, MoCbsConfig, Stats, Vertex, mo_cbs_per_agent};
use serde_json::Value;
use wasm_bindgen::{JsCast, JsValue};

use crate::graph::AnyGraph;
use crate::output;

/// The cost vectors of one agent: for each vertex, the cost of each step from it.
type AgentCosts = Vec<Vec<(Vertex, Vec<u32>)>>;

/// The cost vector of every step, for every agent or for all agents at once. Read up front,
/// since the search asks for the same costs many times and a call to JavaScript is slow.
pub struct CostTable {
    /// The number of objectives.
    objectives: usize,
    /// The costs of each agent; one entry if all agents share them.
    agents: Vec<AgentCosts>,
}

impl CostTable {
    /// Calls `costs(from, to)`, or `costs(agent, from, to)` if `per_agent`, once for every
    /// move and wait on the graph of `instance`.
    ///
    /// # Errors
    ///
    /// Returns what `costs` throws, or a message if it returns something other than an
    /// array of integers, always of the same length.
    pub fn new(
        instance: &Instance<AnyGraph>,
        costs: &Function,
        per_agent: bool,
    ) -> Result<Self, JsValue> {
        let mut table = Self {
            objectives: 0,
            agents: Vec::new(),
        };
        let agents = if per_agent {
            instance.agents().len()
        } else {
            1
        };
        for agent in 0..agents {
            let rows = (0..instance.graph().vertex_count())
                .map(|from| table.row(instance.graph(), costs, per_agent.then_some(agent), from))
                .collect::<Result<_, _>>()?;
            table.agents.push(rows);
        }

        Ok(table)
    }

    /// The costs of waiting at `from` and of each move from it.
    fn row(
        &mut self,
        graph: &AnyGraph,
        costs: &Function,
        agent: Option<AgentId>,
        from: Vertex,
    ) -> Result<Vec<(Vertex, Vec<u32>)>, JsValue> {
        let mut steps = vec![from];
        graph.neighbors(from, |to| steps.push(to));

        steps
            .into_iter()
            .map(|to| {
                let arguments: Array = agent
                    .into_iter()
                    .chain([from, to])
                    .map(JsValue::from)
                    .collect();
                let cost = vector(&costs.apply(&JsValue::UNDEFINED, &arguments)?)
                    .and_then(|cost| self.check_length(cost))
                    .map_err(|error| {
                        js_sys::Error::new(&format!("costs of the step {from} to {to}: {error}"))
                    })?;

                Ok((to, cost))
            })
            .collect()
    }

    /// Fails if `cost` has another length than the vectors before it.
    fn check_length(&mut self, cost: Vec<u32>) -> Result<Vec<u32>, String> {
        if self.objectives == 0 {
            self.objectives = cost.len();
        }

        if cost.is_empty() || cost.len() != self.objectives {
            return Err(format!(
                "expected {} objectives, got {}",
                self.objectives.max(1),
                cost.len()
            ));
        }

        Ok(cost)
    }

    /// The cost vector of one step.
    fn get<const N: usize>(&self, agent: AgentId, from: Vertex, to: Vertex) -> [u32; N] {
        let rows = self.agents.get(agent).unwrap_or(&self.agents[0]);
        let (_, cost) = rows[from]
            .iter()
            .find(|(next, _)| *next == to)
            .expect("the search only takes steps of the graph");

        cost.as_slice()
            .try_into()
            .expect("every vector has the table's length")
    }

    /// Runs multi-objective CBS with these costs.
    ///
    /// # Errors
    ///
    /// Returns a message if there are more than four objectives.
    pub fn solve(
        &self,
        instance: &Instance<AnyGraph>,
        config: MoCbsConfig,
        budget: impl Budget<Stats>,
    ) -> Result<Value, String> {
        match self.objectives {
            0 | 1 => Ok(self.solve_for::<1>(instance, config, budget)),
            2 => Ok(self.solve_for::<2>(instance, config, budget)),
            3 => Ok(self.solve_for::<3>(instance, config, budget)),
            4 => Ok(self.solve_for::<4>(instance, config, budget)),
            more => Err(format!("at most 4 objectives are supported, got {more}")),
        }
    }

    /// [`CostTable::solve`] for `N` objectives.
    fn solve_for<const N: usize>(
        &self,
        instance: &Instance<AnyGraph>,
        config: MoCbsConfig,
        budget: impl Budget<Stats>,
    ) -> Value {
        let costs = |agent, from, to| self.get::<N>(agent, from, to);

        output::pareto(&mo_cbs_per_agent(instance, &costs, config, budget))
    }
}

/// Reads a cost vector.
fn vector(value: &JsValue) -> Result<Vec<u32>, String> {
    let array: &Array = value.dyn_ref().ok_or("expected an array of numbers")?;

    array
        .iter()
        .map(|item| {
            item.as_f64()
                .and_then(integer)
                .ok_or_else(|| format!("{item:?} is not an integer from 0 to {}", u32::MAX))
        })
        .collect()
}

/// `number` as an integer, if it is one that fits.
fn integer(number: f64) -> Option<u32> {
    if !(0.0..=f64::from(u32::MAX)).contains(&number) || number.fract() > 0.0 {
        return None;
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "an integer from 0 to u32::MAX, checked above"
    )]
    let integer = number as u32;

    Some(integer)
}
