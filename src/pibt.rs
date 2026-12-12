//! PIBT ([`pibt`], Okumura et al. 2019, 2022): priority inheritance with backtracking. Plans
//! one time step for all agents at a time, very fast, neither optimal nor complete.
//!
//! Each step, every agent that has not reached its goal gains priority; one that has drops
//! back to its distinct tie-breaker: its distance from its start to its goal, then its id. In decreasing priority, each agent not yet planned
//! takes the free neighbouring vertex (or its own) closest to its goal, preferring vertices
//! nobody occupies. If the vertex it wants is occupied by an agent not yet planned, that
//! agent inherits the priority and must move out of the way first, which may push further
//! agents; when it cannot, it reports back (*backtracking*) and the pusher tries its next
//! vertex. In a corridor where two agents must pass each other, the swap rule of PIBT+ and
//! `LaCAM` applies instead: the pusher backs off and pulls the other agent into its vertex
//! ([`swap`]). The run ends at the first step where every agent stands at its goal.
//!
//! ```mermaid
//! flowchart TD
//!     step[update priorities] --> order[agents by decreasing priority]
//!     order --> pick[an unplanned agent picks its best free vertex]
//!     pick -->|occupied by an unplanned agent| inherit[that agent inherits the priority, picks recursively]
//!     inherit -->|it is stuck| pick
//!     inherit -->|it moves| pick
//!     pick --> done{every agent at its goal?}
//!     done -->|yes| solved[Solved]
//!     done -->|no| budget{budget exhausted?}
//!     budget -->|no| step
//!     budget -->|yes| limit[LimitReached]
//! ```

pub(crate) mod distances;
pub(crate) mod generator;
pub(crate) mod swap;

use alloc::vec;
use alloc::vec::Vec;

use heuristic_search::{Budget, Stats};

use crate::graph::{Graph, Successors, Vertex};
use crate::instance::{Agent, AgentId, Instance};
use crate::path::{Path, trim_trailing_waits};
use crate::pibt::distances::Distances;
use crate::pibt::generator::Generator;
use crate::solution::{MapfResult, Outcome, Solution};

/// Finds a conflict-free plan with PIBT: one time step for every agent at a time, by
/// priority, with priority inheritance and backtracking.
///
/// The plan has no quality guarantee, and PIBT is not complete: agents can oscillate
/// forever, and on an unsolvable instance PIBT runs until its budget, so always pass one.
/// (Okumura et al. prove that every agent reaches its goal at some step on graphs where
/// every pair of adjacent vertices lies on a simple cycle, such as biconnected ones, but
/// not that all stand at their goals at the same step.) The result is
/// [`Outcome::Unsolvable`] only if an agent cannot reach its goal even alone, and never
/// [`Outcome::Exhausted`].
///
/// `budget` is asked before every time step; [`MapfResult::stats`] counts time steps in
/// [`Stats::expanded`] and per-agent decisions, those after an inheritance included, in
/// [`Stats::generated`].
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, first_conflict, pibt};
///
/// // Two agents swap the ends of the top row of a free 3x2 grid, which is a cycle.
/// let grid = Grid::new(3, 2);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 0), goal: grid.vertex(2, 0) },
///     Agent { start: grid.vertex(2, 0), goal: grid.vertex(0, 0) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = pibt(&instance, Limits::expansions(100));
/// let solution = result.solution().expect("one agent goes around");
/// assert_eq!(first_conflict(&solution.paths), None);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn pibt<G: Graph>(instance: &Instance<G>, mut budget: impl Budget<Stats>) -> MapfResult {
    let graph = Successors::new(instance.graph());
    let distances = Distances::new(&graph, instance.agents());
    let Some(start_distance) = distances.of_starts(instance.agents()) else {
        return MapfResult {
            outcome: Outcome::Unsolvable,
            stats: Stats::default(),
        };
    };

    let mut run = Run {
        instance,
        generator: Generator::new(&graph, &distances, instance.agents().len()),
        here: instance.agents().iter().map(|agent| agent.start).collect(),
        priorities: Priorities::new(start_distance),
        paths: instance
            .agents()
            .iter()
            .map(|agent| vec![agent.start])
            .collect(),
        stats: Stats::default(),
    };
    let outcome = run.solve(&mut budget);

    MapfResult {
        outcome,
        stats: run.stats,
    }
}

/// The state of one [`pibt`] run.
struct Run<'a, G> {
    /// The instance being solved.
    instance: &'a Instance<G>,
    /// Plans each step.
    generator: Generator<'a>,
    /// Where each agent is at the current step, indexed by agent.
    here: Vec<Vertex>,
    /// The agents' priorities.
    priorities: Priorities,
    /// Each agent's positions so far, indexed by agent.
    paths: Vec<Path>,
    /// Counters reported in [`MapfResult::stats`].
    stats: Stats,
}

impl<G: Graph> Run<'_, G> {
    /// Takes steps until every agent stands at its goal or the budget ends.
    fn solve(&mut self, budget: &mut impl Budget<Stats>) -> Outcome {
        loop {
            if all_at_goals(&self.here, self.instance.agents()) {
                return Outcome::Solved(Solution::new(self.trimmed_paths()));
            }

            if budget.exhausted(&self.stats) {
                return Outcome::LimitReached;
            }

            self.step();
        }
    }

    /// One time step: updates the priorities, plans every agent by decreasing priority,
    /// then moves them.
    fn step(&mut self) {
        self.stats.expanded += 1;

        let order = self.priorities.update(&self.here, self.instance.agents());
        self.here = self
            .generator
            .step(&self.here, &order, &[])
            .expect("PIBT without fixed moves always finds a configuration");
        self.stats.generated = self.generator.decisions;

        for (path, &next) in self.paths.iter_mut().zip(&self.here) {
            path.push(next);
        }
    }

    /// Each agent's path, trimmed of trailing waits at its goal.
    fn trimmed_paths(&self) -> Vec<Path> {
        self.paths
            .iter()
            .map(|path| {
                let mut path = path.clone();
                trim_trailing_waits(&mut path);

                path
            })
            .collect()
    }
}

/// Returns `true` if every agent, at `here` (indexed by agent), stands at its goal.
pub(crate) fn all_at_goals(here: &[Vertex], agents: &[Agent]) -> bool {
    here.iter()
        .zip(agents)
        .all(|(&here, agent)| here == agent.goal)
}

/// The priorities of PIBT and PIBT*_T: an agent ranks higher the more steps it has spent
/// away from its goal since it last stood there. Ties go to the agent that started farther
/// from its goal, then to the larger agent id: the distinct tie-breaker of the paper, set
/// by distance as in `LaCAM`, so that at the first step the agents with the longest way go
/// first instead of being blocked by one that parks early.
#[derive(Debug, Clone)]
pub(crate) struct Priorities {
    /// How many steps each agent has spent away from its goal since it last stood there,
    /// indexed by agent.
    waiting: Vec<u64>,
    /// Each agent's distance from its start to its goal, indexed by agent.
    start_distance: Vec<u32>,
}

impl Priorities {
    /// The priorities of agents that have not taken a step yet and start
    /// `start_distance[agent]` steps from their goals.
    pub(crate) fn new(start_distance: Vec<u32>) -> Self {
        Self {
            waiting: vec![0; start_distance.len()],
            start_distance,
        }
    }

    /// How many steps each agent has spent away from its goal since it last stood there,
    /// indexed by agent.
    pub(crate) fn waiting(&self) -> &[u64] {
        &self.waiting
    }

    /// Goes back to a state with the given [`Priorities::waiting`], one count per agent.
    pub(crate) fn resume(&mut self, waiting: &[u64]) {
        self.waiting.copy_from_slice(waiting);
    }

    /// Counts one more step for the agents at `here` (indexed by agent) and returns them by
    /// decreasing priority.
    pub(crate) fn update(&mut self, here: &[Vertex], agents: &[Agent]) -> Vec<AgentId> {
        for ((waiting, &here), agent) in self.waiting.iter_mut().zip(here).zip(agents) {
            *waiting = if here == agent.goal { 0 } else { *waiting + 1 };
        }

        let mut order: Vec<AgentId> = (0..self.waiting.len()).collect();
        order.sort_unstable_by_key(|&agent| {
            core::cmp::Reverse((self.waiting[agent], self.start_distance[agent], agent))
        });

        order
    }
}

#[cfg(test)]
mod tests {
    //! PIBT on small instances.

    use super::*;

    use heuristic_search::Limits;

    use crate::conflict::first_conflict;
    use crate::graph::Grid;
    use crate::instance::Agent;

    /// Checks that `result` solved `instance` with a valid, conflict-free plan.
    fn assert_solved(instance: &Instance<Grid>, result: &MapfResult) {
        let solution = result.solution().expect("solved");
        assert_eq!(first_conflict(&solution.paths), None);
        for (path, agent) in solution.paths.iter().zip(instance.agents()) {
            assert_eq!(path.first(), Some(&agent.start));
            assert_eq!(path.last(), Some(&agent.goal));
            for step in path.windows(2) {
                let ((x0, y0), (x1, y1)) = (
                    instance.graph().cell(step[0]),
                    instance.graph().cell(step[1]),
                );
                assert!(x0.abs_diff(x1) + y0.abs_diff(y1) <= 1, "a jump");
            }
        }
    }

    /// Twelve agents on a free 5x5 grid, from the first cells to the mirrored ones.
    #[test]
    fn solves_a_crowded_grid() {
        let agents = (0..12)
            .map(|i| Agent {
                start: i,
                goal: 24 - i,
            })
            .collect();
        let instance = Instance::new(Grid::new(5, 5), agents).expect("valid");

        let result = pibt(&instance, Limits::expansions(1_000));

        assert_solved(&instance, &result);
    }

    /// An agent sitting at its goal on a cycle is pushed off it so that another agent can
    /// take the short way, and comes back.
    #[test]
    fn pushes_an_agent_off_its_goal() {
        // `0 1 2` over `3 4 5`; agent 0 sits at 1, agent 1 crosses from 0 to 2.
        let agents = vec![Agent { start: 1, goal: 1 }, Agent { start: 0, goal: 2 }];
        let instance = Instance::new(Grid::new(3, 2), agents).expect("valid");

        let result = pibt(&instance, Limits::expansions(100));

        assert_solved(&instance, &result);
        assert!(result.solution().is_some_and(|s| s.paths[0].len() > 1));
    }

    /// PIBT brings every agent to its goal at some step, but not all at once: on a ring of
    /// eight cells, agent 0 sits on its goal where agent 1's shortest way passes. Agent 1
    /// pushes it off and reaches its own goal; then agent 0, now higher in priority, pushes
    /// agent 1 off again on its way back, and the cycle repeats. This is the
    /// incompleteness the docs describe.
    #[test]
    fn can_livelock() {
        let grid = Grid::parse(&["...", ".@.", "..."]);
        let agents = vec![Agent { start: 0, goal: 0 }, Agent { start: 1, goal: 3 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let result = pibt(&instance, Limits::expansions(1_000));

        assert_eq!(result.outcome, Outcome::LimitReached);
    }

    /// In a corridor with a side pocket an agent at its goal blocks another one. Without the
    /// swap rule PIBT pushes it to the dead end and back forever; with it, the two pass.
    #[test]
    fn swaps_through_a_pocket() {
        let grid = Grid::parse(&["...", "@.@"]);
        let agents = vec![Agent { start: 1, goal: 1 }, Agent { start: 0, goal: 2 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let result = pibt(&instance, Limits::expansions(100));

        assert_solved(&instance, &result);
    }

    /// The corridor swap is unsolvable; PIBT stops at its budget.
    #[test]
    fn stops_at_the_budget_when_unsolvable() {
        let grid = Grid::new(3, 1);
        let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let result = pibt(&instance, Limits::expansions(50));

        assert_eq!(result.outcome, Outcome::LimitReached);
        assert_eq!(result.stats.expanded, 50);
    }

    /// An unreachable goal is proven at once; agents already at their goals need no step.
    #[test]
    fn handles_trivial_instances() {
        let walled =
            Instance::new(Grid::parse(&[".@."]), vec![Agent { start: 0, goal: 2 }]).expect("valid");
        let home =
            Instance::new(Grid::new(2, 1), vec![Agent { start: 1, goal: 1 }]).expect("valid");

        assert_eq!(pibt(&walled, Limits::NONE).outcome, Outcome::Unsolvable);
        assert_eq!(
            pibt(&home, Limits::NONE).outcome,
            Outcome::Solved(Solution::new(vec![vec![1]]))
        );
    }
}
