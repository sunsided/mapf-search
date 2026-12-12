//! `LaCAM` ([`lacam`], Okumura 2023): lazy constraints addition search over joint
//! configurations, with PIBT as the successor generator.
//!
//! The high level is a depth-first search over configurations, one vertex per agent. Each
//! high-level node keeps a queue of low-level nodes: sets of fixed moves, "agent `i` goes
//! to vertex `v`", for the first agents in the node's priority order. A low-level node is
//! expanded lazily: when popped, it adds one child per possible move of the next agent in
//! the order, and the node's successor is the configuration that PIBT generates with those
//! moves fixed. A successor already seen is visited again; a new one becomes a new
//! high-level node. A node whose queue runs empty is dropped. In time, the low-level
//! nodes fix every move of every agent, so the search reaches every configuration that is
//! reachable: `LaCAM` is complete.
//!
//! ```mermaid
//! flowchart TD
//!     start[node of the start configuration] --> top[look at the top node]
//!     top -->|stack empty| unsolvable[Unsolvable]
//!     top -->|goal configuration| solved[Solved: follow the parents]
//!     top --> budget{budget exhausted?}
//!     budget -->|yes| limit[LimitReached]
//!     budget -->|no| low{low-level queue empty?}
//!     low -->|yes| drop[drop the node] --> top
//!     low -->|no| pop[pop fixed moves, queue one child per move of the next agent]
//!     pop --> pibt[PIBT with the moves fixed]
//!     pibt -->|conflict| top
//!     pibt -->|seen before| again[push the known node again] --> top
//!     pibt -->|new| push[push a new node] --> top
//! ```

use alloc::collections::{BTreeMap, VecDeque};
use alloc::rc::Rc;
use alloc::vec::Vec;

use heuristic_search::{Budget, Stats};

use crate::graph::{Graph, Vertex};
use crate::instance::{AgentId, Instance};
use crate::low_level::distance_tables;
use crate::path::{Path, trim_trailing_waits};
use crate::pibt::generator::{Fixed, Generator};
use crate::pibt::{Priorities, all_at_goals};
use crate::solution::{MapfResult, Outcome, Solution};

/// Finds a conflict-free plan with `LaCAM`: a lazy depth-first search over joint
/// configurations that generates successors with PIBT.
///
/// `LaCAM` is complete: on a solvable instance it finds a plan, and when it has seen every
/// reachable configuration without a plan it returns [`Outcome::Unsolvable`]. It does not
/// optimize: the plan has no quality guarantee. The number of configurations grows
/// exponentially with the number of agents, so a proof of unsolvability is only practical
/// for small instances; always pass a budget.
///
/// `budget` is asked before every low-level expansion; [`MapfResult::stats`] counts
/// low-level expansions (calls of PIBT) in [`Stats::expanded`] and distinct configurations
/// in [`Stats::generated`], the start included. Memory grows with the configurations
/// seen.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, first_conflict, lacam};
///
/// // Two neighbours in a corridor with a side pocket swap places, which PIBT cannot solve.
/// let grid = Grid::parse(&["...", "@.@"]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 0), goal: grid.vertex(1, 0) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(0, 0) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = lacam(&instance, Limits::expansions(1_000));
/// let solution = result.solution().expect("one agent waits in the pocket");
/// assert_eq!(first_conflict(&solution.paths), None);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn lacam<G: Graph>(instance: &Instance<G>, mut budget: impl Budget<Stats>) -> MapfResult {
    let distances = distance_tables(instance.graph(), instance.agents());
    let Some(start_distance) = start_distances(instance, &distances) else {
        return MapfResult {
            outcome: Outcome::Unsolvable,
            stats: Stats::default(),
        };
    };

    let mut search = Search {
        instance,
        generator: Generator::new(instance.graph(), &distances),
        nodes: Vec::new(),
        seen: BTreeMap::new(),
        stats: Stats::default(),
    };
    let start = instance.agents().iter().map(|agent| agent.start).collect();
    search.add(start, None, Priorities::new(start_distance));
    let outcome = search.run(&mut budget);

    MapfResult {
        outcome,
        stats: search.stats,
    }
}

/// Each agent's distance from its start to its goal, indexed by agent; `None` if a goal
/// is unreachable.
fn start_distances<G: Graph>(
    instance: &Instance<G>,
    distances: &[Vec<Option<u32>>],
) -> Option<Vec<u32>> {
    instance
        .agents()
        .iter()
        .zip(distances)
        .map(|(agent, distances)| distances[agent.start])
        .collect()
}

/// The index of a high-level node in [`Search::nodes`].
type NodeId = usize;

/// A high-level node: a configuration and its low-level queue.
#[derive(Debug)]
struct Node {
    /// Each agent's vertex, indexed by agent.
    config: Vec<Vertex>,
    /// The node this one was first generated from; `None` for the start.
    parent: Option<NodeId>,
    /// The priorities at this configuration.
    priorities: Priorities,
    /// Every agent by decreasing priority: the order in which the low level fixes moves.
    order: Vec<AgentId>,
    /// The low-level nodes not expanded yet, oldest first.
    queue: VecDeque<Moves>,
}

/// A low-level node: the fixed moves of the first [`Moves::depth`] agents of the order.
#[derive(Debug, Clone, Default)]
struct Moves {
    /// How many agents have a fixed move.
    depth: usize,
    /// The last fixed move, linked to the ones before it; `None` at depth 0.
    last: Option<Rc<Link>>,
}

/// One fixed move in a chain of them.
#[derive(Debug)]
struct Link {
    /// The move.
    fixed: Fixed,
    /// The moves fixed before it.
    previous: Option<Rc<Link>>,
}

impl Moves {
    /// These moves and `fixed`.
    fn with(&self, fixed: Fixed) -> Self {
        Self {
            depth: self.depth + 1,
            last: Some(Rc::new(Link {
                fixed,
                previous: self.last.clone(),
            })),
        }
    }

    /// Every fixed move, the last one first.
    fn to_vec(&self) -> Vec<Fixed> {
        let mut moves = Vec::with_capacity(self.depth);
        let mut link = self.last.as_deref();
        while let Some(current) = link {
            moves.push(current.fixed);
            link = current.previous.as_deref();
        }

        moves
    }
}

/// The state of one `LaCAM` run.
struct Search<'a, G> {
    /// The instance being solved.
    instance: &'a Instance<G>,
    /// Generates successor configurations.
    generator: Generator<'a, G>,
    /// Every high-level node, indexed by [`NodeId`].
    nodes: Vec<Node>,
    /// The node of each configuration seen.
    seen: BTreeMap<Vec<Vertex>, NodeId>,
    /// Counters reported in [`MapfResult::stats`].
    stats: Stats,
}

impl<G: Graph> Search<'_, G> {
    /// Runs the depth-first search to its end. The start node must exist.
    fn run(&mut self, budget: &mut impl Budget<Stats>) -> Outcome {
        let mut stack = Vec::from([0]);
        while let Some(&id) = stack.last() {
            if all_at_goals(&self.nodes[id].config, self.instance.agents()) {
                return Outcome::Solved(Solution::new(self.paths_to(id)));
            }

            if budget.exhausted(&self.stats) {
                return Outcome::LimitReached;
            }

            let Some(moves) = self.nodes[id].queue.pop_front() else {
                stack.pop();
                continue;
            };

            self.stats.expanded += 1;
            self.queue_children(id, &moves);
            if let Some(successor) = self.successor(id, &moves) {
                stack.push(successor);
            }
        }

        Outcome::Unsolvable
    }

    /// Queues one child of `moves` per move of the next agent in the order of node `id`:
    /// to its own vertex or a neighbour. Nothing if every agent has a fixed move.
    fn queue_children(&mut self, id: NodeId, moves: &Moves) {
        let node = &self.nodes[id];
        let Some(&agent) = node.order.get(moves.depth) else {
            return;
        };

        let here = node.config[agent];
        let mut targets = Vec::from([here]);
        self.instance
            .graph()
            .neighbors(here, |next| targets.push(next));
        let children = targets
            .into_iter()
            .map(|vertex| moves.with((agent, vertex)));
        self.nodes[id].queue.extend(children);
    }

    /// The node of the configuration PIBT generates from node `id` with `moves` fixed,
    /// added if new; `None` if PIBT finds no conflict-free configuration.
    fn successor(&mut self, id: NodeId, moves: &Moves) -> Option<NodeId> {
        let node = &self.nodes[id];
        let config = self
            .generator
            .step(&node.config, &node.order, &moves.to_vec())?;
        if let Some(&known) = self.seen.get(&config) {
            return Some(known);
        }

        let priorities = node.priorities.clone();

        Some(self.add(config, Some(id), priorities))
    }

    /// Adds the node of `config`, new, reached from `parent`, whose priorities were
    /// `priorities` there, and returns its id.
    fn add(
        &mut self,
        config: Vec<Vertex>,
        parent: Option<NodeId>,
        mut priorities: Priorities,
    ) -> NodeId {
        let id = self.nodes.len();
        let order = priorities.update(&config, self.instance.agents());
        self.seen.insert(config.clone(), id);
        self.nodes.push(Node {
            config,
            parent,
            priorities,
            order,
            queue: VecDeque::from([Moves::default()]),
        });
        self.stats.generated += 1;

        id
    }

    /// Each agent's path along the parents from the start node to node `id`, trimmed of
    /// trailing waits at its goal.
    fn paths_to(&self, id: NodeId) -> Vec<Path> {
        let mut configs = Vec::new();
        let mut current = Some(id);
        while let Some(id) = current {
            configs.push(&self.nodes[id].config);
            current = self.nodes[id].parent;
        }

        configs.reverse();
        (0..self.instance.agents().len())
            .map(|agent| {
                let mut path: Path = configs.iter().map(|config| config[agent]).collect();
                trim_trailing_waits(&mut path);

                path
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    //! `LaCAM` on small instances.

    use super::*;

    use alloc::vec;

    use heuristic_search::Limits;

    use crate::conflict::first_conflict;
    use crate::graph::Grid;
    use crate::instance::Agent;

    /// Checks that `result` solved `instance` with a conflict-free plan from the starts to
    /// the goals.
    fn assert_solved(instance: &Instance<Grid>, result: &MapfResult) {
        let solution = result.solution().expect("solved");
        assert_eq!(first_conflict(&solution.paths), None);
        for (path, agent) in solution.paths.iter().zip(instance.agents()) {
            assert_eq!(path.first(), Some(&agent.start));
            assert_eq!(path.last(), Some(&agent.goal));
        }
    }

    /// PIBT livelocks when two neighbours in a corridor with a side pocket swap places;
    /// `LaCAM` finds the plan.
    #[test]
    fn solves_where_pibt_livelocks() {
        let grid = Grid::parse(&["...", "@.@"]);
        let agents = vec![Agent { start: 0, goal: 1 }, Agent { start: 1, goal: 0 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let result = lacam(&instance, Limits::expansions(1_000));

        assert_solved(&instance, &result);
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

        let result = lacam(&instance, Limits::expansions(100_000));

        assert_solved(&instance, &result);
    }

    /// The corridor swap is unsolvable; `LaCAM` sees every configuration and proves it.
    #[test]
    fn proves_the_corridor_swap_unsolvable() {
        let grid = Grid::new(3, 1);
        let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let result = lacam(&instance, Limits::expansions(1_000));

        assert_eq!(result.outcome, Outcome::Unsolvable);
    }

    /// An unreachable goal is proven at once; agents already at their goals need no step.
    #[test]
    fn handles_trivial_instances() {
        let walled =
            Instance::new(Grid::parse(&[".@."]), vec![Agent { start: 0, goal: 2 }]).expect("valid");
        let home =
            Instance::new(Grid::new(2, 1), vec![Agent { start: 1, goal: 1 }]).expect("valid");

        assert_eq!(lacam(&walled, Limits::NONE).outcome, Outcome::Unsolvable);
        assert_eq!(
            lacam(&home, Limits::NONE).outcome,
            Outcome::Solved(Solution::new(vec![vec![1]]))
        );
    }

    /// The budget stops the search.
    #[test]
    fn stops_at_the_budget() {
        let agents = (0..12)
            .map(|i| Agent {
                start: i,
                goal: 24 - i,
            })
            .collect();
        let instance = Instance::new(Grid::new(5, 5), agents).expect("valid");

        let result = lacam(&instance, Limits::expansions(1));

        assert_eq!(result.outcome, Outcome::LimitReached);
        assert_eq!(result.stats.expanded, 1);
    }
}
