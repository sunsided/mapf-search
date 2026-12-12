//! `LaCAM` ([`lacam`], Okumura 2023): lazy constraints addition search over joint
//! configurations, with PIBT as the successor generator, and `LaCAM*` ([`lacam_star`],
//! Okumura 2023), which goes on after the first plan until it has proven the best one.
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
//! `LaCAM*` keeps the cost `g` of the best known way to each configuration and the
//! successors seen from it. When a successor is seen again, it runs Dijkstra from the
//! current node over those edges to lower `g` and rewire parents ([`star`]). After the
//! first plan, nodes whose `g` plus a lower bound of the rest cannot beat the plan are
//! dropped; when the stack is empty, the plan is optimal.
//!
//! ```mermaid
//! flowchart TD
//!     start[node of the start configuration] --> top[look at the top node]
//!     top -->|stack empty| done[Solved with the best plan, or Unsolvable]
//!     top -->|goal configuration| goal[LaCAM: Solved; LaCAM*: keep the plan]
//!     top --> prune{queue empty, or LaCAM* cannot improve the plan?}
//!     prune -->|yes| drop[drop the node] --> top
//!     prune -->|no| budget{budget exhausted?}
//!     budget -->|yes| limit[LimitReached, or LaCAM*: Feasible with the plan]
//!     budget -->|no| pop[pop fixed moves, queue one child per move of the next agent]
//!     pop --> pibt[PIBT with the moves fixed]
//!     pibt -->|conflict| top
//!     pibt -->|seen before| again[LaCAM*: rewire; push the known node again] --> top
//!     pibt -->|new| push[push a new node] --> top
//! ```

mod star;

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
pub fn lacam<G: Graph>(instance: &Instance<G>, budget: impl Budget<Stats>) -> MapfResult {
    search(instance, false, budget)
}

/// Finds a plan with `LaCAM*`, `LaCAM` that goes on after the first plan, and returns the
/// optimal plan for the sum of loss: each agent pays 1 for every step, except a step that
/// it starts and ends at its goal.
///
/// The sum of loss is not this crate's sum of costs: an agent that waits at its goal and
/// leaves it again pays nothing for those waits here, but its cost counts them. So the plan
/// can have a higher [`Solution::sum_of_costs`] than the one [`cbs`](crate::cbs()) finds.
///
/// - [`Outcome::Solved`]: `LaCAM*` saw every configuration that could lead to a cheaper
///   plan; the plan is optimal for the sum of loss.
/// - [`Outcome::Feasible`]: the budget stopped the search after it found a plan; the plan
///   is the best one found so far, without a proof.
/// - [`Outcome::LimitReached`]: the budget stopped the search before it found a plan.
/// - [`Outcome::Unsolvable`]: like [`lacam`], `LaCAM*` saw every reachable configuration
///   without a plan.
///
/// The proof of optimality needs the configurations around the plan, which grow
/// exponentially with the number of agents: on all but small instances, expect
/// [`Outcome::Feasible`], and pass a budget.
///
/// `budget` is asked before every low-level expansion; [`MapfResult::stats`] counts as for
/// [`lacam`].
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, Outcome, lacam_star};
///
/// // Two agents cross a free 3x3 grid; one must give way to the other.
/// let grid = Grid::new(3, 3);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(1, 2) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = lacam_star(&instance, Limits::expansions(100_000));
/// let Outcome::Solved(solution) = result.outcome else {
///     panic!("the search ends before its budget");
/// };
/// assert_eq!(solution.sum_of_costs, 5);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn lacam_star<G: Graph>(instance: &Instance<G>, budget: impl Budget<Stats>) -> MapfResult {
    search(instance, true, budget)
}

/// Runs `LaCAM` on `instance`, or `LaCAM*` if `optimize` is set.
fn search<G: Graph>(
    instance: &Instance<G>,
    optimize: bool,
    mut budget: impl Budget<Stats>,
) -> MapfResult {
    let distances = distance_tables(instance.graph(), instance.agents());
    let Some(start_distance) = start_distances(instance, &distances) else {
        return MapfResult {
            outcome: Outcome::Unsolvable,
            stats: Stats::default(),
        };
    };

    let mut search = Search {
        instance,
        distances: &distances,
        generator: Generator::new(instance.graph(), &distances),
        optimize,
        nodes: Vec::new(),
        seen: BTreeMap::new(),
        goal: None,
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
    /// The node on the cheapest known way from the start; `None` for the start. For
    /// `LaCAM`, the node this one was first generated from.
    parent: Option<NodeId>,
    /// The sum of loss of the cheapest known way from the start.
    g: u64,
    /// A lower bound of the sum of loss from here to the goals: the sum of the agents'
    /// distances to their goals.
    h: u64,
    /// The nodes of the successors generated from this one. Kept only by `LaCAM*`.
    neighbors: Vec<NodeId>,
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
    /// Distances to each agent's goal, indexed by agent.
    distances: &'a [Vec<Option<u32>>],
    /// Generates successor configurations.
    generator: Generator<'a, G>,
    /// `true` for `LaCAM*`, `false` for `LaCAM`.
    optimize: bool,
    /// Every high-level node, indexed by [`NodeId`].
    nodes: Vec<Node>,
    /// The node of each configuration seen.
    seen: BTreeMap<Vec<Vertex>, NodeId>,
    /// The node of the goal configuration, once seen.
    goal: Option<NodeId>,
    /// Counters reported in [`MapfResult::stats`].
    stats: Stats,
}

impl<G: Graph> Search<'_, G> {
    /// Runs the depth-first search to its end. The start node must exist.
    fn run(&mut self, budget: &mut impl Budget<Stats>) -> Outcome {
        let mut stack = Vec::from([0]);
        while let Some(&id) = stack.last() {
            if self.goal.is_none() && all_at_goals(&self.nodes[id].config, self.instance.agents()) {
                self.goal = Some(id);
                if !self.optimize {
                    break;
                }

                continue;
            }

            if self.nodes[id].queue.is_empty() || self.cannot_improve(id) {
                stack.pop();
                continue;
            }

            if budget.exhausted(&self.stats) {
                return self.goal.map_or(Outcome::LimitReached, |goal| {
                    Outcome::Feasible(Solution::new(self.paths_to(goal)))
                });
            }

            let moves = self.nodes[id]
                .queue
                .pop_front()
                .expect("the queue is not empty: checked above");
            self.stats.expanded += 1;
            self.queue_children(id, &moves);
            self.visit_successor(id, &moves, &mut stack);
        }

        self.goal.map_or(Outcome::Unsolvable, |goal| {
            Outcome::Solved(Solution::new(self.paths_to(goal)))
        })
    }

    /// Generates the successor of node `id` with `moves` fixed and pushes its node on
    /// `stack`: a new node, or a known one if it may still lead to a cheaper plan. For
    /// `LaCAM*`, a known node is first linked to `id` and the costs are rewired.
    fn visit_successor(&mut self, id: NodeId, moves: &Moves, stack: &mut Vec<NodeId>) {
        let node = &self.nodes[id];
        let Some(config) = self
            .generator
            .step(&node.config, &node.order, &moves.to_vec())
        else {
            return;
        };

        let Some(&known) = self.seen.get(&config) else {
            let priorities = node.priorities.clone();
            let new = self.add(config, Some(id), priorities);
            stack.push(new);
            return;
        };

        if self.optimize {
            self.nodes[id].neighbors.push(known);
            self.rewire(id, stack);
        }

        if self.may_improve(known) {
            stack.push(known);
        }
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
        let g = parent.map_or(0, |parent| {
            let parent = &self.nodes[parent];
            parent.g + self.loss(&parent.config, &config)
        });
        let h = self.lower_bound(&config);
        if self.optimize {
            if let Some(parent) = parent {
                self.nodes[parent].neighbors.push(id);
            }
        }

        self.seen.insert(config.clone(), id);
        self.nodes.push(Node {
            config,
            parent,
            g,
            h,
            neighbors: Vec::new(),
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

    /// In a corridor with a pocket two agents swap ends. `LaCAM`'s first plan has one agent
    /// wait in the pocket for the other's whole walk; `LaCAM*` proves a cheaper plan
    /// optimal.
    #[test]
    fn lacam_star_improves_the_first_plan() {
        let grid = Grid::parse(&["....", "@.@@"]);
        let agents = vec![Agent { start: 0, goal: 3 }, Agent { start: 3, goal: 0 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let first = lacam(&instance, Limits::expansions(100_000));
        let best = lacam_star(&instance, Limits::expansions(100_000));

        assert_solved(&instance, &best);
        assert_eq!(first.solution().map(|s| s.sum_of_costs), Some(10));
        assert_eq!(best.solution().map(|s| s.sum_of_costs), Some(8));
    }

    /// A budget that stops `LaCAM*` after its first plan gives that plan as `Feasible`; a
    /// budget that stops it before gives `LimitReached`.
    #[test]
    fn lacam_star_returns_the_best_plan_at_the_budget() {
        let agents = (0..12)
            .map(|i| Agent {
                start: i,
                goal: 24 - i,
            })
            .collect();
        let instance = Instance::new(Grid::new(5, 5), agents).expect("valid");

        let early = lacam_star(&instance, Limits::expansions(1));
        let late = lacam_star(&instance, Limits::expansions(100));

        assert_eq!(early.outcome, Outcome::LimitReached);
        assert!(matches!(late.outcome, Outcome::Feasible(_)));
        assert_solved(&instance, &late);
    }

    /// `LaCAM*` is complete like `LaCAM`: it proves the corridor swap unsolvable, and an
    /// instance already at its goals is solved at once.
    #[test]
    fn lacam_star_ends_like_lacam() {
        let corridor = Instance::new(
            Grid::new(3, 1),
            vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }],
        )
        .expect("valid");
        let home =
            Instance::new(Grid::new(2, 1), vec![Agent { start: 1, goal: 1 }]).expect("valid");

        assert_eq!(
            lacam_star(&corridor, Limits::expansions(1_000)).outcome,
            Outcome::Unsolvable
        );
        assert_eq!(
            lacam_star(&home, Limits::NONE).outcome,
            Outcome::Solved(Solution::new(vec![vec![1]]))
        );
    }
}
