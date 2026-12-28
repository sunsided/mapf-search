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
//! Goal-Branching ([`gb_lacam`], Chang et al. 2026) adds successors in which blocking agents
//! head for temporary goals, when the search gets stuck ([`branching`]).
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

mod branching;
mod configs;
mod low;
mod rows;
mod star;

use alloc::vec::Vec;

use heuristic_search::{Budget, Stats};

use self::branching::{Branching, Hold, holders_first};
pub use self::branching::{GbLacamConfig, TargetRule};
use self::configs::Configs;
use self::low::{LowId, LowLevel, Queue};
use self::rows::Rows;
use crate::graph::{Graph, Successors, Vertex};
use crate::instance::{AgentId, Instance};
use crate::path::{Path, trim_trailing_waits};
use crate::pibt::distances::Distances;
use crate::pibt::generator::{Fixed, Generator};
use crate::pibt::{Priorities, all_at_goals};
use crate::random::Random;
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
/// // On a ring of eight cells, agent 0 sits on its goal where agent 1 must pass, which
/// // PIBT cannot solve.
/// let grid = Grid::parse(&["...", ".@.", "..."]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 0), goal: grid.vertex(0, 0) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(0, 1) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = lacam(&instance, Limits::expansions(1_000));
/// let solution = result.solution().expect("agent 0 steps aside and comes back");
/// assert_eq!(first_conflict(&solution.paths), None);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn lacam<G: Graph>(instance: &Instance<G>, budget: impl Budget<Stats>) -> MapfResult {
    search(instance, false, 0, None, budget)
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
/// Once it has a plan, `LaCAM*` restarts now and then from the start configuration, as
/// `LaCAM3` does, which lets it leave a region of the search that no longer improves the
/// plan. The restarts are random; this function seeds them with `0`, so that a run is
/// reproducible. Use [`lacam_star_with`] for another seed.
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
    lacam_star_with(instance, LacamStarConfig::default(), budget)
}

/// The settings of [`lacam_star_with`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LacamStarConfig {
    /// The seed of the restarts: the same instance, configuration and budget give the same
    /// result. The default is `0`, the seed of [`lacam_star`].
    pub seed: u64,
}

/// [`lacam_star`] with the restarts seeded by `config`. Runs with different seeds explore
/// the configurations in different orders, so with a budget they can end with different
/// plans; each `Solved` plan is optimal for the sum of loss.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, LacamStarConfig, Limits, lacam_star_with};
///
/// let grid = Grid::new(3, 3);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(1, 2) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let config = LacamStarConfig { seed: 7 };
/// let result = lacam_star_with(&instance, config, Limits::expansions(100_000));
/// assert_eq!(result.solution().map(|solution| solution.sum_of_costs), Some(5));
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn lacam_star_with<G: Graph>(
    instance: &Instance<G>,
    config: LacamStarConfig,
    budget: impl Budget<Stats>,
) -> MapfResult {
    search(instance, true, config.seed, None, budget)
}

/// Finds a plan with Goal-Branching `LaCAM` ([`branching`]): [`lacam_star`] that gives the
/// agents in the way temporary goals when it gets stuck. Made for crowded maps with
/// bottlenecks, where most vertices hold an agent and `LaCAM*` runs in circles.
///
/// The outcomes and the counters are those of [`lacam_star`]; an expansion is again one call
/// of PIBT. Like it, the search is complete and optimal for the sum of loss if it ends
/// before its budget. Until it gets stuck it does the same as `LaCAM*`, but by default it breaks
/// ties at random ([`GbLacamConfig::hindrance`]). The first plan can cost more than the one of
/// `LaCAM*`. Memory grows with the configurations seen and with the distinct temporary goals,
/// each of which keeps its distance to every vertex.
///
/// This is [`gb_lacam_with`] with the settings of the paper ([`GbLacamConfig::default`]).
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, first_conflict, gb_lacam};
///
/// // Agents 0 and 2 swap the ends of a corridor with two pockets. Agent 1 rests in one of
/// // them, so they pass each other at the other one.
/// let grid = Grid::parse(&[".......", "@.@@@.@"]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 0), goal: grid.vertex(6, 0) },
///     Agent { start: grid.vertex(1, 1), goal: grid.vertex(1, 1) },
///     Agent { start: grid.vertex(6, 0), goal: grid.vertex(0, 0) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = gb_lacam(&instance, Limits::expansions(10_000));
/// let solution = result.solution().expect("the pockets are enough");
/// assert_eq!(first_conflict(&solution.paths), None);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn gb_lacam<G: Graph>(instance: &Instance<G>, budget: impl Budget<Stats>) -> MapfResult {
    gb_lacam_with(instance, GbLacamConfig::default(), budget)
}

/// [`gb_lacam`] with the settings `config`.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, GbLacamConfig, Grid, Instance, Limits, Outcome, gb_lacam_with};
///
/// let grid = Grid::new(3, 3);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(1, 2) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let config = GbLacamConfig { first_plan: true, ..GbLacamConfig::default() };
/// let result = gb_lacam_with(&instance, config, Limits::NONE);
/// assert!(matches!(result.outcome, Outcome::Feasible(_)));
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn gb_lacam_with<G: Graph>(
    instance: &Instance<G>,
    config: GbLacamConfig,
    budget: impl Budget<Stats>,
) -> MapfResult {
    search(instance, true, config.seed, Some(config), budget)
}

/// Once `LaCAM*` has a plan, each expansion except at the start node is replaced by a
/// restart from the start configuration with a chance of one in this many. Restarts once in 100 to 300 expansions
/// gave the cheapest plans at 1 s on the 32x32 benchmark maps, and a fixed period did worse
/// than random ones.
const RESTART_ONE_IN: usize = 100;

/// Runs `LaCAM` on `instance`, or `LaCAM*` if `optimize` is set, with Goal-Branching if
/// `branching` is given.
fn search<G: Graph>(
    instance: &Instance<G>,
    optimize: bool,
    seed: u64,
    branching: Option<GbLacamConfig>,
    mut budget: impl Budget<Stats>,
) -> MapfResult {
    let graph = Successors::new(instance.graph());
    let distances = Distances::new(&graph, instance.agents());
    let Some(start_distance) = distances.of_starts(instance.agents()) else {
        return MapfResult {
            outcome: Outcome::Unsolvable,
            stats: Stats::default(),
        };
    };

    let agents = instance.agents().len();
    let mut generator = Generator::new(&graph, &distances, agents);
    if let Some(config) = &branching {
        generator = generator.with_ties(config.ties());
    }

    let mut search = Search {
        instance,
        distances: &distances,
        generator,
        fixed: Vec::new(),
        optimize,
        two_way: optimize && (graph.is_undirected() || graph.is_symmetric()),
        nodes: Vec::new(),
        configs: Configs::new(agents),
        waiting: Rows::new(agents),
        orders: Rows::new(agents),
        low: LowLevel::new(),
        priorities: Priorities::new(start_distance),
        goal: None,
        stats: Stats::default(),
        random: Random::new(seed),
        branching: branching.map(|config| Branching::new(config, &graph)),
    };
    let start: Vec<Vertex> = instance.agents().iter().map(|agent| agent.start).collect();
    search.add(&start, None, Vec::new());
    let outcome = search.run(&mut budget);

    MapfResult {
        outcome,
        stats: search.stats,
    }
}

/// The index of a high-level node in [`Search::nodes`].
type NodeId = usize;

/// A link of `LaCAM*` from one high-level node to another: the step between their
/// configurations.
#[derive(Debug, Clone, Copy)]
struct Edge {
    /// The node the step leads to.
    to: NodeId,
    /// The loss of the step, kept so that rewiring does not compute it again.
    loss: u64,
}

/// A high-level node: a configuration and its low-level queue. Its configuration, waiting
/// counts and order are in [`Search`], at its [`NodeId`], and its low-level nodes in
/// [`Search::low`]: a search can have hundreds of thousands of nodes, and to free several
/// allocations for each would take long after the budget ends.
#[derive(Debug)]
struct Node {
    /// The node on the cheapest known way from the start; `None` for the start. For
    /// `LaCAM`, the node this one was first generated from.
    parent: Option<NodeId>,
    /// The sum of loss of the cheapest known way from the start.
    g: u64,
    /// A lower bound of the sum of loss from here to the goals: the sum of the agents'
    /// distances to their goals.
    h: u64,
    /// The nodes of the successors generated from this one. Kept only by `LaCAM*`, in an
    /// allocation of its own, since rewiring reads them often and needs them side by side.
    neighbors: Vec<Edge>,
    /// The low-level nodes not expanded yet, in [`Search::low`].
    queue: Queue,
}

/// The state of one `LaCAM` run.
struct Search<'a, G> {
    /// The instance being solved.
    instance: &'a Instance<G>,
    /// Distances to each agent's goal, indexed by agent.
    distances: &'a Distances,
    /// Generates successor configurations.
    generator: Generator<'a>,
    /// Scratch for the fixed moves of a low-level node.
    fixed: Vec<Fixed>,
    /// `true` for `LaCAM*`, `false` for `LaCAM`.
    optimize: bool,
    /// `true` for `LaCAM*` on a graph where every edge has its reverse. Then the reverse
    /// of every step between configurations is a valid step at the same loss, and a new
    /// node is linked back to its parent too, which gives the rewiring more ways.
    two_way: bool,
    /// Every high-level node, indexed by [`NodeId`].
    nodes: Vec<Node>,
    /// The configuration of each node, and the node of each configuration seen.
    configs: Configs,
    /// [`Priorities::waiting`] at each node.
    waiting: Rows<u64>,
    /// Every agent by decreasing priority at each node: the order in which the low level
    /// fixes moves.
    orders: Rows<AgentId>,
    /// The low-level nodes of all nodes, also the expanded ones.
    low: LowLevel,
    /// The priorities at the node added last.
    priorities: Priorities,
    /// The node of the goal configuration, once seen.
    goal: Option<NodeId>,
    /// Counters reported in [`MapfResult::stats`].
    stats: Stats,
    /// Decides the restarts of `LaCAM*` and draws the temporary goals of Goal-Branching.
    random: Random,
    /// The state of Goal-Branching; `None` without it.
    branching: Option<Branching<'a>>,
}

impl<G: Graph> Search<'_, G> {
    /// Runs the depth-first search to its end. The start node must exist.
    fn run(&mut self, budget: &mut impl Budget<Stats>) -> Outcome {
        let mut stack = Vec::from([0]);
        while let Some(&id) = stack.last() {
            if self.goal.is_none() && all_at_goals(self.configs.get(id), self.instance.agents()) {
                self.goal = Some(id);
                if !self.optimize {
                    break;
                }

                let stops = self
                    .branching
                    .as_ref()
                    .is_some_and(Branching::stops_at_first_plan);
                if stops {
                    return Outcome::Feasible(Solution::new(self.paths_to(id)));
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

            if self.restarts_now(id) {
                stack.push(0);
                continue;
            }

            if self.try_branch(id, &mut stack) {
                continue;
            }

            let Some(low) = self.low.pop(&mut self.nodes[id].queue) else {
                continue;
            };

            self.stats.expanded += 1;
            self.queue_children(id, low);
            self.visit_successor(id, low, &mut stack);
        }

        self.goal.map_or(Outcome::Unsolvable, |goal| {
            Outcome::Solved(Solution::new(self.paths_to(goal)))
        })
    }

    /// Generates the successor of node `id` with the moves of its low-level node `low`
    /// fixed and pushes its node on `stack`. If the search gets stuck there and
    /// Goal-Branching has branches to try, node `id` goes on top again.
    fn visit_successor(&mut self, id: NodeId, low: LowId, stack: &mut Vec<NodeId>) {
        self.aim_at_holds(id, None);
        let order = self.orders.get(id);
        self.low.fixed_moves(low, order, &mut self.fixed);
        let here = self.configs.get(id);
        let Some(config) = self.generator.step(here, order, &self.fixed) else {
            return;
        };

        let branches = self.fixed.is_empty() && self.queue_branches(id, &config);
        self.insert(id, &config, None, stack);
        if branches && config != self.configs.get(id) {
            stack.push(id);
        }
    }

    /// Pushes the node of `config`, a successor of node `id`, on `stack`: a new node that
    /// inherits the temporary goals of `id` and the one of `branch`, if given, or a known one
    /// if it may still lead to a cheaper plan. For `LaCAM*`, a known node is first linked to
    /// `id` and the costs are rewired.
    fn insert(
        &mut self,
        id: NodeId,
        config: &[Vertex],
        branch: Option<Hold>,
        stack: &mut Vec<NodeId>,
    ) {
        let Some(known) = self.configs.find(config) else {
            let holds = self.inherited(id, branch, config);
            let new = self.add(config, Some(id), holds);
            stack.push(new);
            return;
        };

        if self.optimize {
            self.link(id, known, stack);
        }

        if self.may_improve(known) {
            stack.push(known);
        }
    }

    /// Queues one child of low-level node `low` of node `id` per move of the next agent in
    /// the order: to its own vertex or a neighbour. Nothing if every agent has a fixed move.
    fn queue_children(&mut self, id: NodeId, low: LowId) {
        let Some(&agent) = self.orders.get(id).get(self.low.depth(low)) else {
            return;
        };

        let here = self.configs.get(id)[agent];
        let queue = &mut self.nodes[id].queue;
        self.low.push_child(queue, low, here);
        self.instance
            .graph()
            .neighbors(here, |next| self.low.push_child(queue, low, next));
    }

    /// Adds the node of `config`, new, reached from `parent`, with the temporary goals
    /// `holds`, and returns its id.
    fn add(&mut self, config: &[Vertex], parent: Option<NodeId>, holds: Vec<Hold>) -> NodeId {
        let id = self.configs.add(config);
        if let Some(parent) = parent {
            self.priorities.resume(self.waiting.get(parent));
        }

        let mut order = self.priorities.update(config, self.instance.agents());
        holders_first(&mut order, &holds);
        self.orders.push(&order);
        self.waiting.push(self.priorities.waiting());

        let loss = parent.map_or(0, |parent| self.loss(self.configs.get(parent), config));
        let mut node = Node {
            parent,
            g: parent.map_or(0, |parent| self.nodes[parent].g + loss),
            h: self.lower_bound(config),
            neighbors: Vec::new(),
            queue: self.low.root(),
        };
        if let Some(parent) = parent.filter(|_| self.optimize) {
            self.nodes[parent].neighbors.push(Edge { to: id, loss });
            if self.two_way {
                node.neighbors.push(Edge { to: parent, loss });
            }
        }

        if let Some(branching) = &mut self.branching {
            branching.add(parent, node.h, holds);
        }

        self.nodes.push(node);
        self.stats.generated += 1;

        id
    }

    /// Each agent's path along the parents from the start node to node `id`, trimmed of
    /// trailing waits at its goal.
    fn paths_to(&self, id: NodeId) -> Vec<Path> {
        let mut configs = Vec::new();
        let mut current = Some(id);
        while let Some(id) = current {
            configs.push(self.configs.get(id));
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

    /// PIBT livelocks on a ring where an agent at its goal blocks the other agent's
    /// shortest way (`pibt::tests::can_livelock`); `LaCAM` finds the plan.
    #[test]
    fn solves_where_pibt_livelocks() {
        let grid = Grid::parse(&["...", ".@.", "..."]);
        let agents = vec![Agent { start: 0, goal: 0 }, Agent { start: 1, goal: 3 }];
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

    /// In a corridor with a pocket two agents pass each other. `LaCAM`'s first plan costs
    /// 8; `LaCAM*` proves a plan of 6 optimal.
    #[test]
    fn lacam_star_improves_the_first_plan() {
        let grid = Grid::parse(&["....", "@.@@"]);
        let agents = vec![Agent { start: 0, goal: 1 }, Agent { start: 2, goal: 0 }];
        let instance = Instance::new(grid, agents).expect("valid");

        let first = lacam(&instance, Limits::expansions(100_000));
        let best = lacam_star(&instance, Limits::expansions(100_000));

        assert_solved(&instance, &best);
        assert_eq!(first.solution().map(|s| s.sum_of_costs), Some(8));
        assert_eq!(best.solution().map(|s| s.sum_of_costs), Some(6));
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
