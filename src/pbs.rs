//! Priority-based search ([`pbs`], Ma et al. 2019, and [`pbs_lazy`], after Signorile et
//! al. 2026): a depth-first search over partial priority orders between agents.
//!
//! Each node holds a partial order (as its transitive closure) and one path per agent
//! that is cheapest given the paths of all agents above it, which are moving obstacles.
//! For the earliest conflict between agents `a` and `b`, the node gets two children, "`a`
//! above `b`" and "`b` above `a`". A child replans the newly lower agent, then, from the top
//! down, every agent below it that now conflicts with an agent above it.
//!
//! [`pbs`] replans both children when it expands a node and explores the one that is
//! cheaper for the [`Objective`] first. [`pbs_lazy`] replans a child only when it pops it
//! from the stack, so a sibling that the search never comes back to costs no low-level
//! search. It cannot compare costs, so it explores first the child with fewer agents to
//! replan: the new lower agent and the agents below it.
//!
//! ```mermaid
//! flowchart TD
//!     root[plan every agent alone] -->|an agent has no path| unsolvable[Unsolvable]
//!     root --> pop[pop the top of the stack]
//!     pop -->|stack empty| exhausted[Exhausted]
//!     pop --> conflict{earliest conflict?}
//!     conflict -->|none| solved[Solved]
//!     conflict --> budget{budget exhausted?}
//!     budget -->|yes| limit[LimitReached]
//!     budget -->|no| split[two children: one agent above the other, replan below]
//!     split -->|pbs: replan both, push the dearer, then the cheaper| pop
//!     split -->|pbs_lazy: push both unplanned, fewer agents to replan on top| pop
//!     pop -.->|pbs_lazy: replan the popped child, skip it if an agent has no path| conflict
//! ```

use alloc::collections::BTreeSet;
use alloc::rc::Rc;
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Reverse;

use heuristic_search::{Budget, Stats};

use crate::conflict::{Conflict, first_conflict};
use crate::constraint::ConstraintSet;
use crate::graph::Graph;
use crate::instance::{AgentId, Instance};
use crate::low_level::{distance_tables, plan};
use crate::path::{Objective, Path, makespan, sum_of_costs};
use crate::reservation::reserve;
use crate::solution::{MapfResult, Outcome, Solution};

/// Finds a conflict-free plan with priority-based search, aiming at a low `objective`
/// value.
///
/// The objective decides which child is explored first: the one with the lower objective
/// value, ties broken by the other objective. Each agent's path is still the cheapest one
/// given the agents above it.
///
/// PBS is fast but neither optimal nor complete: it can return a plan dearer than the
/// optimum, and it can give up ([`Outcome::Exhausted`]) on a solvable instance. It proves
/// unsolvability ([`Outcome::Unsolvable`]) only when an agent cannot reach its goal even
/// alone.
///
/// `budget` is asked before every expansion; [`MapfResult::stats`] counts expanded nodes in
/// [`Stats::expanded`] and nodes whose replanning succeeded (the root included) in
/// [`Stats::generated`].
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, Objective, pbs, first_conflict};
///
/// let grid = Grid::parse(&["@.@", "...", "@.@"]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(1, 2) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = pbs(&instance, Objective::SumOfCosts, Limits::expansions(100));
/// let solution = result.solution().expect("one agent goes first");
/// assert_eq!(first_conflict(&solution.paths), None);
/// assert_eq!(solution.sum_of_costs, 5);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn pbs<G: Graph>(
    instance: &Instance<G>,
    objective: Objective,
    budget: impl Budget<Stats>,
) -> MapfResult {
    search(instance, ChildOrder::Cheaper(objective), budget)
}

/// Finds a conflict-free plan with priority-based search that replans a child node only
/// when the search explores it (lazy child generation, as in Lazy-CPBS by Signorile et al.
/// 2026).
///
/// [`pbs`] replans both children of a node to explore the cheaper one first. This variant
/// does not plan a child before it pops it, and explores first the child with fewer agents
/// to replan. It does fewer low-level searches per expansion, but its plans are usually
/// dearer, and it can need more expansions. Which variant is faster depends on the
/// instance: lazy generation pays off when replanning is expensive, as with many agents
/// on large maps.
///
/// The guarantees are those of [`pbs`]: neither optimal nor complete, and
/// [`Outcome::Unsolvable`] only when an agent cannot reach its goal even alone.
///
/// `budget` is asked before every expansion; [`MapfResult::stats`] counts expanded nodes in
/// [`Stats::expanded`] and nodes whose replanning succeeded (the root included) in
/// [`Stats::generated`].
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, pbs_lazy, first_conflict};
///
/// let grid = Grid::parse(&["@.@", "...", "@.@"]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) },
///     Agent { start: grid.vertex(1, 0), goal: grid.vertex(1, 2) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let result = pbs_lazy(&instance, Limits::expansions(100));
/// let solution = result.solution().expect("one agent goes first");
/// assert_eq!(first_conflict(&solution.paths), None);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn pbs_lazy<G: Graph>(instance: &Instance<G>, budget: impl Budget<Stats>) -> MapfResult {
    search(instance, ChildOrder::FewerToReplan, budget)
}

/// Runs PBS on `instance` with children explored in `order`.
fn search<G: Graph>(
    instance: &Instance<G>,
    order: ChildOrder,
    mut budget: impl Budget<Stats>,
) -> MapfResult {
    let mut search = Search {
        instance,
        order,
        distances: distance_tables(instance.graph(), instance.agents()),
        stats: Stats::default(),
    };
    let outcome = search.run(&mut budget);

    MapfResult {
        outcome,
        stats: search.stats,
    }
}

/// Which child of a node the search explores first, and when it replans the children.
#[derive(Debug, Clone, Copy)]
enum ChildOrder {
    /// Replan both children at expansion; the one with the lower objective value first,
    /// ties broken by the other objective ([`pbs`]).
    Cheaper(Objective),
    /// Replan a child only when it is popped; the one with fewer agents to replan first
    /// ([`pbs_lazy`]).
    FewerToReplan,
}

/// One node of the priority tree.
#[derive(Debug, Clone)]
struct Node {
    /// `higher[a]` is every agent with priority over `a`, transitively. Acyclic: no agent
    /// is above itself.
    higher: Vec<BTreeSet<AgentId>>,
    /// One path per agent, cheapest given the paths of the agents above it.
    paths: Vec<Path>,
}

/// An entry of the search stack: a planned node, or a child not replanned yet.
#[derive(Debug)]
enum Pending {
    /// A node whose paths are planned.
    Planned(Node),
    /// `parent` with `high` above `low`, its paths not yet replanned.
    Child {
        /// The node the child refines, shared with its sibling.
        parent: Rc<Node>,
        /// The agent that gains priority.
        high: AgentId,
        /// The agent that must avoid `high`.
        low: AgentId,
        /// `low` and every agent below it in `parent`: the agents that may be replanned.
        affected: Vec<AgentId>,
    },
}

impl Pending {
    /// The agents that replanning this entry may change; empty for a planned node.
    fn affected(&self) -> &[AgentId] {
        match self {
            Self::Planned(_) => &[],
            Self::Child { affected, .. } => affected,
        }
    }
}

/// The state of one PBS run.
struct Search<'a, G> {
    /// The instance being solved.
    instance: &'a Instance<G>,
    /// When the children are replanned, and which one is explored first.
    order: ChildOrder,
    /// Distances to each agent's goal, indexed by agent.
    distances: Vec<Vec<Option<u32>>>,
    /// Counters reported in [`MapfResult::stats`].
    stats: Stats,
}

impl<G: Graph> Search<'_, G> {
    /// Runs the depth-first search to its end.
    fn run(&mut self, budget: &mut impl Budget<Stats>) -> Outcome {
        let Some(root) = self.root() else {
            return Outcome::Unsolvable;
        };

        self.stats.generated += 1;
        let mut stack = Vec::from([Pending::Planned(root)]);
        while let Some(pending) = stack.pop() {
            let Some(node) = self.materialize(pending) else {
                continue;
            };

            let Some(conflict) = first_conflict(&node.paths) else {
                return Outcome::Solved(Solution::new(node.paths));
            };

            if budget.exhausted(&self.stats) {
                return Outcome::LimitReached;
            }

            self.stats.expanded += 1;
            let children = self.children(node, conflict);
            stack.extend(children);
        }

        Outcome::Exhausted
    }

    /// The root: every agent planned alone, no priorities. `None` if an agent has no path.
    fn root(&self) -> Option<Node> {
        let count = self.instance.agents().len();
        let paths = (0..count)
            .map(|agent| self.replan(agent, &[]))
            .collect::<Option<Vec<_>>>()?;

        Some(Node {
            higher: vec![BTreeSet::new(); count],
            paths,
        })
    }

    /// The children of `node` that resolve `conflict`, in stack order: the one to explore
    /// first last. A child whose order contradicts `node`'s is left out, and so is, for
    /// [`ChildOrder::Cheaper`], one whose replanning fails.
    fn children(&mut self, node: Node, conflict: Conflict) -> Vec<Pending> {
        let mut children = unplanned_children(&Rc::new(node), conflict);
        match self.order {
            ChildOrder::FewerToReplan => {
                children.sort_by_key(|child| Reverse(child.affected().len()));

                children
            }
            ChildOrder::Cheaper(objective) => {
                let mut planned: Vec<Node> = children
                    .into_iter()
                    .filter_map(|child| self.materialize(child))
                    .collect();
                planned.sort_by_key(|child| Reverse(cost(objective, &child.paths)));

                planned.into_iter().map(Pending::Planned).collect()
            }
        }
    }

    /// The node `pending` stands for, replanned if it is a child not planned yet; `None` if
    /// an agent has no path under its priorities. Counts a successful replanning in
    /// [`Stats::generated`].
    fn materialize(&mut self, pending: Pending) -> Option<Node> {
        let (parent, high, low, affected) = match pending {
            Pending::Planned(node) => return Some(node),
            Pending::Child {
                parent,
                high,
                low,
                affected,
            } => (parent, high, low, affected),
        };

        let mut child = Rc::unwrap_or_clone(parent);
        let above: Vec<AgentId> = child.higher[high].iter().copied().chain([high]).collect();
        for &agent in &affected {
            child.higher[agent].extend(above.iter().copied());
        }

        self.replan_below(&mut child, low, affected)?;
        self.stats.generated += 1;

        Some(child)
    }

    /// Replans `low`, then, from the top down, each of `affected` (the agents at or below
    /// `low`) whose path conflicts with an agent above it. `None` if one has no path.
    fn replan_below(
        &self,
        node: &mut Node,
        low: AgentId,
        mut affected: Vec<AgentId>,
    ) -> Option<()> {
        // In a transitive closure, an agent above another has strictly fewer agents above
        // it, so this is a topological order.
        affected.sort_by_key(|&agent| node.higher[agent].len());

        for agent in affected {
            let higher: Vec<&Path> = node.higher[agent].iter().map(|&h| &node.paths[h]).collect();
            let collides = higher
                .iter()
                .any(|path| first_conflict(&[path.as_slice(), &node.paths[agent]]).is_some());
            if agent == low || collides {
                node.paths[agent] = self.replan(agent, &higher)?;
            }
        }

        Some(())
    }

    /// The cheapest path of `agent` that avoids the paths of `higher`, including where
    /// they stay at their goals for good.
    fn replan(&self, agent: AgentId, higher: &[&Path]) -> Option<Path> {
        let mut constraints = ConstraintSet::new();
        for path in higher {
            reserve(&mut constraints, agent, path, None);
        }

        plan(
            self.instance.graph(),
            self.instance.agents()[agent],
            &constraints,
            &self.distances[agent],
        )
    }
}

/// The children of `node` that resolve `conflict` by ordering its two agents, not planned
/// yet. A child whose order contradicts `node`'s is left out.
fn unplanned_children(node: &Rc<Node>, conflict: Conflict) -> Vec<Pending> {
    let (a, b) = conflict.agents();

    [(a, b), (b, a)]
        .into_iter()
        .filter(|&(high, low)| !node.higher[high].contains(&low))
        .map(|(high, low)| Pending::Child {
            affected: below_or_equal(&node.higher, low),
            parent: Rc::clone(node),
            high,
            low,
        })
        .collect()
}

/// The objective value of `paths`, then the other objective's.
fn cost(objective: Objective, paths: &[Path]) -> (u32, u32) {
    let (soc, makespan) = (sum_of_costs(paths), makespan(paths));

    match objective {
        Objective::SumOfCosts => (soc, makespan),
        Objective::Makespan => (makespan, soc),
    }
}

/// `low` and every agent below it in `higher`.
fn below_or_equal(higher: &[BTreeSet<AgentId>], low: AgentId) -> Vec<AgentId> {
    (0..higher.len())
        .filter(|&agent| agent == low || higher[agent].contains(&low))
        .collect()
}
