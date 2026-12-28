//! Multi-objective conflict-based search ([`mo_cbs`], Ren, Rathinam and Choset 2021,
//! arXiv:2101.03805): every cost-unique Pareto-optimal joint plan when each move and wait
//! costs a vector of `N` objectives.
//!
//! MO-CBS generalizes [`cbs`](crate::cbs()). The low level ([`low_level`]) returns all
//! cost-unique Pareto-optimal paths of one agent under its constraints, not one cheapest
//! path. The roots are every combination of the agents' unconstrained Pareto-optimal paths,
//! so the constraint tree becomes a forest. The high level pops nodes in lexicographic cost
//! order, which pops a node that no other open node dominates, and keeps the set `C` of
//! solution costs found so far. A node whose cost some element of `C` weakly dominates is
//! filtered. A conflict-free node adds its cost to `C`, which then drops what the new cost
//! dominates. The search ends only when the open list is empty; `C` is then the
//! Pareto-optimal front.
//!
//! ```mermaid
//! flowchart TD
//!     check{feasibility check proves no plan?} -->|yes| unsolvable[Unsolvable]
//!     check -->|no, or off| init[Pareto paths of every agent alone]
//!     init -->|an agent has none| unsolvable
//!     init --> roots[root nodes: all combinations, or one tree at a time]
//!     roots --> pop[pop the lexicographically cheapest node]
//!     pop -->|open list empty, next tree| roots
//!     pop -->|weakly dominated by a solution| pop
//!     pop --> conflict{chosen conflict?}
//!     conflict -->|none| record[add to the front, drop what it dominates]
//!     record --> pop
//!     conflict --> budget{budget exhausted?}
//!     budget -->|yes| limit[LimitReached]
//!     budget -->|no| split[two constraints; one child per combination of Pareto paths]
//!     split -->|bypass: same costs, fewer conflicts| pop
//!     split --> pop
//!     split -->|joint loop| merge[merge the two groups, plan them jointly]
//!     merge -->|no joint plan| unsolvable
//!     merge -->|new forest, same front| roots
//!     pop -->|all trees done| complete[Complete]
//! ```
//!
//! The paper's variants map onto [`MoCbsConfig`]: [`MoCbsConfig::tree_by_tree`] is the
//! `-t` variant, and [`LowLevel`] picks BOA*-st (`-b`, two objectives) or NAMOA*dr-st
//! (`-n`, any number). [`MoCbsConfig::improved`] adds the paper's feasibility check and,
//! beyond the paper, ICBS-style conflict prioritization, bypass and disjoint splitting
//! ([`split`]); none of them changes the front. Every configuration splits a conflict at
//! an agent's goal after its final arrival by target reasoning (Li et al. 2021).
//!
//! The search ends on every instance, whatever a wait costs. A branch that only delays a
//! conflict costs nothing more in an objective in which waiting is free, so the filter never
//! drops it. As CBS* does ([`cbs_star`](crate::cbs_star())), MO-CBS finds such a branch by its
//! joint loop ([`Partition::is_joint_loop`]). It then merges the groups of the two agents and
//! starts a new forest, but keeps the front. A merged group is planned over its joint states
//! ([`joint`]), so its agents cannot conflict with each other.
//!
//! Costs follow goal-stay, as everywhere in the crate: an agent pays for every move and
//! wait until its final arrival at its goal and nothing afterwards. With one objective and
//! unit costs, the front is the single optimal sum of costs.

mod joint;
mod low_level;
mod node;
mod split;

use alloc::collections::BTreeMap;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::RefCell;

use heuristic_search::{Budget, Stats};
use multiobjective_search::{Dominates, weakly_dominates};

use self::joint::{Member, pareto_plans};
use self::low_level::{Heuristic, Problem, pareto_paths};
use self::node::{Combinations, Node, ParetoSet, Plan, Seats};
use self::split::Restriction;
use crate::cbs::Splitting;
use crate::conflict::Conflict;
use crate::graph::{Graph, Vertex};
use crate::instance::{AgentId, Instance};
use crate::mstar::{MStarConfig, mstar_with};
use crate::partition::Partition;
use crate::path::{Objective, Path};
use crate::solution::Outcome;

/// Which multi-objective search the low level runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LowLevel {
    /// BOA*-st for two objectives (the paper's MO-CBS-b), NAMOA*dr-st otherwise.
    #[default]
    Auto,
    /// NAMOA*dr-st for any number of objectives (the paper's MO-CBS-n).
    NamoaDr,
}

/// How [`mo_cbs_with`] orders the high-level search, which low level it uses and which
/// improvements it applies.
///
/// Every configuration returns the same front; they differ in effort. The default is
/// [`MoCbsConfig::improved`], what [`mo_cbs`] uses.
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, MoCbsConfig, ParetoOutcome, mo_cbs_with};
///
/// // Two agents swap the ends of a corridor: no plan exists.
/// let grid = Grid::new(3, 1);
/// let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
/// let instance = Instance::new(grid, agents)?;
/// let costs = |_: usize, _: usize| [1, 1];
///
/// // The search proves it when it plans both agents jointly; the feasibility check proves it
/// // before the search.
/// let plain = mo_cbs_with(&instance, &costs, MoCbsConfig::plain(), Limits::NONE);
/// let improved = mo_cbs_with(&instance, &costs, MoCbsConfig::improved(), Limits::NONE);
///
/// assert_eq!(plain.outcome, ParetoOutcome::Unsolvable);
/// assert_eq!(improved.outcome, ParetoOutcome::Unsolvable);
/// assert_eq!(improved.stats.expanded, 0);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent on-off switches, each documented, as in CbsConfig"
)]
pub struct MoCbsConfig {
    /// Tree-by-tree expansion (MO-CBS-t): generate one root at a time and exhaust its tree
    /// before the next. Plain MO-CBS generates every root up front, which is the product
    /// of the agents' Pareto set sizes, and expands across all trees.
    pub tree_by_tree: bool,
    /// The single-agent multi-objective planner.
    pub low_level: LowLevel,
    /// Before the search, prove infeasible instances [`ParetoOutcome::Unsolvable`] (paper,
    /// Sec. VII-B): feasibility does not depend on the costs, so recursive M* with unit
    /// costs decides it, under the same budget with M*'s counters. If that budget runs out,
    /// the search goes on without the proof.
    pub feasibility_check: bool,
    /// Split cardinal conflicts first, then semi-cardinal ones, then the rest (earliest
    /// first within a class). A conflict is cardinal for an agent if every path of the
    /// agent's current Pareto set takes part in it.
    pub prioritize_conflicts: bool,
    /// Bypass: when a child's replanned agents each have a path of the parent's cost that
    /// leaves fewer conflicts, take those paths over instead of splitting.
    pub bypass: bool,
    /// How a conflict is split into children. [`Splitting::Disjoint`] constrains the agent
    /// for which the conflict is cardinal if only one is, else the conflict's first agent.
    pub splitting: Splitting,
}

impl MoCbsConfig {
    /// Plain MO-CBS, Alg. 1 of the paper: all roots up front, BOA* for two objectives, no
    /// improvements.
    #[must_use]
    pub const fn plain() -> Self {
        Self {
            tree_by_tree: false,
            low_level: LowLevel::Auto,
            feasibility_check: false,
            prioritize_conflicts: false,
            bypass: false,
            splitting: Splitting::Standard,
        }
    }

    /// MO-CBS-t, as in the paper: one tree at a time, BOA* for two objectives, no
    /// improvements.
    #[must_use]
    pub const fn tree_by_tree() -> Self {
        Self {
            tree_by_tree: true,
            ..Self::plain()
        }
    }

    /// MO-CBS-t with the feasibility check, conflict prioritization, bypass and disjoint
    /// splitting. What [`mo_cbs`] uses.
    #[must_use]
    pub const fn improved() -> Self {
        Self {
            tree_by_tree: true,
            low_level: LowLevel::Auto,
            feasibility_check: true,
            prioritize_conflicts: true,
            bypass: true,
            splitting: Splitting::Disjoint,
        }
    }
}

impl Default for MoCbsConfig {
    fn default() -> Self {
        Self::improved()
    }
}

/// One Pareto-optimal joint plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoSolution<const N: usize> {
    /// The conflict-free path of each agent, indexed by [`AgentId`], from its start to its
    /// goal, where it stays.
    pub paths: Vec<Path>,
    /// The sum over agents of the cost vectors of their moves and waits up to their final
    /// arrival.
    pub cost: [u32; N],
}

/// How an [`mo_cbs`] run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ParetoOutcome {
    /// The front is the complete Pareto-optimal front: one plan per Pareto-optimal cost
    /// vector.
    Complete,
    /// Proven unsolvable: by the feasibility check, because an agent cannot reach its goal
    /// even alone, because a merged group has no joint plan, or because the search ran out of
    /// nodes without a solution.
    Unsolvable,
    /// The [`Budget`] stopped the search. The front holds the conflict-free plans found so
    /// far, mutually non-dominated, but a later plan might have dominated some of them, and
    /// cost vectors may be missing.
    LimitReached,
}

/// The result of an [`mo_cbs`] run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParetoResult<const N: usize> {
    /// How the run ended.
    pub outcome: ParetoOutcome,
    /// The plans found, sorted lexicographically by cost, at most one per cost vector.
    /// Empty unless a solution was found.
    pub front: Vec<ParetoSolution<N>>,
    /// High-level counters: expanded (split) nodes, bypasses included, and the expansions of
    /// joint plans of merged groups, in [`Stats::expanded`], and created nodes (roots and children, filtered or not) in
    /// [`Stats::generated`]. The feasibility check's counters are not included.
    pub stats: Stats,
}

/// [`mo_cbs_with`] with [`MoCbsConfig::improved`]: every Pareto-optimal plan of
/// `instance`.
///
/// `costs(from, to)` is the cost vector of a move along the edge `from -> to`, and
/// `costs(v, v)` the cost of waiting at `v`. See [`mo_cbs_with`] for the requirements.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, ParetoOutcome, first_conflict, mo_cbs};
///
/// // Time and risk: every step takes 1 time unit; entering the middle row is risky.
/// let grid = Grid::new(3, 3);
/// let risk = |to: usize| if grid.cell(to).1 == 1 { 5 } else { 1 };
/// let costs = |_from: usize, to: usize| [1, risk(to)];
/// let agents = vec![Agent { start: grid.vertex(0, 1), goal: grid.vertex(2, 1) }];
/// let instance = Instance::new(grid.clone(), agents)?;
///
/// let result = mo_cbs(&instance, &costs, Limits::expansions(1_000));
///
/// assert_eq!(result.outcome, ParetoOutcome::Complete);
/// let costs: Vec<_> = result.front.iter().map(|plan| plan.cost).collect();
/// assert_eq!(costs, [[2, 10], [4, 8]]); // straight through, or around the risky row
/// assert!(result.front.iter().all(|plan| first_conflict(&plan.paths).is_none()));
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn mo_cbs<G: Graph, const N: usize>(
    instance: &Instance<G>,
    costs: &impl Fn(Vertex, Vertex) -> [u32; N],
    budget: impl Budget<Stats>,
) -> ParetoResult<N> {
    mo_cbs_with(instance, costs, MoCbsConfig::improved(), budget)
}

/// Multi-objective CBS: every cost-unique Pareto-optimal plan of `instance` under the
/// vector costs `costs`, shared by all agents (see [`mo_cbs`]), searched as `config` says.
///
/// Cost components may be zero, for example where a wait is free. The search ends on every
/// instance, solvable or not: when a conflict only comes back later, it plans the agents
/// involved jointly from then on. That takes time and memory exponential in the number of
/// these agents, so pass a budget for large instances. Sums must fit in `u32`.
///
/// `budget` is asked before every high-level expansion, before every root of plain
/// MO-CBS, and inside the low level, before its first expansion and every 256 after, or
/// before every expansion of a joint plan; a
/// stop there ends the run with [`ParetoOutcome::LimitReached`]. The low level sees the
/// counters of the completed high-level expansions, so a [`Limits`](crate::Limits) budget
/// never stops it early, and `Limits::expansions(n)` lets a run of `n` expansions
/// complete, while a deadline or a cancellation flag in a closure stops it at once. With
/// [`MoCbsConfig::feasibility_check`], the check gets the budget first, with M*'s
/// counters.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, MoCbsConfig, cbs, mo_cbs_with, Objective};
///
/// // With one objective and unit costs MO-CBS is CBS.
/// let grid = Grid::parse(&["...", "@.@"]);
/// let agents = vec![
///     Agent { start: grid.vertex(0, 0), goal: grid.vertex(2, 0) },
///     Agent { start: grid.vertex(2, 0), goal: grid.vertex(0, 0) },
/// ];
/// let instance = Instance::new(grid, agents)?;
///
/// let unit = |_: usize, _: usize| [1];
/// let front = mo_cbs_with(&instance, &unit, MoCbsConfig::plain(), Limits::NONE).front;
/// let optimum = cbs(&instance, Objective::SumOfCosts, Limits::NONE);
///
/// assert_eq!(front.len(), 1);
/// assert_eq!(front[0].cost, [optimum.solution().expect("solvable").sum_of_costs]);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn mo_cbs_with<G: Graph, const N: usize>(
    instance: &Instance<G>,
    costs: &impl Fn(Vertex, Vertex) -> [u32; N],
    config: MoCbsConfig,
    budget: impl Budget<Stats>,
) -> ParetoResult<N> {
    mo_cbs_per_agent(instance, &|_, from, to| costs(from, to), config, budget)
}

/// [`mo_cbs_with`] with one cost function per agent: `costs(agent, from, to)` is what the
/// move (or, if `from == to`, the wait) costs `agent`.
///
/// # Examples
///
/// ```
/// use mapf_search::{AdjacencyList, Agent, Instance, Limits, MoCbsConfig, mo_cbs_per_agent};
///
/// // A diamond with an upper and a lower route: agent 0 finds the upper one cheap, any
/// // other agent the lower one.
/// let graph = AdjacencyList::undirected(4, &[(0, 1), (1, 3), (0, 2), (2, 3)]);
/// let agents = vec![Agent { start: 0, goal: 3 }];
/// let instance = Instance::new(graph, agents)?;
/// let costs = |agent: usize, from: usize, to: usize| {
///     let upper = from == 1 || to == 1;
///     if upper == (agent == 0) { [1, 1] } else { [2, 2] }
/// };
///
/// let result = mo_cbs_per_agent(&instance, &costs, MoCbsConfig::improved(), Limits::NONE);
/// assert_eq!(result.front[0].paths[0], [0, 1, 3]);
/// assert_eq!(result.front[0].cost, [2, 2]);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn mo_cbs_per_agent<G: Graph, const N: usize>(
    instance: &Instance<G>,
    costs: &impl Fn(AgentId, Vertex, Vertex) -> [u32; N],
    config: MoCbsConfig,
    mut budget: impl Budget<Stats>,
) -> ParetoResult<N> {
    let mut search = Search::new(instance, costs, config, &mut budget);
    let outcome = search.run();
    let mut front = search.front;
    front.sort_by_key(|plan| plan.cost);

    ParetoResult {
        outcome,
        front,
        stats: search.stats,
    }
}

/// Why the search stops before its open list is empty.
enum Stop {
    /// The budget is exhausted.
    LimitReached,
    /// A group has no joint plan, so the instance is unsolvable.
    Unsolvable,
}

/// How the work on the open nodes went on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    /// The open list is as the search left it.
    Continued,
    /// Two groups merged: the open list is empty and the search starts from new roots.
    Merged,
}

/// A child of a split, before its nodes are built: its constraints and the new Pareto set
/// of each group it replans.
struct Child<const N: usize> {
    /// The parent's constraints plus the new one.
    constraints: Vec<Restriction>,
    /// The replanned groups with their Pareto sets under [`Child::constraints`]; none
    /// empty.
    replanned: Vec<(usize, ParetoSet<N>)>,
}

/// The state of one MO-CBS run.
struct Search<'a, G, F, const N: usize> {
    /// The instance being solved.
    instance: &'a Instance<G>,
    /// The cost vector of each move and wait, per agent.
    costs: &'a F,
    /// Expansion order, low level and improvements.
    config: MoCbsConfig,
    /// The low-level heuristic of each agent.
    heuristics: Vec<Heuristic<N>>,
    /// Which agents are planned together, each group with its Pareto set without
    /// constraints once it is known.
    partition: Partition<ParetoSet<N>>,
    /// The caller's budget, shared with the low level's interrupt hook.
    budget: RefCell<&'a mut dyn Budget<Stats>>,
    /// The open nodes by cost, then creation order: lexicographically smallest first.
    open: BTreeMap<([u32; N], u64), Node<N>>,
    /// The solutions found so far (the paper's `C`), mutually non-dominated, at most one
    /// per cost vector.
    front: Vec<ParetoSolution<N>>,
    /// Counters reported in [`ParetoResult::stats`].
    stats: Stats,
}

impl<'a, G: Graph, F: Fn(AgentId, Vertex, Vertex) -> [u32; N], const N: usize> Search<'a, G, F, N> {
    /// Prepares a run: computes the heuristic tables.
    fn new(
        instance: &'a Instance<G>,
        costs: &'a F,
        config: MoCbsConfig,
        budget: &'a mut dyn Budget<Stats>,
    ) -> Self {
        let graph = instance.graph();
        let heuristics = instance
            .agents()
            .iter()
            .enumerate()
            .map(|(id, agent)| Heuristic::new(graph, &|u, v| costs(id, u, v), agent.goal))
            .collect();

        Self {
            instance,
            costs,
            config,
            heuristics,
            partition: Partition::singletons(instance.agents().len()),
            budget: RefCell::new(budget),
            open: BTreeMap::new(),
            front: Vec::new(),
            stats: Stats::default(),
        }
    }

    /// Runs the search to its end (Alg. 1 of the paper).
    fn run(&mut self) -> ParetoOutcome {
        if self.config.feasibility_check && self.is_proven_infeasible() {
            return ParetoOutcome::Unsolvable;
        }

        loop {
            match self.run_forest() {
                Ok(Progress::Merged) => {}
                Ok(Progress::Continued) if self.front.is_empty() => {
                    return ParetoOutcome::Unsolvable;
                }
                Ok(Progress::Continued) => return ParetoOutcome::Complete,
                Err(Stop::Unsolvable) => return ParetoOutcome::Unsolvable,
                Err(Stop::LimitReached) => return ParetoOutcome::LimitReached,
            }
        }
    }

    /// Searches the forest of the current groups until every tree is done or two groups
    /// merge. The front carries over: its plans stay valid, whatever the groups are.
    fn run_forest(&mut self) -> Result<Progress, Stop> {
        let mut roots = self.roots()?;

        if !self.config.tree_by_tree {
            // The roots after a merge belong to its last expansion, so that a budget of
            // exactly the expansions a run needs lets it complete.
            let mut completed = self.stats;
            completed.expanded = completed.expanded.saturating_sub(1);

            for root in roots.by_ref() {
                if self.budget.borrow_mut().exhausted(&completed) {
                    return Err(Stop::LimitReached);
                }

                self.push(root);
            }
        }

        loop {
            if self.run_open()? == Progress::Merged {
                return Ok(Progress::Merged);
            }

            let Some(root) = roots.next() else {
                return Ok(Progress::Continued);
            };
            self.push(root);
        }
    }

    /// Returns `true` if recursive M* proves that no conflict-free plan exists. M* gets
    /// the budget with its own counters.
    fn is_proven_infeasible(&self) -> bool {
        let config = MStarConfig::recursive(Objective::SumOfCosts);
        let budget = |stats: &Stats| self.budget.borrow_mut().exhausted(stats);

        mstar_with(self.instance, config, budget).outcome == Outcome::Unsolvable
    }

    /// Returns `true` if the budget says stop, given the high-level counters.
    fn is_exhausted(&self) -> bool {
        self.budget.borrow_mut().exhausted(&self.stats)
    }

    /// The root nodes of the current groups.
    fn roots(&mut self) -> Result<Combinations<N>, Stop> {
        let mut sets = Vec::with_capacity(self.partition.len());
        for group in 0..self.partition.len() {
            let known = self.partition.plan(group).map(Rc::clone);
            let set = if let Some(set) = known {
                set
            } else {
                let members = self.partition.members(group).to_vec();
                self.replan(&members, &[])?
            };
            if set.is_empty() {
                return Err(Stop::Unsolvable);
            }

            self.partition.set_plan(group, Rc::clone(&set));
            sets.push(set);
        }

        Ok(Combinations::roots(self.seats(), sets))
    }

    /// Where each agent finds its path in the plan of its group.
    fn seats(&self) -> Seats {
        let mut seats = alloc::vec![(0, 0); self.instance.agents().len()];
        for group in 0..self.partition.len() {
            for (position, &agent) in self.partition.members(group).iter().enumerate() {
                seats[agent] = (group, position);
            }
        }

        Seats::from(seats)
    }

    /// Pops and handles open nodes until the open list is empty or two groups merge.
    fn run_open(&mut self) -> Result<Progress, Stop> {
        while let Some((_, node)) = self.open.pop_first() {
            if self.is_filtered(&node.cost) {
                continue;
            }

            let Some(conflict) = split::choose(&node, self.config.prioritize_conflicts) else {
                self.record(&node);
                continue;
            };

            if self.is_exhausted() {
                return Err(Stop::LimitReached);
            }

            if self.expand(&node, conflict)? == Progress::Merged {
                return Ok(Progress::Merged);
            }
        }

        Ok(Progress::Continued)
    }

    /// Returns `true` if a solution found so far weakly dominates `cost` (the paper's
    /// Filter): such a node cannot lead to a new Pareto-optimal cost vector.
    fn is_filtered(&self, cost: &[u32; N]) -> bool {
        self.front
            .iter()
            .any(|plan| weakly_dominates(&plan.cost, cost))
    }

    /// Adds the conflict-free `node` to the front and drops the solutions its cost
    /// dominates (the paper's Update).
    fn record(&mut self, node: &Node<N>) {
        self.front.retain(|plan| !node.cost.dominates(&plan.cost));
        self.front.push(ParetoSolution {
            paths: node.paths.iter().map(|path| path.to_vec()).collect(),
            cost: node.cost,
        });
    }

    /// Splits `conflict` of `node` and opens the children: one node per combination of
    /// the replanned groups' Pareto plans, or, with bypass, `node` with better paths. If the
    /// split only delays the conflict, merges the groups of its two agents instead.
    fn expand(&mut self, node: &Node<N>, conflict: Conflict) -> Result<Progress, Stop> {
        let mut children = Vec::new();
        for constraint in split::constraints(node, conflict, self.config.splitting) {
            if let Some(child) = self.child(node, constraint)? {
                children.push(child);
            }
        }

        // Counted only now, so that the low level's budget checks see completed expansions.
        self.stats.expanded += 1;

        if self.config.bypass {
            if let Some(adopted) = children.iter().find_map(|child| split::bypass(node, child)) {
                self.push(adopted);
                return Ok(Progress::Continued);
            }
        }

        let is_loop = self
            .partition
            .is_joint_loop(&node.splits, &node.paths, &conflict);
        if is_loop && !children.is_empty() {
            self.merge(&conflict)?;
            return Ok(Progress::Merged);
        }

        for child in children {
            for grandchild in Combinations::children(node, conflict, child) {
                self.push(grandchild);
            }
        }

        Ok(Progress::Continued)
    }

    /// Merges the groups of the two agents of `conflict`, plans them jointly and empties the
    /// open list. The groups are always different: a joint plan has no conflict inside its
    /// group.
    fn merge(&mut self, conflict: &Conflict) -> Result<(), Stop> {
        let (a, b) = conflict.agents();
        debug_assert!(
            !self.partition.group(a).contains(&b),
            "a joint plan has no conflict inside its group"
        );

        let members = self.partition.union(a, b);
        let set = self.replan(&members, &[])?;
        self.partition.merge(members, set);
        self.open.clear();

        Ok(())
    }

    /// The child of `node` with `constraint` added; `None` if a group it replans has no
    /// plan.
    ///
    /// A negative constraint replans its agent. A positive one keeps its agent's path,
    /// which takes part in the conflict and so meets it, and replans every other agent
    /// whose path breaks what it implies for them. An agent is replanned with its group.
    fn child(&mut self, node: &Node<N>, constraint: Restriction) -> Result<Option<Child<N>>, Stop> {
        let mut constraints = node.constraints.clone();
        constraints.push(constraint);

        let mut replanned = Vec::new();
        for group in self.partition.groups_of(&constraint.affected(&node.paths)) {
            let members = self.partition.members(group).to_vec();
            let set = self.replan(&members, &constraints)?;
            if set.is_empty() {
                return Ok(None);
            }

            replanned.push((group, set));
        }

        Ok(Some(Child {
            constraints,
            replanned,
        }))
    }

    /// The Pareto-optimal plans of the group `members` under `constraints`.
    fn replan(
        &mut self,
        members: &[AgentId],
        constraints: &[Restriction],
    ) -> Result<ParetoSet<N>, Stop> {
        match *members {
            [agent] => self.replan_agent(agent, constraints),
            _ => self.replan_group(members, constraints),
        }
    }

    /// The Pareto-optimal paths of `agent` under `constraints`.
    fn replan_agent(
        &self,
        agent: AgentId,
        constraints: &[Restriction],
    ) -> Result<ParetoSet<N>, Stop> {
        let costs = |from, to| (self.costs)(agent, from, to);
        let problem = Problem {
            graph: self.instance.graph(),
            costs: &costs,
            agent: self.instance.agents()[agent],
            heuristic: &self.heuristics[agent],
            low_level: self.config.low_level,
        };
        let set = Restriction::set_for(agent, constraints);
        let paths =
            pareto_paths(&problem, &set, &mut |_| self.is_exhausted()).ok_or(Stop::LimitReached)?;

        Ok(paths
            .into_iter()
            .map(|(path, cost)| (Plan::from([Rc::from(path)]), cost))
            .collect())
    }

    /// The Pareto-optimal joint plans of the merged group `members` under `constraints`. Its
    /// expansions count as expansions of the run, so the budget bounds them.
    fn replan_group(
        &mut self,
        members: &[AgentId],
        constraints: &[Restriction],
    ) -> Result<ParetoSet<N>, Stop> {
        let group: Vec<Member<'_, N>> = members
            .iter()
            .map(|&id| Member {
                id,
                agent: self.instance.agents()[id],
                constraints: Restriction::set_for(id, constraints),
                heuristic: &self.heuristics[id],
            })
            .collect();
        let mut is_exhausted = |expansions: u64| {
            let mut stats = self.stats;
            stats.expanded += expansions;

            self.budget.borrow_mut().exhausted(&stats)
        };
        let (plans, expansions) = pareto_plans(
            self.instance.graph(),
            self.costs,
            &group,
            self.config.low_level,
            &mut is_exhausted,
        );
        self.stats.expanded += expansions;

        plans.map(ParetoSet::from).ok_or(Stop::LimitReached)
    }

    /// Opens `node` unless it is filtered.
    fn push(&mut self, node: Node<N>) {
        let order = self.stats.generated;
        self.stats.generated += 1;

        if !self.is_filtered(&node.cost) {
            self.open.insert((node.cost, order), node);
        }
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the front's Filter and Update.

    use super::*;
    use crate::graph::{AdjacencyList, Grid};
    use crate::instance::Agent;

    /// Update drops a recorded solution that a later one dominates, and Filter then drops
    /// nodes the new solution weakly dominates. The random properties rarely reach this:
    /// in lexicographic pop order a dominating solution is usually found first.
    #[test]
    fn record_drops_dominated_solutions() {
        let graph = AdjacencyList::undirected(2, &[(0, 1)]);
        let instance =
            Instance::new(graph, alloc::vec![Agent { start: 0, goal: 1 }]).expect("valid");
        let costs = |_: AgentId, _: Vertex, _: Vertex| [1, 1];
        let mut budget = |_: &Stats| false;
        let mut search = Search::new(&instance, &costs, MoCbsConfig::default(), &mut budget);
        let node = |cost: [u32; 2]| {
            let path: Rc<[Vertex]> = Rc::from(alloc::vec![0, 1]);
            Node::new(
                Vec::new(),
                Vec::new(),
                Rc::from([(0, 0)]),
                &[(Plan::from([path]), cost)],
                Vec::new(),
            )
        };

        search.record(&node([3, 3]));
        search.record(&node([1, 5]));
        search.record(&node([2, 2]));

        let front: Vec<_> = search.front.iter().map(|plan| plan.cost).collect();
        assert_eq!(front, [[1, 5], [2, 2]]);
        assert!(search.is_filtered(&[2, 2]));
        assert!(search.is_filtered(&[3, 4]));
        assert!(!search.is_filtered(&[1, 4]));
    }

    /// A joint loop is also found between a merged group and another agent: the repeated
    /// configuration covers every agent of both groups. Two agents swap past a third one at
    /// one passing place, waits are free in one objective and no budget stops the search.
    #[test]
    fn merges_a_group_with_a_third_agent() {
        let grid = Grid::parse(&[".....", "@@.@@"]);
        let agents = [(0, 4), (2, 2), (4, 0)]
            .map(|(start, goal)| Agent { start, goal })
            .to_vec();
        let instance = Instance::new(grid, agents).expect("valid");
        let costs = |_: AgentId, from: Vertex, to: Vertex| [1, u32::from(from != to)];

        for config in [MoCbsConfig::plain(), MoCbsConfig::tree_by_tree()] {
            let mut unlimited = |_: &Stats| false;
            let mut search = Search::new(&instance, &costs, config, &mut unlimited);

            assert_eq!(search.run(), ParetoOutcome::Complete);
            assert_eq!(search.partition.group(0), [0, 1, 2]);
        }
    }
}
