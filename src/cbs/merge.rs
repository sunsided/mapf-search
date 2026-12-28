//! CBS* (Yehoshua, Felner and Stern 2026): CBS that terminates on every instance
//! ([`cbs_star`]).
//!
//! CBS never ends on an unsolvable instance whose agents all reach their goals alone: it
//! postpones the same conflict forever. CBS* finds such a branch by a *joint loop*. Before
//! it splits a conflict at time `t`, it looks for an earlier split of the same conflict on
//! the branch, at a time before `t`: the same agents at the same vertex or edge. If the
//! agents involved also repeat a joint configuration between the two times, more splits
//! only delay the conflict.
//!
//! Then CBS* merges the groups of the two agents and restarts from the root. A group is
//! planned as one agent over its joint states ([`plan_joint`]), so conflicts inside it cannot
//! occur. A group without a joint plan proves that the instance is unsolvable.
//!
//! ```mermaid
//! flowchart TD
//!     pop[pop cheapest node] -->|no conflict| solved[Solved]
//!     pop -->|open list empty| unsolvable[Unsolvable]
//!     pop --> bypass{bypass?}
//!     bypass -->|yes| pop
//!     bypass -->|no| repeated{joint loop?}
//!     repeated -->|no| split[open both children]
//!     split --> pop
//!     repeated -->|yes| merge[merge the two groups, plan them jointly]
//!     merge -->|no joint plan| unsolvable
//!     merge --> restart[clear the open list, open a new root]
//!     restart --> pop
//! ```
//!
//! **Termination.** Every joint search is finite, and `n` agents merge at most `n - 1`
//! times. Between two merges, an infinite branch would need infinitely many different
//! constraints, so conflicts at unbounded times. There are finitely many places for a
//! conflict, so one of them recurs at unbounded times, while its first time stays fixed.
//! The joint configurations are finite too, so the agents must repeat one in between. That
//! is a joint loop, and the node merges instead. The argument does not depend on which
//! conflict of a node is split, or on whether the split is standard or disjoint. So every
//! improvement of [`CbsConfig`] stays available; the paper uses the earliest conflict,
//! standard splitting and bypass.
//!
//! **Optimality.** A merge only removes plans with conflicts, and the restart forgets every
//! constraint. A node's cost stays a lower bound: each group's plan is optimal under its
//! constraints.

use alloc::vec::Vec;

use heuristic_search::{Budget, Stats};

use super::{CbsConfig, Search};
use crate::conflict::Conflict;
use crate::constraint::{Constraint, ConstraintSet};
use crate::graph::Graph;
use crate::instance::{AgentId, Instance};
use crate::low_level::joint::{LimitReached, Member, plan_joint};
use crate::path::{Objective, Path, makespan, sum_of_costs};
use crate::solution::{MapfResult, Outcome};

/// Finds a conflict-free plan that is optimal for `objective` with CBS*, or proves that
/// there is none, with every improvement of [`CbsConfig::improved`].
///
/// See [`cbs_star_with`] for the budget and what is counted.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, Grid, Instance, Limits, Objective, Outcome, cbs, cbs_star};
///
/// // Two agents cannot swap the ends of a corridor. CBS runs until its budget ends, CBS*
/// // proves that there is no plan.
/// let corridor = Grid::parse(&["..."]);
/// let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
/// let instance = Instance::new(corridor, agents)?;
///
/// let result = cbs(&instance, Objective::SumOfCosts, Limits::expansions(100));
/// assert_eq!(result.outcome, Outcome::LimitReached);
/// let result = cbs_star(&instance, Objective::SumOfCosts, Limits::NONE);
/// assert_eq!(result.outcome, Outcome::Unsolvable);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn cbs_star<G: Graph>(
    instance: &Instance<G>,
    objective: Objective,
    budget: impl Budget<Stats>,
) -> MapfResult {
    cbs_star_with(instance, CbsConfig::improved(objective), budget)
}

/// Finds a conflict-free plan that is optimal for `config.objective` with CBS*, or proves
/// that there is none, with the improvements that `config` selects.
///
/// CBS* is CBS ([`cbs_with`](crate::cbs_with)) that merges two groups of agents once a
/// branch of the constraint tree only delays their conflict. It plans a merged group
/// jointly, and it terminates on every instance. The heuristics and the conflict avoidance
/// table apply to agents that are not merged.
///
/// A joint search is exponential in the size of its group. So `budget` is asked before
/// every constraint-tree expansion *and* before every expansion of a joint search, and
/// [`MapfResult::stats`] adds up both. The result is [`Outcome::LimitReached`] only if
/// `budget` stops the run.
///
/// # Examples
///
/// ```
/// use mapf_search::{Agent, CbsConfig, Grid, Instance, Limits, Objective, cbs_star_with};
///
/// // Two agents swap the ends of a corridor that has one side pocket.
/// let grid = Grid::parse(&["...", "@.@"]);
/// let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
/// let instance = Instance::new(grid, agents)?;
///
/// let config = CbsConfig::plain(Objective::Makespan);
/// let result = cbs_star_with(&instance, config, Limits::NONE);
/// assert_eq!(result.solution().expect("solvable").makespan, 4);
/// # Ok::<(), mapf_search::InstanceError>(())
/// ```
pub fn cbs_star_with<G: Graph>(
    instance: &Instance<G>,
    config: CbsConfig,
    mut budget: impl Budget<Stats>,
) -> MapfResult {
    let mut search = Search::new(instance, config);
    search.merges = true;
    let outcome = search.run(&mut budget);

    MapfResult {
        outcome,
        stats: search.stats,
    }
}

/// Why a CBS run ends before its open list decides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Stop {
    /// The budget ended inside a joint search.
    LimitReached,
    /// A merged group has no joint plan.
    Unsolvable,
}

impl From<LimitReached> for Stop {
    fn from(_: LimitReached) -> Self {
        Self::LimitReached
    }
}

impl From<Stop> for Outcome {
    fn from(stop: Stop) -> Self {
        match stop {
            Stop::LimitReached => Self::LimitReached,
            Stop::Unsolvable => Self::Unsolvable,
        }
    }
}

impl<G: Graph> Search<'_, G> {
    /// An optimal joint plan of the agents `group` in `tree` under `constraints`, one path
    /// per agent of the group; `None` if there is none.
    ///
    /// # Errors
    ///
    /// [`LimitReached`] if `budget` stopped the joint search.
    pub(super) fn replan_group(
        &mut self,
        tree: usize,
        group: &[AgentId],
        constraints: &[Constraint],
        budget: &mut impl Budget<Stats>,
    ) -> Result<Option<Vec<Path>>, LimitReached> {
        let mut stats = self.stats;
        let members = group
            .iter()
            .map(|&agent| Member {
                agent: self.agent(tree, agent),
                constraints: ConstraintSet::for_agent(agent, constraints),
                distances: self.distances(tree, agent),
            })
            .collect();
        let plan = plan_joint(
            self.graph,
            members,
            self.config.objective,
            &mut stats,
            budget,
        );
        self.stats = stats;

        plan
    }

    /// The cost of the group of `agent` in `paths` (indexed by agent), by the objective.
    pub(super) fn group_cost(&self, agent: AgentId, paths: &[Path]) -> u32 {
        let group: Vec<&Path> = self
            .partition
            .group(agent)
            .iter()
            .map(|&a| &paths[a])
            .collect();

        match self.config.objective {
            Objective::SumOfCosts => sum_of_costs(&group),
            Objective::Makespan => makespan(&group),
        }
    }

    /// Merges the groups of the two agents of `conflict` in `tree`, plans them jointly and
    /// restarts from a new root.
    ///
    /// The two groups are always different, because a joint plan has no conflict inside its
    /// group. So each merge lowers the number of groups, and no pair merges twice. The new
    /// root needs neither the constraints nor the splits of the old tree: the smaller
    /// partition is the progress.
    ///
    /// # Errors
    ///
    /// [`Stop::Unsolvable`] if the new group has no joint plan or the new root is proven
    /// to have no solution, [`Stop::LimitReached`] if `budget` stopped the joint search.
    pub(super) fn merge_and_restart(
        &mut self,
        tree: usize,
        conflict: &Conflict,
        budget: &mut impl Budget<Stats>,
    ) -> Result<(), Stop> {
        let (a, b) = conflict.agents();
        debug_assert!(
            !self.partition.group(a).contains(&b),
            "a joint plan has no conflict inside its group"
        );

        let members = self.partition.union(a, b);
        let plan = self
            .replan_group(tree, &members, &[], budget)?
            .ok_or(Stop::Unsolvable)?;

        self.partition.merge(members, plan);
        self.open.clear();
        let root = self.root(tree).ok_or(Stop::Unsolvable)?;
        self.push(root);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    //! Termination on unsolvable instances.

    use super::*;
    use heuristic_search::Limits;

    use crate::cbs::{CbsHeuristic, Splitting};
    use crate::graph::{Grid, Vertex};
    use crate::instance::Agent;

    /// Every combination of the improvements for both objectives.
    fn configs() -> Vec<CbsConfig> {
        let mut configs = Vec::new();
        for objective in [Objective::SumOfCosts, Objective::Makespan] {
            for splitting in [Splitting::Standard, Splitting::Disjoint] {
                for heuristic in [CbsHeuristic::None, CbsHeuristic::Dg, CbsHeuristic::Wdg] {
                    for switches in 0..8_u8 {
                        configs.push(CbsConfig {
                            objective,
                            prioritize_conflicts: switches & 1 != 0,
                            bypass: switches & 2 != 0,
                            splitting,
                            heuristic,
                            conflict_avoidance: switches & 4 != 0,
                        });
                    }
                }
            }
        }

        configs
    }

    /// Runs CBS* without a budget on `rows` with one agent per `(start, goal)` route, in
    /// every configuration, and checks that each run proves there is no plan.
    fn assert_unsolvable(rows: &[&str], routes: &[(Vertex, Vertex)]) {
        let agents = routes
            .iter()
            .map(|&(start, goal)| Agent { start, goal })
            .collect();
        let instance = Instance::new(Grid::parse(rows), agents).expect("valid");

        for config in configs() {
            let result = cbs_star_with(&instance, config, Limits::NONE);
            assert_eq!(result.outcome, Outcome::Unsolvable, "{config:?}");
        }
    }

    /// The paper's example: two agents on one edge swap.
    #[test]
    fn proves_a_swap_on_one_edge_unsolvable() {
        assert_unsolvable(&[".."], &[(0, 1), (1, 0)]);
    }

    /// Two agents in the middle of a corridor swap: they have room to wait, not to pass.
    #[test]
    fn proves_a_swap_inside_a_corridor_unsolvable() {
        assert_unsolvable(&["....."], &[(1, 3), (3, 1)]);
    }

    /// Two agents swap in a full 2x2 room of three agents: the cyclic order cannot change.
    #[test]
    fn proves_a_transposition_on_a_cycle_unsolvable() {
        assert_unsolvable(&["..", ".."], &[(0, 1), (1, 0), (2, 2)]);
    }

    /// Two separate corridor swaps, of which one has a pocket: one group is solved, the other
    /// proves that there is no plan.
    #[test]
    fn proves_one_of_two_swaps_unsolvable() {
        assert_unsolvable(&["...@...", "@.@@@@@"], &[(0, 2), (2, 0), (4, 6), (6, 4)]);
    }
}
