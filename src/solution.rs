//! What every solver returns: a [`Solution`], how the run ended ([`Outcome`]) and its
//! counters ([`MapfResult`]).

use alloc::vec::Vec;

use heuristic_search::Stats;

use crate::path::{Objective, Path, Time, makespan, sum_of_costs};

/// A conflict-free plan: one path per agent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Solution {
    /// The path of each agent, indexed by [`AgentId`](crate::AgentId). Each starts at the
    /// agent's start and ends at its goal, where the agent stays.
    pub paths: Vec<Path>,
    /// The sum of costs of [`Solution::paths`] (see [`sum_of_costs`]).
    pub sum_of_costs: u32,
    /// The makespan of [`Solution::paths`] (see [`makespan`](crate::makespan())).
    pub makespan: u32,
}

impl Solution {
    /// A solution of `paths`, with both objectives computed.
    pub(crate) fn new(paths: Vec<Path>) -> Self {
        Self {
            sum_of_costs: sum_of_costs(&paths),
            makespan: makespan(&paths),
            paths,
        }
    }

    /// The value of `objective` for this solution.
    #[must_use]
    pub fn cost(&self, objective: Objective) -> u32 {
        match objective {
            Objective::SumOfCosts => self.sum_of_costs,
            Objective::Makespan => self.makespan,
        }
    }
}

/// How a solver run ended.
///
/// New variants may be added in a minor release, so a `match` needs a wildcard arm.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Outcome {
    /// A conflict-free solution. Its quality is what the solver guarantees: optimal for
    /// CBS, CBS*, CBS-TA, ICTS, M* and EPEA*, optimal for the sum of loss for `LaCAM*`
    /// and Goal-Branching `LaCAM`, within the
    /// suboptimality factor for ECBS, none for PBS, PIBT, `LaCAM` and LNS2.
    Solved(Solution),
    /// A conflict-free solution from an anytime solver ([`lacam_star`](crate::lacam_star()),
    /// [`gb_lacam`](crate::gb_lacam())) that ended before it proved the solution optimal: the
    /// [`Budget`](crate::Budget) stopped it, or it was told to stop at the first solution.
    /// The solution is the best one it found.
    Feasible(Solution),
    /// Proven unsolvable: an agent cannot reach its goal even alone, or a complete solver
    /// ran out of options.
    Unsolvable,
    /// The [`Budget`](crate::Budget) stopped the search. The instance may be unsolvable:
    /// for some unsolvable instances, such as two agents swapping the ends of a corridor,
    /// the search space of CBS and ICTS is infinite, and they only ever stop this way.
    LimitReached,
    /// An incomplete solver ([`pbs`](crate::pbs())) ran out of options before its budget.
    /// This proves nothing: the instance may still be solvable.
    Exhausted,
}

/// The result of a solver run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MapfResult {
    /// How the run ended.
    pub outcome: Outcome,
    /// High-level counters; each solver documents what it counts.
    pub stats: Stats,
}

impl MapfResult {
    /// The solution, if one was found, proven optimal or not.
    #[must_use]
    pub fn solution(&self) -> Option<&Solution> {
        match &self.outcome {
            Outcome::Solved(solution) | Outcome::Feasible(solution) => Some(solution),
            Outcome::Unsolvable | Outcome::LimitReached | Outcome::Exhausted => None,
        }
    }
}

/// The makespan-optimal plan of a solver that minimizes the sum of costs under a deadline:
/// the unconstrained plan first, then one `search` under each deadline from `lower_bound`
/// up to that plan's makespan, until one succeeds. The first plan that meets a deadline
/// has the optimal makespan and, among such plans, the optimal sum of costs.
///
/// `search(None)` searches without a deadline; `search(Some(deadline))` requires every
/// agent to finish by `deadline` and is [`Outcome::Unsolvable`] if none can.
pub(crate) fn makespan_by_deadlines(
    lower_bound: Time,
    mut search: impl FnMut(Option<Time>) -> Outcome,
) -> Outcome {
    let fallback = match search(None) {
        Outcome::Solved(solution) => solution,
        other => return other,
    };

    for deadline in lower_bound..fallback.makespan {
        match search(Some(deadline)) {
            Outcome::Unsolvable => {}
            other => return other,
        }
    }

    Outcome::Solved(fallback)
}
