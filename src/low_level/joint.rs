//! The coupled low level of CBS* ([`plan_joint`]): A* over the joint states of a group of
//! agents under their constraints, without conflicts inside the group.
//!
//! A joint state is the time, then each agent's vertex and whether it has *finished*. An
//! unfinished agent pays 1 per step, move or wait. At its goal it may finish for free, once
//! no later constraint forbids the goal, and then it stays there for free. This is the
//! goal-stay price of a single path.
//!
//! The time stops at the first step after the last constraint, because the state then no
//! longer depends on it. So the state space is finite, and an exhausted search proves that
//! the group has no joint plan. Without constraints the time is always `0`.
//!
//! The cost is lexicographic: the objective first, then the other objective. Both parts of
//! the heuristic come from the distances of the agents alone, so it is consistent.

use alloc::vec::Vec;

use heuristic_search::{Budget, Outcome, Stats, Successors, a_star, heuristic_fn};
use search_core::Lexicographic;

use super::landmarks::Landmarks;
use crate::constraint::ConstraintSet;
use crate::graph::{Graph, Vertex};
use crate::instance::Agent;
use crate::path::{Objective, Path, Time, trim_trailing_waits};

/// The cost of a joint plan: the objective, then the other objective.
type JointCost = Lexicographic<u32, u32>;

/// The [`Budget`] stopped a joint search before it could decide.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LimitReached;

/// One agent of a group.
pub(crate) struct Member<'a> {
    /// Its start and goal.
    pub(crate) agent: Agent,
    /// Its constraints.
    pub(crate) constraints: ConstraintSet,
    /// The distances to its goal.
    pub(crate) distances: &'a [Option<u32>],
}

/// An optimal joint plan of `members` for `objective` that meets their constraints: one
/// path per member, in order. `None` if there is none.
///
/// Among the plans with the optimal `objective` value, the plan has the best value of the
/// other objective. The search adds its counters to `stats` and asks `budget` with them
/// before every expansion. Its size is exponential in the number of members.
///
/// # Errors
///
/// [`LimitReached`] if `budget` stopped the search.
pub(crate) fn plan_joint<G: Graph>(
    graph: &G,
    members: Vec<Member<'_>>,
    objective: Objective,
    stats: &mut Stats,
    budget: &mut impl Budget<Stats>,
) -> Result<Option<Vec<Path>>, LimitReached> {
    let starts_allowed = members
        .iter()
        .all(|member| member.constraints.allows_vertex(member.agent.start, 0));
    if !starts_allowed {
        return Ok(None);
    }

    let Some(space) = JointSpace::new(graph, members, objective) else {
        return Ok(None);
    };

    let before = *stats;
    let result = a_star(
        &space,
        space.start(),
        &|state: &State| space.is_goal(state),
        heuristic_fn(|state: &State| space.estimate(state)),
        |now: &Stats| budget.exhausted(&sum(&before, now)),
    );
    *stats = sum(&before, &result.stats);

    match result.outcome {
        Outcome::Found(solution) => Ok(Some(paths(&solution.states))),
        Outcome::Unsolvable => Ok(None),
        Outcome::LimitReached | Outcome::Cutoff => Err(LimitReached),
    }
}

/// The counters of `a` and `b` together.
fn sum(a: &Stats, b: &Stats) -> Stats {
    let mut total = *a;
    total.expanded += b.expanded;
    total.generated += b.generated;
    total.reopened += b.reopened;
    total.evaluations += b.evaluations;

    total
}

/// Each agent's path along the joint `states`, without trailing waits.
fn paths(states: &[State]) -> Vec<Path> {
    let agents = states.first().map_or(0, |state| state.agents.len());

    (0..agents)
        .map(|agent| {
            let mut path: Path = states.iter().map(|state| state.agents[agent].0).collect();
            trim_trailing_waits(&mut path);

            path
        })
        .collect()
}

/// A joint state.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct State {
    /// The time step, at most [`JointSpace::settled`].
    time: Time,
    /// Each agent's vertex and whether it has finished.
    agents: Vec<(Vertex, bool)>,
}

/// A member with what the search derives from its constraints.
struct Prepared<'a> {
    /// The member.
    member: Member<'a>,
    /// It may finish at its goal from this time on.
    earliest_finish: Time,
    /// The vertices its positive constraints require.
    landmarks: Landmarks,
}

impl Prepared<'_> {
    /// Returns `true` if the agent may finish at `vertex` at `time`.
    fn may_finish(&self, vertex: Vertex, time: Time) -> bool {
        vertex == self.member.agent.goal && time >= self.earliest_finish
    }

    /// A lower bound on the steps until the unfinished agent finishes from `vertex` at
    /// `time`; `None` if it cannot.
    fn estimate(&self, vertex: Vertex, time: Time) -> Option<u32> {
        let direct = self.member.distances[vertex]?.max(self.earliest_finish.saturating_sub(time));
        let via = self.landmarks.estimate(vertex, time)?;

        Some(direct.max(via))
    }
}

/// One agent's part of a joint step.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Step {
    /// The vertex the agent leaves.
    pub(crate) from: Vertex,
    /// The vertex the agent enters; `from` if it waits.
    pub(crate) to: Vertex,
    /// Whether the agent has finished after the step. A finished agent does not pay.
    pub(crate) finished: bool,
}

impl Step {
    /// Returns `true` if two agents cannot take `self` and `other` at the same time: they
    /// enter the same vertex or swap their vertices.
    fn collides(self, other: Self) -> bool {
        self.to == other.to || (self.from == other.to && self.to == other.from)
    }
}

/// Calls `emit` with every collision-free joint step that extends `chosen` by one of
/// `options` per remaining agent. Recurses once per agent of the group.
pub(crate) fn combine(
    options: &[Vec<Step>],
    chosen: &mut Vec<Step>,
    emit: &mut impl FnMut(&[Step]),
) {
    let Some((first, rest)) = options.split_first() else {
        emit(chosen);
        return;
    };

    for &step in first {
        if chosen.iter().any(|other| other.collides(step)) {
            continue;
        }

        chosen.push(step);
        combine(rest, chosen, emit);
        chosen.pop();
    }
}

/// The first time after every constraint in `sets`, from which on they no longer change;
/// `0` if all are empty.
pub(crate) fn settled<'c>(sets: impl IntoIterator<Item = &'c ConstraintSet>) -> Time {
    let free = ConstraintSet::new();

    sets.into_iter()
        .filter(|set| **set != free)
        .map(|set| set.latest_step().saturating_add(1))
        .max()
        .unwrap_or(0)
}

/// The graph of the joint states of a group.
struct JointSpace<'a, G> {
    /// The graph the agents move on.
    graph: &'a G,
    /// The agents of the group.
    members: Vec<Prepared<'a>>,
    /// The first part of the cost.
    objective: Objective,
    /// The first time after every constraint, where the time stops; `0` without constraints.
    settled: Time,
}

impl<'a, G: Graph> JointSpace<'a, G> {
    /// The joint space of `members`; `None` if one cannot meet its positive constraints.
    fn new(graph: &'a G, members: Vec<Member<'a>>, objective: Objective) -> Option<Self> {
        let settled = settled(members.iter().map(|member| &member.constraints));

        let members = members
            .into_iter()
            .map(|member| {
                let earliest_finish = member.constraints.earliest_finish(member.agent.goal);
                let landmarks = Landmarks::new(
                    graph,
                    &member.constraints,
                    member.distances,
                    earliest_finish,
                )?;

                Some(Prepared {
                    member,
                    earliest_finish,
                    landmarks,
                })
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Self {
            graph,
            members,
            objective,
            settled,
        })
    }

    /// Every agent at its start.
    fn start(&self) -> State {
        State {
            time: 0,
            agents: self
                .members
                .iter()
                .map(|prepared| (prepared.member.agent.start, false))
                .collect(),
        }
    }

    /// Returns `true` if every agent has finished or may finish now.
    fn is_goal(&self, state: &State) -> bool {
        self.members
            .iter()
            .zip(&state.agents)
            .all(|(member, &(vertex, finished))| finished || member.may_finish(vertex, state.time))
    }

    /// The heuristic: the sum and the maximum of what each unfinished agent still needs.
    fn estimate(&self, state: &State) -> Option<JointCost> {
        let mut total = 0_u32;
        let mut longest = 0;
        for (member, &(vertex, finished)) in self.members.iter().zip(&state.agents) {
            if !finished {
                let steps = member.estimate(vertex, state.time)?;
                total = total.saturating_add(steps);
                longest = longest.max(steps);
            }
        }

        Some(self.cost(total, longest))
    }

    /// The cost with the sum of costs `total` and the makespan `longest`.
    fn cost(&self, total: u32, longest: u32) -> JointCost {
        let (primary, secondary) = match self.objective {
            Objective::SumOfCosts => (total, longest),
            Objective::Makespan => (longest, total),
        };

        Lexicographic { primary, secondary }
    }

    /// The cost of the joint step `steps`: 1 per agent that pays, and 1 time step if any
    /// does.
    fn price(&self, steps: &[Step]) -> JointCost {
        let paying = steps.iter().map(|step| u32::from(!step.finished)).sum();

        self.cost(paying, u32::from(paying > 0))
    }

    /// The steps `member` can take from `vertex` at `time`.
    fn options(
        &self,
        member: &Prepared<'_>,
        vertex: Vertex,
        finished: bool,
        time: Time,
    ) -> Vec<Step> {
        let mut options = Vec::new();
        if finished || member.may_finish(vertex, time) {
            options.push(Step {
                from: vertex,
                to: vertex,
                finished: true,
            });
        }

        if !finished {
            let mut add = |to: Vertex| {
                if member.member.constraints.allows(vertex, to, time) {
                    options.push(Step {
                        from: vertex,
                        to,
                        finished: false,
                    });
                }
            };
            add(vertex);
            self.graph.neighbors(vertex, add);
        }

        options
    }
}

impl<G: Graph> Successors for JointSpace<'_, G> {
    type State = State;
    type Action = ();
    type Cost = JointCost;

    fn successors(&self, state: &State, mut emit: impl FnMut((), State, JointCost)) {
        let options: Vec<Vec<Step>> = self
            .members
            .iter()
            .zip(&state.agents)
            .map(|(member, &(vertex, finished))| self.options(member, vertex, finished, state.time))
            .collect();
        let time = state.time.saturating_add(1).min(self.settled);

        combine(
            &options,
            &mut Vec::with_capacity(options.len()),
            &mut |steps| {
                let agents = steps.iter().map(|step| (step.to, step.finished)).collect();
                emit((), State { time, agents }, self.price(steps));
            },
        );
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the coupled low level.

    use super::*;
    use alloc::vec;

    use heuristic_search::Limits;

    use crate::constraint::Constraint;
    use crate::graph::{Grid, distances_to};

    /// The joint plan on `rows` of one agent per `(start, goal)` route under `constraints`,
    /// with at most `expansions` expansions.
    fn solve(
        rows: &[&str],
        routes: &[(Vertex, Vertex)],
        constraints: &[Constraint],
        objective: Objective,
        expansions: u64,
    ) -> Result<Option<Vec<Path>>, LimitReached> {
        let grid = Grid::parse(rows);
        let tables: Vec<_> = routes
            .iter()
            .map(|&(_, goal)| distances_to(&grid, goal))
            .collect();
        let members = routes
            .iter()
            .zip(&tables)
            .enumerate()
            .map(|(id, (&(start, goal), distances))| Member {
                agent: Agent { start, goal },
                constraints: ConstraintSet::for_agent(id, constraints),
                distances,
            })
            .collect();

        plan_joint(
            &grid,
            members,
            objective,
            &mut Stats::default(),
            &mut Limits::expansions(expansions),
        )
    }

    /// Two agents swap through a side pocket at the optimal cost of 7.
    #[test]
    fn swaps_through_a_pocket() {
        let routes = [(0, 2), (2, 0)];
        let plan = solve(&["...", "@.@"], &routes, &[], Objective::SumOfCosts, 1_000)
            .expect("within the budget")
            .expect("solvable");

        assert_eq!(crate::path::sum_of_costs(&plan), 7);
        assert_eq!(crate::conflict::first_conflict(&plan), None);
    }

    /// A corridor swap has no joint plan, with and without constraints.
    #[test]
    fn proves_a_corridor_swap_unsolvable() {
        let late = Constraint::Vertex {
            agent: 0,
            vertex: 1,
            time: 5,
        };
        for constraints in [vec![], vec![late]] {
            for objective in [Objective::SumOfCosts, Objective::Makespan] {
                let routes = [(0, 2), (2, 0)];
                let plan = solve(&["..."], &routes, &constraints, objective, 10_000);

                assert_eq!(plan, Ok(None));
            }
        }
    }

    /// A constraint on the goal delays the final arrival past it; the other agent does not
    /// pay for that.
    #[test]
    fn respects_a_late_goal_constraint() {
        let constraint = Constraint::Vertex {
            agent: 0,
            vertex: 1,
            time: 4,
        };
        let routes = [(0, 1), (2, 2)];
        let plan = solve(
            &["..."],
            &routes,
            &[constraint],
            Objective::SumOfCosts,
            1_000,
        )
        .expect("within the budget")
        .expect("solvable");

        assert_eq!(plan[0].len(), 6, "arrives at time 5: {plan:?}");
        assert_eq!(plan[1], [2]);
    }

    /// A positive constraint is met on the way.
    #[test]
    fn meets_a_positive_constraint() {
        let constraint = Constraint::PositiveVertex {
            agent: 0,
            vertex: 0,
            time: 3,
        };
        let routes = [(0, 1), (2, 2)];
        let plan = solve(
            &["..."],
            &routes,
            &[constraint],
            Objective::SumOfCosts,
            1_000,
        )
        .expect("within the budget")
        .expect("solvable");

        assert_eq!(plan[0], [0, 0, 0, 0, 1]);
    }

    /// The budget stops the search.
    #[test]
    fn stops_at_the_budget() {
        let routes = [(0, 2), (2, 0)];
        let plan = solve(&["..."], &routes, &[], Objective::SumOfCosts, 2);

        assert_eq!(plan, Err(LimitReached));
    }
}
