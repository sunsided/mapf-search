//! The coupled low level of MO-CBS ([`pareto_plans`]): every cost-unique Pareto-optimal
//! joint plan of a merged group under its constraints.
//!
//! A joint state is the time, then each agent's vertex, whether it has finished, and
//! whether it has been off its goal since it must (see [`low_level`](super::low_level)). An
//! unfinished agent pays for its moves and waits. At its goal it may finish for free, once
//! its constraints allow that, and then it stays there for free.
//!
//! As in the coupled low level of CBS*, the time stops at the first step after the last
//! constraint, because the state then no longer depends on it. So the state space is finite,
//! and the search ends without a horizon, whatever a wait costs.

use alloc::vec::Vec;

use multiobjective_search::{Graph as MoGraph, add};

use super::LowLevel;
use super::low_level::{Heuristic, Interrupt, Interrupter, pareto_search};
use super::node::{Plan, PricedPlan};
use crate::constraint::ConstraintSet;
use crate::graph::{Graph, Vertex};
use crate::instance::{Agent, AgentId};
use crate::low_level::joint::{Step, combine, settled};
use crate::path::{Path, Time, trim_trailing_waits};

/// One agent of a group.
pub(super) struct Member<'a, const N: usize> {
    /// Its id, which prices its moves.
    pub(super) id: AgentId,
    /// Its start and goal.
    pub(super) agent: Agent,
    /// Its constraints.
    pub(super) constraints: ConstraintSet,
    /// Its heuristic table.
    pub(super) heuristic: &'a Heuristic<N>,
}

/// Every cost-unique Pareto-optimal joint plan of `members` on `graph` under their
/// constraints, sorted lexicographically by cost, and the number of label expansions.
///
/// The plans are empty if there is none, and `None` if `interrupt` stopped the search. It is
/// asked before every expansion. `costs(agent, from, to)` is what a move or wait costs.
pub(super) fn pareto_plans<G: Graph, F, const N: usize>(
    graph: &G,
    costs: &F,
    members: &[Member<'_, N>],
    low_level: LowLevel,
    interrupt: Interrupt<'_>,
) -> (Option<Vec<PricedPlan<N>>>, u64)
where
    F: Fn(AgentId, Vertex, Vertex) -> [u32; N],
{
    let starts_allowed = members
        .iter()
        .all(|member| member.constraints.allows_vertex(member.agent.start, 0));
    if !starts_allowed {
        return (Some(Vec::new()), 0);
    }

    let space = JointSpace {
        graph,
        costs,
        members,
        settled: settled(members.iter().map(|member| &member.constraints)),
        interrupter: Interrupter::new(interrupt, 1),
    };
    let found = pareto_search(
        &space,
        |state: &State| space.estimate(state),
        space.start(),
        |state: &State| space.is_goal(state),
        low_level,
    );

    let expansions = space.interrupter.expansions();
    if space.interrupter.is_stopped() {
        return (None, expansions);
    }

    let plans = found
        .into_iter()
        .map(|(states, cost)| (plan(&states), cost))
        .collect();

    (Some(plans), expansions)
}

/// Each agent's path along the joint `states`, without trailing waits.
fn plan(states: &[State]) -> Plan {
    let agents = states.first().map_or(0, |state| state.agents.len());

    (0..agents)
        .map(|agent| {
            let mut path: Path = states
                .iter()
                .map(|state| state.agents[agent].vertex)
                .collect();
            trim_trailing_waits(&mut path);

            path.into()
        })
        .collect()
}

/// One agent's part of a joint state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Place {
    /// Where the agent is.
    vertex: Vertex,
    /// Whether it has arrived at its goal for good.
    finished: bool,
    /// Whether it has been off its goal since it must; always `true` without such a
    /// constraint.
    away: bool,
}

/// A joint state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct State {
    /// The time step, at most [`JointSpace::settled`].
    time: Time,
    /// Each agent's place.
    agents: Vec<Place>,
}

impl<const N: usize> Member<'_, N> {
    /// Returns `true` if the agent may finish at `place` at `time`.
    fn may_finish(&self, place: Place, time: Time) -> bool {
        place.away
            && place.vertex == self.agent.goal
            && time >= self.constraints.earliest_finish(self.agent.goal)
    }

    /// The place of the agent at `vertex` at `time`, if it had the flag `away` before.
    fn arrive(&self, vertex: Vertex, finished: bool, away: bool, time: Time) -> Place {
        let away = away
            || self
                .constraints
                .off_goal_from()
                .is_none_or(|from| time >= from && vertex != self.agent.goal);

        Place {
            vertex,
            finished,
            away,
        }
    }
}

/// The graph of the joint states of a group.
struct JointSpace<'a, G, F, const N: usize> {
    /// The graph the agents move on.
    graph: &'a G,
    /// The cost vector of an agent's move, or of a wait.
    costs: &'a F,
    /// The agents of the group.
    members: &'a [Member<'a, N>],
    /// The first time after every constraint, where the time stops.
    settled: Time,
    /// Counts the expansions and tells when to stop.
    interrupter: Interrupter<'a>,
}

impl<G: Graph, F, const N: usize> JointSpace<'_, G, F, N> {
    /// Every agent at its start.
    fn start(&self) -> State {
        State {
            time: 0,
            agents: self
                .members
                .iter()
                .map(|member| member.arrive(member.agent.start, false, false, 0))
                .collect(),
        }
    }

    /// Returns `true` if every agent has finished or may finish now.
    fn is_goal(&self, state: &State) -> bool {
        self.members
            .iter()
            .zip(&state.agents)
            .all(|(member, &place)| place.finished || member.may_finish(place, state.time))
    }

    /// The sum of the bounds of the unfinished agents; `None` if one cannot reach its goal.
    fn estimate(&self, state: &State) -> Option<[u32; N]> {
        self.members
            .iter()
            .zip(&state.agents)
            .filter(|(_, place)| !place.finished)
            .try_fold([0; N], |sum, (member, place)| {
                Some(add(sum, member.heuristic.at(place.vertex)?))
            })
    }

    /// The steps `member` can take from `place` at `time`.
    fn options(&self, member: &Member<'_, N>, place: Place, time: Time) -> Vec<Step> {
        let from = place.vertex;
        let mut options = Vec::new();
        if place.finished || member.may_finish(place, time) {
            options.push(Step {
                from,
                to: from,
                finished: true,
            });
        }

        if !place.finished {
            let mut step = |to: Vertex| {
                if member.constraints.allows(from, to, time) {
                    options.push(Step {
                        from,
                        to,
                        finished: false,
                    });
                }
            };
            step(from);
            self.graph.neighbors(from, step);
        }

        options
    }
}

impl<G: Graph, F, const N: usize> MoGraph for JointSpace<'_, G, F, N>
where
    F: Fn(AgentId, Vertex, Vertex) -> [u32; N],
{
    type State = State;
    type Weight = [u32; N];

    fn successors(&self, state: &State, out: &mut Vec<(State, [u32; N])>) {
        if self.interrupter.interrupts() {
            return;
        }

        let options: Vec<Vec<Step>> = self
            .members
            .iter()
            .zip(&state.agents)
            .map(|(member, &place)| self.options(member, place, state.time))
            .collect();
        let time = state.time.saturating_add(1).min(self.settled);

        combine(
            &options,
            &mut Vec::with_capacity(options.len()),
            &mut |steps| {
                let mut cost = [0; N];
                let mut agents = Vec::with_capacity(steps.len());
                for ((member, step), place) in self.members.iter().zip(steps).zip(&state.agents) {
                    if !step.finished {
                        cost = add(cost, (self.costs)(member.id, step.from, step.to));
                    }

                    agents.push(member.arrive(step.to, step.finished, place.away, time));
                }

                out.push((State { time, agents }, cost));
            },
        );
    }
}
