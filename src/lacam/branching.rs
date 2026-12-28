//! Goal-Branching ([`gb_lacam`](crate::gb_lacam()), Chang, Li, Harabor and Stuckey 2026,
//! arXiv:2611.07528): temporary goals for the agents that block others, tried as branches
//! of `LaCAM*`.
//!
//! PIBT moves every agent towards its own goal, so on a crowded map it undoes its own
//! steps: it never proposes that an agent goes far out of the way. The search notices this
//! at the first step from a node, the one without fixed moves:
//!
//! - *jam*: the step returns a configuration that the search has already seen;
//! - *stall*: the sum of the distances to the goals has had no new minimum for a number of
//!   steps ([`GbLacamConfig::stall_after`]).
//!
//! Then the agents that block others ([`Search::blocking_pairs`]) get temporary goals
//! ([`Hold`]), one branch for each choice. The node tries its branches before the rest of
//! its low level. The children inherit the temporary goals until the pusher gets on
//! ([`Hold::is_over`]). Temporary goals change only which successors PIBT proposes, not the
//! configurations, the low level or the costs, so the search stays complete and optimal.

mod corridor;
mod sample;

use alloc::vec::Vec;

use self::corridor::Corridor;
use self::sample::Sampler;
use super::{NodeId, Search};
use crate::graph::{Graph, Successors, Vertex};
use crate::instance::AgentId;
use crate::pibt::generator::Ties;
use crate::random::Random;

/// How [`gb_lacam_with`](crate::gb_lacam_with()) chooses temporary goals. The search is
/// complete and optimal with either.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TargetRule {
    /// The closest of some random free vertices. Knows nothing about the map.
    #[default]
    Random,
    /// The nearest vertices off the way of the agent that is blocked. If none of them is free,
    /// that agent makes way instead. Plans are a little cheaper; on very crowded mazes the
    /// search finds fewer of them.
    Corridor,
}

/// The settings of [`gb_lacam_with`](crate::gb_lacam_with()). The defaults are those of the
/// paper.
///
/// ```
/// use mapf_search::GbLacamConfig;
///
/// // Stop at the first plan instead of improving it until the budget ends.
/// let config = GbLacamConfig { first_plan: true, ..GbLacamConfig::default() };
/// assert_eq!(config.stall_after, 200);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GbLacamConfig {
    /// The seed of the restarts and of the temporary goals: the same instance,
    /// configuration and budget give the same result. The default is `0`.
    pub seed: u64,
    /// Stop at the first plan and return it as [`Outcome::Feasible`](crate::Outcome::Feasible).
    /// The default is `false`: improve the plan until it is optimal or the budget ends.
    pub first_plan: bool,
    /// The search stalls after this many steps without a new minimum of the sum of the
    /// distances to the goals (`S` in the paper). The default is 200.
    pub stall_after: u64,
    /// The most steps for which an agent keeps a temporary goal (`H`). The default is 64.
    pub hold_limit: u32,
    /// The most blocking agents that get temporary goals at one node (`P`). The default is
    /// 4; with 0 the search never branches on goals, like `LaCAM*`.
    pub blockers: usize,
    /// The most temporary goals tried for each of them, one branch each (`K`). The default
    /// is 3.
    pub targets: usize,
    /// How to choose them. The default is [`TargetRule::Random`].
    pub rule: TargetRule,
    /// For [`TargetRule::Random`], how many free vertices to draw for each blocking agent;
    /// the closest ones become the temporary goals (`M`). More draws give shorter detours.
    /// The default is 32.
    pub samples: usize,
    /// Whether an agent chooses between equally good moves the one that hinders fewer agents,
    /// as [`lacam_star`](crate::lacam_star()) does, or a random one. Plans are cheaper with
    /// it, but on large crowded maps such as warehouses the search finds fewer of them. The
    /// default is `false`.
    pub hindrance: bool,
}

impl GbLacamConfig {
    /// How PIBT breaks ties. The random ones have their own seed, so that they do not depend
    /// on the restarts.
    pub(super) fn ties(&self) -> Ties {
        if self.hindrance {
            Ties::HindranceKept
        } else {
            Ties::Random(Random::new(!self.seed))
        }
    }
}

impl Default for GbLacamConfig {
    fn default() -> Self {
        Self {
            seed: 0,
            first_plan: false,
            stall_after: 200,
            hold_limit: 64,
            blockers: 4,
            targets: 3,
            rule: TargetRule::Random,
            samples: 32,
            hindrance: false,
        }
    }
}

/// A temporary goal of an agent (`tau` in the paper).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Hold {
    /// The agent that goes out of the way.
    agent: AgentId,
    /// Where it goes. It stays there until the hold is over.
    target: Vertex,
    /// The agent that it blocks.
    pusher: AgentId,
    /// The distance of the pusher to its goal when the hold began; `u32::MAX` if the goal
    /// was out of reach.
    pusher_distance: u32,
    /// How many steps the hold has lasted.
    age: u32,
}

impl Hold {
    /// Returns `true` if the hold ends now that the pusher is `distance` steps from its
    /// goal: the pusher is there or got at least two steps closer, or the hold is older than
    /// `limit`.
    fn is_over(&self, distance: u32, limit: u32) -> bool {
        self.age > limit || distance == 0 || distance.saturating_add(1) < self.pusher_distance
    }
}

/// What Goal-Branching keeps for a high-level node.
#[derive(Debug)]
struct State {
    /// The temporary goals in force, at most one per agent.
    holds: Vec<Hold>,
    /// The goal branches not tried yet, the next one last. Each is the hold it begins.
    branches: Vec<Hold>,
    /// The smallest sum of distances to the goals on the way on which the search first
    /// reached the node.
    least: u64,
    /// How many steps ago that way reached it.
    since: u64,
}

/// The state of Goal-Branching in a search.
#[derive(Debug)]
pub(super) struct Branching<'a> {
    /// The settings.
    config: GbLacamConfig,
    /// The state of every high-level node, indexed by [`NodeId`].
    states: Vec<State>,
    /// The out-neighbours of every vertex.
    graph: &'a Successors,
    /// Draws the temporary goals of [`TargetRule::Random`].
    sampler: Sampler<'a>,
}

impl<'a> Branching<'a> {
    /// No nodes yet, for agents on `graph`.
    pub(super) fn new(config: GbLacamConfig, graph: &'a Successors) -> Self {
        Self {
            config,
            states: Vec::new(),
            graph,
            sampler: Sampler::new(graph),
        }
    }

    /// Returns `true` if the search ends at the first plan.
    pub(super) fn stops_at_first_plan(&self) -> bool {
        self.config.first_plan
    }

    /// The temporary goals in force for a step from node `id`: its own and, if given, the one
    /// of `branch`, which replaces that of the same agent.
    fn holds(&self, id: NodeId, branch: Option<Hold>) -> impl Iterator<Item = Hold> + '_ {
        self.states[id]
            .holds
            .iter()
            .copied()
            .filter(move |hold| branch.is_none_or(|branch| branch.agent != hold.agent))
            .chain(branch)
    }

    /// Adds the state of the next node, with the sum of distances `lower_bound`, reached from
    /// `parent`.
    pub(super) fn add(&mut self, parent: Option<NodeId>, lower_bound: u64, holds: Vec<Hold>) {
        let (least, since) = match parent.map(|parent| &self.states[parent]) {
            Some(parent) if lower_bound >= parent.least => (parent.least, parent.since + 1),
            _ => (lower_bound, 0),
        };

        self.states.push(State {
            holds,
            branches: Vec::new(),
            least,
            since,
        });
    }

    /// Returns `true` if the search stalls at node `id`. If so, the count starts again, so
    /// that the nodes after it do not stall at once.
    fn stalls(&mut self, id: NodeId) -> bool {
        let state = &mut self.states[id];
        let stalls = state.since >= self.config.stall_after;
        if stalls {
            state.since = 0;
        }

        stalls
    }
}

/// Moves the agents that have a hold in `holds` to the front of `order`, and keeps the order
/// otherwise.
pub(super) fn holders_first(order: &mut [AgentId], holds: &[Hold]) {
    if !holds.is_empty() {
        order.sort_by_key(|&agent| !holds.iter().any(|hold| hold.agent == agent));
    }
}

impl<G: Graph> Search<'_, G> {
    /// Makes PIBT move the agents towards the temporary goals of node `id` and of `branch`, if
    /// there are any, and towards their own goals otherwise.
    pub(super) fn aim_at_holds(&mut self, id: NodeId, branch: Option<Hold>) {
        if let Some(branching) = &self.branching {
            let holds = branching.holds(id, branch);
            self.generator
                .aim(holds.map(|hold| (hold.agent, hold.target)));
        }
    }

    /// The temporary goals at a new node with configuration `config`, reached from node `id`
    /// by `branch`, if given: those in force for the step, each one step older, without those
    /// that are over.
    pub(super) fn inherited(
        &self,
        id: NodeId,
        branch: Option<Hold>,
        config: &[Vertex],
    ) -> Vec<Hold> {
        let Some(branching) = &self.branching else {
            return Vec::new();
        };

        branching
            .holds(id, branch)
            .map(|hold| Hold {
                age: hold.age + 1,
                ..hold
            })
            .filter(|hold| {
                let distance = self.distance_to_goal(hold.pusher, config);

                !hold.is_over(distance, branching.config.hold_limit)
            })
            .collect()
    }

    /// The distance of `agent` to its own goal in `config`; `u32::MAX` if out of reach.
    fn distance_to_goal(&self, agent: AgentId, config: &[Vertex]) -> u32 {
        self.distances.get(agent, config[agent]).unwrap_or(u32::MAX)
    }

    /// Called after the first step from node `id`, which has no fixed moves and led to
    /// `next`: if the search jams or stalls there, queues goal branches at the node. Returns
    /// `true` if it queued any.
    pub(super) fn queue_branches(&mut self, id: NodeId, next: &[Vertex]) -> bool {
        let Some(branching) = &mut self.branching else {
            return false;
        };

        let stalls = branching.stalls(id);
        if !stalls && self.configs.find(next).is_none() {
            return false;
        }

        let mut branches = self.make_branches(id);
        branches.reverse();
        let queued = !branches.is_empty();
        if let Some(branching) = &mut self.branching {
            branching.states[id].branches = branches;
        }

        queued
    }

    /// The goal branches of node `id` after its first step: for each of the first blocking
    /// agents, one per temporary goal.
    fn make_branches(&mut self, id: NodeId) -> Vec<Hold> {
        let pairs = self.blocking_pairs(id);
        let Some(branching) = &mut self.branching else {
            return Vec::new();
        };

        let config = self.configs.get(id);
        let settings = branching.config;
        let mut choices: Vec<(AgentId, Vertex, AgentId)> = Vec::new();
        for (agent, pusher) in pairs {
            match settings.rule {
                TargetRule::Random => {
                    let targets = branching.sampler.targets(
                        config,
                        agent,
                        &settings,
                        self.distances,
                        &mut self.random,
                    );
                    choices.extend(targets.into_iter().map(|target| (agent, target, pusher)));
                }
                TargetRule::Corridor => {
                    let corridor = Corridor::new(
                        branching.graph,
                        &self.generator,
                        self.distances,
                        self.instance.agents(),
                        config,
                        (agent, pusher),
                    );
                    choices.extend(corridor.choices(settings.targets));
                }
            }
        }

        choices
            .into_iter()
            .map(|(agent, target, pusher)| Hold {
                agent,
                target,
                pusher,
                pusher_distance: self.distance_to_goal(pusher, config),
                age: 0,
            })
            .collect()
    }

    /// The agents that block others at node `id` after its first step, each once with the
    /// first agent it blocks, at most [`GbLacamConfig::blockers`]: those that PIBT failed to
    /// push away or, if every push worked, those that stand where another agent wants to go.
    fn blocking_pairs(&self, id: NodeId) -> Vec<(AgentId, AgentId)> {
        let limit = self
            .branching
            .as_ref()
            .map_or(0, |branching| branching.config.blockers);
        let mut pairs: Vec<(AgentId, AgentId)> = Vec::new();
        let mut failed = self.generator.failed_pushes().iter().copied();
        let mut wanted = self
            .orders
            .get(id)
            .iter()
            .filter(|_| self.generator.failed_pushes().is_empty())
            .filter_map(|&agent| {
                Some((
                    self.generator.in_the_way_of(agent, self.configs.get(id))?,
                    agent,
                ))
            });

        while pairs.len() < limit {
            let Some(pair) = failed.next().or_else(|| wanted.next()) else {
                break;
            };

            if pairs.iter().all(|&(agent, _)| agent != pair.0) {
                pairs.push(pair);
            }
        }

        pairs
    }

    /// Tries the next goal branch of node `id`, if any: one step of PIBT without fixed moves
    /// with the branch's temporary goal, its agent first. Returns `false` if there is
    /// none.
    pub(super) fn try_branch(&mut self, id: NodeId, stack: &mut Vec<NodeId>) -> bool {
        let Some(branching) = &mut self.branching else {
            return false;
        };

        let Some(branch) = branching.states[id].branches.pop() else {
            return false;
        };

        let mut order = self.orders.get(id).to_vec();
        holders_first(&mut order, &[branch]);

        self.stats.expanded += 1;
        self.aim_at_holds(id, Some(branch));
        if let Some(next) = self.generator.step(self.configs.get(id), &order, &[]) {
            self.insert(id, &next, Some(branch), stack);
        }

        true
    }
}

#[cfg(test)]
mod tests {
    //! Goal-Branching on instances where `LaCAM*` runs in circles.

    use super::*;

    use alloc::vec;

    use heuristic_search::Limits;

    use crate::conflict::first_conflict;
    use crate::graph::Grid;
    use crate::instance::{Agent, Instance};
    use crate::lacam::gb_lacam_with;
    use crate::solution::Outcome;

    /// Every combination of target rule and tie-break, with seed `seed`.
    fn configs(seed: u64) -> impl Iterator<Item = GbLacamConfig> {
        [TargetRule::Random, TargetRule::Corridor]
            .into_iter()
            .flat_map(move |rule| {
                [false, true].map(|hindrance| GbLacamConfig {
                    seed,
                    rule,
                    hindrance,
                    ..GbLacamConfig::default()
                })
            })
    }

    /// A corridor with two pockets, much like the worked example of the paper. Agent 1 rests
    /// at its goal in the corridor and has to let agent 0 pass at one of the pockets.
    fn corridor_with_pockets() -> Instance<Grid> {
        let grid = Grid::parse(&[".......", "@@.@@.@"]);
        let agents = vec![
            Agent { start: 3, goal: 12 },
            Agent { start: 4, goal: 4 },
            Agent { start: 6, goal: 5 },
        ];

        Instance::new(grid, agents).expect("valid")
    }

    /// With goal branches, every seed finds the first plan in fewer expansions than any seed
    /// without them.
    #[test]
    fn branches_shorten_the_search() {
        let instance = corridor_with_pockets();
        let expansions = |blockers, seed| {
            let config = GbLacamConfig {
                seed,
                blockers,
                first_plan: true,
                ..GbLacamConfig::default()
            };
            let result = gb_lacam_with(&instance, config, Limits::expansions(100_000));
            let Outcome::Feasible(solution) = result.outcome else {
                panic!("a plan exists");
            };
            assert_eq!(first_conflict(&solution.paths), None);

            result.stats.expanded
        };

        let most = (0..10).map(|seed| expansions(4, seed)).max();
        let least = (0..10).map(|seed| expansions(0, seed)).min();

        assert!(most < least, "{most:?} with branches, {least:?} without");
    }

    /// The search stays complete: it proves the corridor swap unsolvable, also when it
    /// stalls at every node.
    #[test]
    fn proves_the_corridor_swap_unsolvable() {
        let agents = vec![Agent { start: 0, goal: 2 }, Agent { start: 2, goal: 0 }];
        let instance = Instance::new(Grid::new(3, 1), agents).expect("valid");

        for stall_after in [0, 200] {
            for config in configs(0) {
                let config = GbLacamConfig {
                    stall_after,
                    ..config
                };
                let result = gb_lacam_with(&instance, config, Limits::expansions(10_000));

                assert_eq!(result.outcome, Outcome::Unsolvable, "{config:?}");
            }
        }
    }

    /// A hold ends when the pusher arrives, gets two steps closer, or the hold is too old.
    #[test]
    fn holds_end_when_the_pusher_gets_on() {
        let hold = Hold {
            agent: 0,
            target: 9,
            pusher: 1,
            pusher_distance: 5,
            age: 64,
        };

        assert!(!hold.is_over(5, 64));
        assert!(!hold.is_over(4, 64));
        assert!(hold.is_over(3, 64));
        assert!(hold.is_over(5, 63));
        assert!(
            Hold {
                pusher_distance: 1,
                ..hold
            }
            .is_over(0, 64)
        );
    }
}
