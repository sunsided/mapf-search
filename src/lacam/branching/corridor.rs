//! The corridor rule for temporary goals ([`Corridor`], supplement of the paper): the agent
//! in the way goes to the nearest vertex off the way of the agent it blocks.
//!
//! The paper also sends away an agent that stands in the chosen vertex. That made no
//! difference in its own measurements (673 instead of 674 runs solved), so it is left out.

use alloc::collections::BTreeSet;
use alloc::vec;
use alloc::vec::Vec;

use crate::graph::{Graph, Successors, Vertex};
use crate::instance::{Agent, AgentId};
use crate::pibt::distances::Distances;
use crate::pibt::generator::Generator;

/// The most vertices of a dead end that the agent in the way must not enter.
const DEAD_END_LIMIT: usize = 400;

/// An agent, where it goes, and the agent it makes way for.
type Choice = (AgentId, Vertex, AgentId);

/// An agent in the way of another one.
pub(super) struct Corridor<'a, 'g> {
    /// The out-neighbours of every vertex.
    graph: &'a Successors,
    /// Knows where each agent heads and how far it is.
    generator: &'a Generator<'g>,
    /// Where each agent stands, indexed by agent.
    config: &'a [Vertex],
    /// The agent in the way.
    agent: AgentId,
    /// The agent that it blocks.
    pusher: AgentId,
    /// Knows from where each agent can reach its own goal.
    distances: &'a Distances,
    /// Whether an agent stands at each vertex, indexed by vertex.
    occupied: Vec<bool>,
    /// Whether each vertex is the goal of an agent, indexed by vertex.
    is_goal: Vec<bool>,
}

impl<'a, 'g> Corridor<'a, 'g> {
    /// The first of the pair `blocking` in the way of the second in `config`, among `agents`.
    pub(super) fn new(
        graph: &'a Successors,
        generator: &'a Generator<'g>,
        distances: &'a Distances,
        agents: &[Agent],
        config: &'a [Vertex],
        blocking: (AgentId, AgentId),
    ) -> Self {
        let mut occupied = vec![false; graph.vertex_count()];
        let mut is_goal = occupied.clone();
        for (agent, &here) in agents.iter().zip(config) {
            occupied[here] = true;
            is_goal[agent.goal] = true;
        }

        Self {
            graph,
            generator,
            config,
            agent: blocking.0,
            pusher: blocking.1,
            distances,
            occupied,
            is_goal,
        }
    }

    /// Up to `count` vertices to which the agent goes, best first. If none of them is free,
    /// up to `count` vertices to which the pusher goes come before them.
    pub(super) fn choices(&self, count: usize) -> Vec<Choice> {
        let pockets = self.pockets(count);
        let mut choices = Vec::new();
        if pockets.iter().all(|&vertex| self.occupied[vertex]) {
            choices.extend(
                self.retreats(count)
                    .into_iter()
                    .map(|vertex| (self.pusher, vertex, self.agent)),
            );
        }

        choices.extend(
            pockets
                .into_iter()
                .map(|vertex| (self.agent, vertex, self.pusher)),
        );

        choices
    }

    /// Up to `count` vertices that the agent reaches off the way of the pusher: free ones
    /// first, then those that are not a goal, then the nearest.
    fn pockets(&self, count: usize) -> Vec<Vertex> {
        let mut closed = self.way(self.pusher);
        closed.extend(self.dead_end());
        let mut pockets = self.reachable(self.agent, &closed);
        // Stable, so the nearest stay first.
        pockets.sort_by_key(|&vertex| (self.occupied[vertex], self.is_goal[vertex]));
        pockets.truncate(count);

        pockets
    }

    /// Up to `count` vertices that the pusher reaches without passing the agent, off the
    /// agent's way: free ones first, then the nearest.
    fn retreats(&self, count: usize) -> Vec<Vertex> {
        let way = self.way(self.agent);
        let mut retreats = self.reachable(self.pusher, &BTreeSet::from([self.config[self.agent]]));
        retreats.retain(|vertex| !way.contains(vertex));
        retreats.sort_by_key(|&vertex| self.occupied[vertex]);
        retreats.truncate(count);

        retreats
    }

    /// A shortest way of `agent` to where it heads, both ends included.
    fn way(&self, agent: AgentId) -> BTreeSet<Vertex> {
        let mut here = self.config[agent];
        let mut way = BTreeSet::from([here]);
        while let Some(rest) = self
            .generator
            .distance(agent, here)
            .filter(|&rest| rest > 0)
        {
            let mut next = here;
            self.graph.neighbors(here, |to| {
                if self.generator.distance(agent, to) == Some(rest - 1) {
                    next = to;
                }
            });
            if next == here {
                break;
            }

            here = next;
            way.insert(here);
        }

        way
    }

    /// The dead end that the pusher must enter: the vertices around its destination that the
    /// agent cuts off from it, if they form a tree of at most [`DEAD_END_LIMIT`] vertices.
    /// Empty if not.
    fn dead_end(&self) -> Vec<Vertex> {
        let (gate, outside) = (self.config[self.agent], self.config[self.pusher]);
        let Some(goal) = self.destination(self.pusher).filter(|&goal| goal != gate) else {
            return Vec::new();
        };

        let mut inside = BTreeSet::from([goal]);
        let mut open = vec![goal];
        let mut edges = 0;
        while let Some(vertex) = open.pop() {
            if vertex == outside || inside.len() > DEAD_END_LIMIT {
                return Vec::new();
            }

            self.graph.neighbors(vertex, |to| {
                if to != gate {
                    edges += 1;
                    if inside.insert(to) {
                        open.push(to);
                    }
                }
            });
        }

        // Each edge counts from both ends.
        let is_tree = edges == 2 * (inside.len() - 1);

        if is_tree {
            inside.into_iter().collect()
        } else {
            Vec::new()
        }
    }

    /// Where `agent` heads; `None` if out of reach.
    fn destination(&self, agent: AgentId) -> Option<Vertex> {
        self.way(agent)
            .into_iter()
            .find(|&vertex| self.generator.distance(agent, vertex) == Some(0))
    }

    /// The vertices that `agent` reaches from its own without entering `closed`, nearest
    /// first, without its own. Those from which it cannot get to its goal are left out.
    fn reachable(&self, agent: AgentId, closed: &BTreeSet<Vertex>) -> Vec<Vertex> {
        let mut seen = vec![false; self.graph.vertex_count()];
        for &vertex in closed {
            seen[vertex] = true;
        }

        let start = self.config[agent];
        seen[start] = true;
        let mut order = vec![start];
        let mut next = 0;
        while let Some(&vertex) = order.get(next) {
            next += 1;
            self.graph.neighbors(vertex, |to| {
                if !seen[to] && self.distances.get(agent, to).is_some() {
                    seen[to] = true;
                    order.push(to);
                }
            });
        }

        order.remove(0);

        order
    }
}

#[cfg(test)]
mod tests {
    //! The choices on a corridor with a dead end.

    use super::*;
    use crate::graph::Grid;

    /// The choices for `agents`, all at their starts, where agent 0 blocks agent 1.
    fn choices(rows: &[&str], agents: &[(Vertex, Vertex)]) -> Vec<Choice> {
        let grid = Grid::parse(rows);
        let graph = Successors::new(&grid);
        let agents: Vec<Agent> = agents
            .iter()
            .map(|&(start, goal)| Agent { start, goal })
            .collect();
        let starts: Vec<Vertex> = agents.iter().map(|agent| agent.start).collect();
        let distances = Distances::new(&graph, &agents);
        let generator = Generator::new(&graph, &distances, agents.len());

        Corridor::new(&graph, &generator, &distances, &agents, &starts, (0, 1)).choices(2)
    }

    /// Agent 0 leaves the corridor by the side way, not into the dead end behind it where
    /// agent 1 must go.
    #[test]
    fn sends_the_agent_to_a_side_way() {
        let found = choices(&["....", "@@.@", "@@.@"], &[(2, 2), (0, 3)]);

        assert_eq!(found, [(0, 6, 1), (0, 10, 1)]);
    }

    /// Agent 0 in a dead end has nowhere to go, so agent 1 backs off, first to the vertices
    /// off the way of agent 0.
    #[test]
    fn sends_the_pusher_back_without_a_pocket() {
        let found = choices(&["....", "@.@@"], &[(3, 0), (2, 3)]);

        assert_eq!(found, [(1, 5, 0)]);
    }
}
