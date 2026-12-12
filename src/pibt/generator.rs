//! PIBT's configuration generator ([`Generator`]): one time step for every agent, by
//! priority, with priority inheritance and backtracking. [`pibt`](crate::pibt()) calls it
//! once per step; [`lacam`](crate::lacam()) calls it with some agents' next vertices fixed.

use alloc::vec;
use alloc::vec::Vec;

use crate::graph::{Graph, Successors, Vertex};
use crate::instance::AgentId;
use crate::pibt::distances::Distances;
use crate::pibt::swap::SwapRule;

/// A fixed move: the agent must stand at the vertex at the next step.
pub(crate) type Fixed = (AgentId, Vertex);

/// Plans one time step of PIBT for every agent. Holds scratch tables indexed by vertex,
/// reused between steps so that a step costs no allocation of their size.
#[derive(Debug)]
pub(crate) struct Generator<'a> {
    /// The out-neighbours of every vertex of the graph the agents move on.
    graph: &'a Successors,
    /// Distances to each agent's goal, indexed by agent.
    distances: &'a Distances,
    /// Where each agent is at the current step, indexed by agent.
    here: Vec<Vertex>,
    /// Where each agent is at the next step, once decided, indexed by agent.
    next: Vec<Option<Vertex>>,
    /// The agent that has claimed each vertex for the next step, indexed by vertex. `None`
    /// between steps.
    reserved: Vec<Option<AgentId>>,
    /// The agent at each vertex at the current step, indexed by vertex. `None` between
    /// steps.
    occupant: Vec<Option<AgentId>>,
    /// How many times an agent was planned, those after an inheritance included, over all
    /// steps.
    pub(crate) decisions: u64,
    /// Candidate lists not in use, kept for reuse: [`Generator::plan`] takes one per call
    /// and recurses, so it needs one per level.
    pool: Vec<Vec<Vertex>>,
    /// Scratch for [`Generator::candidates`]: each candidate's sort key and vertex.
    keys: Vec<(u32, usize, bool, Vertex)>,
    /// Scratch for [`Generator::candidates`]: the agents next to the mover and their
    /// distance to their goals.
    nearby: Vec<(AgentId, Option<u32>)>,
}

impl<'a> Generator<'a> {
    /// A generator for `agents` agents on `graph`, which move towards the goals that
    /// `distances` (indexed by agent) measure.
    pub(crate) fn new(graph: &'a Successors, distances: &'a Distances, agents: usize) -> Self {
        Self {
            graph,
            distances,
            here: Vec::with_capacity(agents),
            next: vec![None; agents],
            reserved: vec![None; graph.vertex_count()],
            occupant: vec![None; graph.vertex_count()],
            decisions: 0,
            pool: Vec::new(),
            keys: Vec::new(),
            nearby: Vec::new(),
        }
    }

    /// The configuration after one step from `here` (indexed by agent): the agents in
    /// `fixed` take their given vertices, then every other agent is planned by PIBT in the
    /// sequence of `order`, which lists every agent by decreasing priority.
    ///
    /// Returns `None` if the result has a vertex or swap conflict. That happens only when
    /// `fixed` is not empty: two fixed agents share a vertex or swap, or an agent that
    /// cannot move away stands where a fixed agent goes. Each vertex in `fixed` must be the
    /// agent's own vertex or a neighbour of it.
    pub(crate) fn step(
        &mut self,
        here: &[Vertex],
        order: &[AgentId],
        fixed: &[Fixed],
    ) -> Option<Vec<Vertex>> {
        self.begin(here);

        let next = if self.fix(fixed) {
            for &agent in order {
                if self.next[agent].is_none() {
                    self.plan(agent, None);
                }
            }

            self.valid_next()
        } else {
            None
        };

        self.end();

        next
    }

    /// Records the agents' positions for a new step.
    fn begin(&mut self, here: &[Vertex]) {
        self.here.clear();
        self.here.extend_from_slice(here);
        for (agent, &vertex) in here.iter().enumerate() {
            self.occupant[vertex] = Some(agent);
        }
    }

    /// Claims the fixed vertices. Returns `false` if two fixed agents claim one vertex.
    fn fix(&mut self, fixed: &[Fixed]) -> bool {
        for &(agent, vertex) in fixed {
            if self.reserved[vertex].is_some() {
                return false;
            }

            self.reserve(agent, vertex);
        }

        true
    }

    /// The planned configuration, or `None` if two agents share a vertex (one overwrote
    /// the other's claim) or swap along an edge.
    fn valid_next(&self) -> Option<Vec<Vertex>> {
        let next: Vec<Vertex> = self
            .next
            .iter()
            .map(|next| next.expect("every agent was planned"))
            .collect();

        for (agent, &vertex) in next.iter().enumerate() {
            if self.reserved[vertex] != Some(agent) || self.swaps(agent, vertex) {
                return None;
            }
        }

        Some(next)
    }

    /// Clears the step's bookkeeping, so that the tables are all `None` again.
    fn end(&mut self) {
        for agent in 0..self.here.len() {
            self.occupant[self.here[agent]] = None;
            if let Some(next) = self.next[agent].take() {
                self.reserved[next] = None;
            }
        }
    }

    /// The recursive procedure of PIBT: plans `agent`, which inherited its priority from
    /// `pusher` if any, and returns `true` if it found a vertex other than staying stuck.
    ///
    /// If the swap rule finds a partner, `agent` tries its candidates in reverse, and if it
    /// takes the first of them, pulls the partner into the vertex it leaves.
    fn plan(&mut self, agent: AgentId, pusher: Option<AgentId>) -> bool {
        self.decisions += 1;

        let mut candidates = self.pool.pop().unwrap_or_default();
        self.candidates(agent, &mut candidates);
        let moved = self.take_candidate(agent, pusher, &mut candidates);
        self.pool.push(candidates);

        moved
    }

    /// Tries the `candidates` of `agent`, best first, as [`Generator::plan`] describes;
    /// returns `true` if it found a vertex other than staying stuck.
    fn take_candidate(
        &mut self,
        agent: AgentId,
        pusher: Option<AgentId>,
        candidates: &mut [Vertex],
    ) -> bool {
        let partner = self.swap_partner(agent, candidates);
        if partner.is_some() {
            candidates.reverse();
        }

        for (index, &vertex) in candidates.iter().enumerate() {
            if self.reserved[vertex].is_some() || self.swaps(agent, vertex) {
                continue;
            }

            if pusher.is_some_and(|pusher| self.here[pusher] == vertex) {
                continue;
            }

            self.reserve(agent, vertex);
            let blocker =
                self.occupant[vertex].filter(|&other| other != agent && self.next[other].is_none());
            if let Some(blocker) = blocker {
                if !self.plan(blocker, Some(agent)) {
                    continue;
                }
            }

            if let Some(partner) = partner.filter(|_| index == 0) {
                self.pull(partner, self.here[agent]);
            }

            return true;
        }

        self.reserve(agent, self.here[agent]);

        false
    }

    /// Returns `true` if `agent` moving to `vertex` swaps with the agent there, which has
    /// already claimed the vertex of `agent`.
    fn swaps(&self, agent: AgentId, vertex: Vertex) -> bool {
        self.occupant[vertex]
            .is_some_and(|other| other != agent && self.next[other] == Some(self.here[agent]))
    }

    /// Moves the swap `partner` into `vacated`, the vertex the agent it swaps with leaves,
    /// unless the partner has a decision (a fixed move included) or another agent has
    /// claimed `vacated`.
    fn pull(&mut self, partner: AgentId, vacated: Vertex) {
        if self.next[partner].is_none() && self.reserved[vacated].is_none() {
            self.reserve(partner, vacated);
        }
    }

    /// Claims `vertex` for `agent` at the next step, releasing what it claimed before.
    fn reserve(&mut self, agent: AgentId, vertex: Vertex) {
        if let Some(old) = self.next[agent].replace(vertex) {
            if self.reserved[old] == Some(agent) {
                self.reserved[old] = None;
            }
        }

        self.reserved[vertex] = Some(agent);
    }

    /// Fills `out` with the vertices `agent` may take next, best first: its own and its
    /// neighbours from which the goal is reachable, by distance to the goal, then by
    /// hindrance (fewer first), unoccupied ones first, then by id.
    ///
    /// The hindrance of a vertex (`LaCAM3`'s tie-break) counts the agents next to the mover
    /// for which the vertex is closer to their goal than their own vertex, so that the move
    /// may stand in their way.
    fn candidates(&mut self, agent: AgentId, out: &mut Vec<Vertex>) {
        let here = self.here[agent];
        let (distances, positions, occupant) = (self.distances, &self.here, &self.occupant);

        let nearby = &mut self.nearby;
        nearby.clear();
        self.graph.neighbors(here, |next| {
            if let Some(other) = occupant[next].filter(|&other| other != agent) {
                nearby.push((other, distances.get(other, positions[other])));
            }
        });

        let keys = &mut self.keys;
        keys.clear();
        let mut add = |vertex: Vertex| {
            let Some(distance) = distances.get(agent, vertex) else {
                return;
            };

            let hindrance = nearby
                .iter()
                .filter(|&&(other, at)| {
                    positions[other] != vertex && distances.get(other, vertex) < at
                })
                .count();
            keys.push((distance, hindrance, occupant[vertex].is_some(), vertex));
        };
        add(here);
        self.graph.neighbors(here, &mut add);
        keys.sort_unstable();

        out.clear();
        out.extend(keys.iter().map(|&(.., vertex)| vertex));
    }
}

impl SwapRule for Generator<'_> {
    type Graph = Successors;

    fn graph(&self) -> &Successors {
        self.graph
    }

    fn occupant(&self, vertex: Vertex) -> Option<AgentId> {
        self.occupant[vertex]
    }

    fn position(&self, agent: AgentId) -> Vertex {
        self.here[agent]
    }

    fn undecided(&self, agent: AgentId) -> bool {
        self.next[agent].is_none()
    }

    fn is_goal(&self, agent: AgentId, vertex: Vertex) -> bool {
        self.distances.get(agent, vertex) == Some(0)
    }

    fn least(&self, agent: AgentId, vertex: Vertex) -> u32 {
        self.distances.get(agent, vertex).unwrap_or(u32::MAX)
    }
}
