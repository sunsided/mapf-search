//! The random rule for temporary goals ([`Sampler`]): the closest of some random free
//! vertices. It knows nothing about the map.

use alloc::vec;
use alloc::vec::Vec;

use super::GbLacamConfig;
use crate::graph::{Graph, Successors, Vertex};
use crate::instance::AgentId;
use crate::pibt::distances::Distances;
use crate::random::Random;

/// The most draws per vertex asked for; some draws hit an occupied vertex or one drawn
/// before.
const DRAWS_PER_SAMPLE: usize = 4;

/// What [`Sampler::marks`] says about a vertex. All are [`Mark::Unseen`] between calls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mark {
    /// Nothing.
    Unseen,
    /// The search has reached it.
    Reached,
    /// Drawn, as the given draw.
    Drawn(usize),
}

/// Draws temporary goals.
#[derive(Debug)]
pub(super) struct Sampler<'a> {
    /// The out-neighbours of every vertex.
    graph: &'a Successors,
    /// The vertices with a neighbour. The others, such as the walls of a grid, are no use as
    /// a goal.
    open: Vec<Vertex>,
    /// Scratch, indexed by vertex.
    marks: Vec<Mark>,
    /// Scratch: the vertices with a mark.
    marked: Vec<Vertex>,
}

impl<'a> Sampler<'a> {
    /// A sampler for agents on `graph`.
    pub(super) fn new(graph: &'a Successors) -> Self {
        let has_neighbor = |&vertex: &Vertex| {
            let mut any = false;
            graph.neighbors(vertex, |_| any = true);

            any
        };

        Self {
            graph,
            open: (0..graph.vertex_count()).filter(has_neighbor).collect(),
            marks: vec![Mark::Unseen; graph.vertex_count()],
            marked: Vec::new(),
        }
    }

    /// Temporary goals for `agent` in `config`: up to [`GbLacamConfig::samples`] distinct
    /// vertices without an agent are drawn, and the [`GbLacamConfig::targets`] closest to the
    /// agent are returned, closest first, in the order of the draws if equally close. A
    /// vertex that `agent` cannot reach, or from which it cannot reach its own goal, is left
    /// out.
    pub(super) fn targets(
        &mut self,
        config: &[Vertex],
        agent: AgentId,
        settings: &GbLacamConfig,
        distances: &Distances,
        random: &mut Random,
    ) -> Vec<Vertex> {
        for &vertex in config {
            self.mark(vertex, Mark::Reached);
        }

        self.draw(settings.samples, random);
        for &vertex in config {
            self.marks[vertex] = Mark::Unseen;
        }

        let mut targets = self.closest(config[agent], settings.targets, |vertex| {
            distances.get(agent, vertex).is_some()
        });
        targets.truncate(settings.targets);
        for vertex in self.marked.drain(..) {
            self.marks[vertex] = Mark::Unseen;
        }

        targets
    }

    /// Marks `vertex`.
    fn mark(&mut self, vertex: Vertex, mark: Mark) {
        self.marks[vertex] = mark;
        self.marked.push(vertex);
    }

    /// Marks up to `samples` random vertices without a mark as drawn.
    fn draw(&mut self, samples: usize, random: &mut Random) {
        if self.open.is_empty() {
            return;
        }

        let mut drawn = 0;
        for _ in 0..samples.saturating_mul(DRAWS_PER_SAMPLE) {
            if drawn == samples {
                break;
            }

            let vertex = self.open[random.below(self.open.len())];
            if self.marks[vertex] == Mark::Unseen {
                self.mark(vertex, Mark::Drawn(drawn));
                drawn += 1;
            }
        }
    }

    /// The drawn vertices that `is_useful`, by their distance from `start`: a breadth-first
    /// search that stops after the distance at which it has `count` of them.
    fn closest(
        &mut self,
        start: Vertex,
        count: usize,
        is_useful: impl Fn(Vertex) -> bool,
    ) -> Vec<Vertex> {
        let mut found = Vec::new();
        let mut level = vec![start];
        self.mark(start, Mark::Reached);
        while !level.is_empty() && found.len() < count {
            let mut next = Vec::new();
            let mut drawn = Vec::new();
            for vertex in level {
                let (marks, marked) = (&mut self.marks, &mut self.marked);
                self.graph.neighbors(vertex, |to| {
                    let mark = core::mem::replace(&mut marks[to], Mark::Reached);
                    if mark == Mark::Reached {
                        return;
                    }

                    if let Mark::Drawn(draw) = mark {
                        drawn.push((draw, to));
                    }

                    marked.push(to);
                    next.push(to);
                });
            }

            drawn.sort_unstable();
            found.extend(
                drawn
                    .into_iter()
                    .map(|(_, vertex)| vertex)
                    .filter(|&v| is_useful(v)),
            );
            level = next;
        }

        found
    }
}

#[cfg(test)]
mod tests {
    //! The drawn vertices.

    use super::*;
    use crate::graph::Grid;
    use crate::instance::Agent;

    /// With enough draws, every free vertex is drawn, so the closest ones are returned, never
    /// an occupied one, a wall or one out of reach. The scratch is clean afterwards.
    #[test]
    fn returns_the_closest_free_vertices() {
        let grid = Grid::parse(&[".....@.", "@@@@@@@"]);
        let graph = Successors::new(&grid);
        let agents = [Agent { start: 1, goal: 0 }, Agent { start: 2, goal: 4 }];
        let distances = Distances::new(&graph, &agents);
        let mut sampler = Sampler::new(&graph);
        let settings = GbLacamConfig::default();

        for seed in 0..20 {
            let mut random = Random::new(seed);
            let targets = sampler.targets(&[1, 2], 0, &settings, &distances, &mut random);

            assert_eq!(targets, [0, 3, 4]);
            assert!(sampler.marks.iter().all(|&mark| mark == Mark::Unseen));
        }
    }
}
