//! High-level nodes of MO-CBS ([`Node`]) and their generation as combinations of the
//! groups' Pareto-optimal plans ([`Combinations`]): the roots, and the children of a split.
//! A group is one agent, until the search merges two groups.

use alloc::rc::Rc;
use alloc::vec;
use alloc::vec::Vec;

use multiobjective_search::add;

use super::Child;
use super::split::Restriction;
use crate::conflict::Conflict;
use crate::graph::Vertex;

/// One path per agent of a group, in the order of the group.
pub(super) type Plan = Rc<[Rc<[Vertex]>]>;

/// A plan with its cost vector.
pub(super) type PricedPlan<const N: usize> = (Plan, [u32; N]);

/// The cost-unique Pareto-optimal plans of one group under its constraints, sorted
/// lexicographically by cost.
pub(super) type ParetoSet<const N: usize> = Rc<[PricedPlan<N>]>;

/// Each agent's group and its position in it, indexed by agent. Shared by every node of a
/// forest, since a merge starts a new forest.
pub(super) type Seats = Rc<[(usize, usize)]>;

/// One high-level node.
#[derive(Clone)]
pub(super) struct Node<const N: usize> {
    /// All constraints on the way from the root, on any agent.
    pub(super) constraints: Vec<Restriction>,
    /// The conflicts split on the way from the root.
    pub(super) splits: Vec<Conflict>,
    /// Where each agent finds its path in the plan of its group.
    pub(super) seats: Seats,
    /// One path per agent, from a Pareto-optimal plan of its group under the constraints.
    /// Shared with the parent where the group was not replanned.
    pub(super) paths: Vec<Rc<[Vertex]>>,
    /// The cost vector of each group's plan.
    pub(super) costs: Vec<[u32; N]>,
    /// The sum of [`Node::costs`].
    pub(super) cost: [u32; N],
    /// The Pareto set each group's plan was taken from, for conflict prioritization. A
    /// group's set predates the negative constraints that other agents' later positive
    /// constraints imply for it, so it may hold plans those forbid; prioritization is only
    /// an ordering, so that does not matter. Empty in unit tests that do not need it.
    pub(super) pareto: Vec<ParetoSet<N>>,
}

impl<const N: usize> Node<N> {
    /// The node in which each group takes its plan from `plans`, under `constraints` and
    /// after `splits`. The plans come from `pareto`.
    pub(super) fn new(
        constraints: Vec<Restriction>,
        splits: Vec<Conflict>,
        seats: Seats,
        plans: &[PricedPlan<N>],
        pareto: Vec<ParetoSet<N>>,
    ) -> Self {
        let costs: Vec<[u32; N]> = plans.iter().map(|&(_, cost)| cost).collect();

        Self {
            constraints,
            splits,
            paths: seats
                .iter()
                .map(|&(group, position)| Rc::clone(&plans[group].0[position]))
                .collect(),
            seats,
            cost: costs.iter().fold([0; N], |sum, &c| add(sum, c)),
            costs,
            pareto,
        }
    }

    /// The plan of each group with its cost.
    pub(super) fn plans(&self) -> Vec<PricedPlan<N>> {
        let mut plans: Vec<Vec<Rc<[Vertex]>>> = vec![Vec::new(); self.costs.len()];
        // The agents of a group are sorted, so they come in the order of their positions.
        for (path, &(group, _)) in self.paths.iter().zip(self.seats.iter()) {
            plans[group].push(Rc::clone(path));
        }

        plans
            .into_iter()
            .map(Plan::from)
            .zip(self.costs.iter().copied())
            .collect()
    }
}

/// Nodes for every combination of one plan per group from `choices`, generated on demand
/// in mixed-radix order (the last group's choice varies fastest).
pub(super) struct Combinations<const N: usize> {
    /// The constraints of every node.
    constraints: Vec<Restriction>,
    /// The splits of every node.
    splits: Vec<Conflict>,
    /// The seats of every node.
    seats: Seats,
    /// The Pareto set of each group, recorded in every node.
    pareto: Vec<ParetoSet<N>>,
    /// The plans to choose from, per group. None is empty.
    choices: Vec<ParetoSet<N>>,
    /// The choice index of each group for the next node; `None` once all are generated.
    next: Option<Vec<usize>>,
}

impl<const N: usize> Combinations<N> {
    /// The roots: every combination of the groups' unconstrained Pareto sets `choices`.
    pub(super) fn roots(seats: Seats, choices: Vec<ParetoSet<N>>) -> Self {
        Self {
            constraints: Vec::new(),
            splits: Vec::new(),
            seats,
            pareto: choices.clone(),
            next: Some(vec![0; choices.len()]),
            choices,
        }
    }

    /// The nodes of `child` of `parent`, whose `conflict` was split: each replanned group
    /// takes each plan of its new Pareto set, the others keep their plans.
    pub(super) fn children(parent: &Node<N>, conflict: Conflict, child: Child<N>) -> Self {
        let mut splits = parent.splits.clone();
        splits.push(conflict);

        let mut pareto = parent.pareto.clone();
        let mut choices: Vec<ParetoSet<N>> = parent
            .plans()
            .into_iter()
            .map(|plan| Rc::from([plan]))
            .collect();
        for (group, set) in child.replanned {
            if let Some(slot) = pareto.get_mut(group) {
                slot.clone_from(&set);
            }

            choices[group] = set;
        }

        Self {
            constraints: child.constraints,
            splits,
            seats: Rc::clone(&parent.seats),
            pareto,
            next: Some(vec![0; choices.len()]),
            choices,
        }
    }

    /// Advances `indices` to the next combination; `false` after the last one.
    fn advance(&self, indices: &mut [usize]) -> bool {
        for (group, index) in indices.iter_mut().enumerate().rev() {
            *index += 1;
            if *index < self.choices[group].len() {
                return true;
            }

            *index = 0;
        }

        false
    }
}

impl<const N: usize> Iterator for Combinations<N> {
    type Item = Node<N>;

    fn next(&mut self) -> Option<Node<N>> {
        let mut indices = self.next.take()?;
        let plans: Vec<PricedPlan<N>> = indices
            .iter()
            .zip(&self.choices)
            .map(|(&index, choices)| choices[index].clone())
            .collect();

        if self.advance(&mut indices) {
            self.next = Some(indices);
        }

        Some(Node::new(
            self.constraints.clone(),
            self.splits.clone(),
            Rc::clone(&self.seats),
            &plans,
            self.pareto.clone(),
        ))
    }
}

#[cfg(test)]
mod tests {
    //! Unit tests for the combinations.

    use super::*;

    /// The plan of single-vertex paths at `vertices` with `cost`.
    fn priced<const A: usize>(vertices: [Vertex; A], cost: u32) -> PricedPlan<1> {
        let plan = vertices.map(|vertex| Rc::from([vertex]));

        (Rc::from(plan), [cost])
    }

    /// Two agents with two and three paths give six roots, each combination once.
    #[test]
    fn roots_enumerate_the_product() {
        let roots = Combinations::roots(
            Rc::from([(0, 0), (1, 0)]),
            vec![
                Rc::from([priced([0], 1), priced([1], 2)]),
                Rc::from([priced([5], 10), priced([6], 20), priced([7], 30)]),
            ],
        );

        let costs: Vec<[u32; 1]> = roots.map(|node| node.cost).collect();

        assert_eq!(costs, [[11], [21], [31], [12], [22], [32]]);
    }

    /// A child replanning one group keeps the other group's plan in every node, also where
    /// the groups interleave: agents 0 and 2 are together, agent 1 is alone.
    #[test]
    fn children_vary_only_the_replanned_groups() {
        let choices: Vec<ParetoSet<1>> = vec![
            Rc::from([priced([5], 10), priced([6], 20)]),
            Rc::from([priced([0, 1], 1), priced([2, 3], 2)]),
        ];
        let seats = Rc::from([(1, 0), (0, 0), (1, 1)]);
        let parent = Combinations::roots(seats, choices)
            .nth(1)
            .expect("four roots");
        let child = Child {
            constraints: Vec::new(),
            replanned: vec![(0, Rc::from([priced([8], 40), priced([9], 50)]))],
        };
        let conflict = Conflict::Vertex {
            agents: (0, 1),
            vertex: 0,
            time: 1,
        };

        let nodes: Vec<Node<1>> = Combinations::children(&parent, conflict, child).collect();

        let costs: Vec<[u32; 1]> = nodes.iter().map(|node| node.cost).collect();
        assert_eq!(costs, [[42], [52]]);
        let vertices: Vec<Vertex> = nodes[1].paths.iter().map(|path| path[0]).collect();
        assert_eq!(vertices, [2, 9, 3]);
        assert_eq!(nodes[0].splits, [conflict]);
    }
}
