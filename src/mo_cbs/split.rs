//! How MO-CBS splits a node: which conflict ([`choose`]), into which constraints
//! ([`constraints`]), and bypass ([`bypass`]). Which agents a constraint replans is
//! [`Constraint::affected`], shared with CBS.
//!
//! None of these changes the front. Any conflict may be split (the paper's Lemma 2 holds
//! for every detected conflict). Disjoint splitting partitions the solutions a node permits
//! (Li et al. 2019), and its positive child keeps, for every replanned agent, a path that
//! weakly dominates that agent's path in each permitted solution, so the child is a P-node
//! in the paper's sense. Bypass keeps the node's constraints and every agent's cost
//! vector, the two things P-nodes are defined by.

use alloc::rc::Rc;
use alloc::vec::Vec;

use super::Child;
use super::node::{Node, ParetoSet, Plan};
use crate::cbs::Splitting;
use crate::conflict::{Conflict, conflicts, first_conflict};
use crate::constraint::{Constraint, ConstraintSet};
use crate::graph::Vertex;
use crate::instance::AgentId;
use crate::path::Time;

/// What one branch of the constraint tree adds: a [`Constraint`], or one of the two
/// halves of a target split.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Restriction {
    /// A constraint, as in CBS.
    Constraint(Constraint),
    /// `agent` must arrive at its goal for good after `time`; the goal stays allowed.
    FinishAfter {
        /// The constrained agent.
        agent: AgentId,
        /// Its final arrival must come later than this.
        time: Time,
    },
    /// `agent` must not occupy `vertex` at `time` or at any later time.
    BlockFrom {
        /// The constrained agent.
        agent: AgentId,
        /// The forbidden vertex.
        vertex: Vertex,
        /// The first time it is forbidden.
        time: Time,
    },
}

impl Restriction {
    /// The agents whose paths in `paths` must be replanned once this is added: see
    /// [`Constraint::affected`]; the constrained agent for a target split.
    pub(super) fn affected(&self, paths: &[Rc<[Vertex]>]) -> Vec<AgentId> {
        match *self {
            Self::Constraint(constraint) => constraint.affected(paths),
            Self::FinishAfter { agent, .. } | Self::BlockFrom { agent, .. } => Vec::from([agent]),
        }
    }

    /// The set of what `restrictions` mean for `agent` (see [`ConstraintSet::for_agent`]);
    /// a target split implies nothing for other agents.
    pub(super) fn set_for(agent: AgentId, restrictions: &[Self]) -> ConstraintSet {
        let mut set = ConstraintSet::new();
        for restriction in restrictions {
            match *restriction {
                Self::Constraint(constraint) if constraint.agent() == agent => {
                    set.insert(&constraint);
                }
                Self::Constraint(constraint) => constraint
                    .implied_for(agent)
                    .iter()
                    .for_each(|implied| set.insert(implied)),
                Self::FinishAfter { agent: own, time } if own == agent => set.finish_after(time),
                Self::BlockFrom {
                    agent: own,
                    vertex,
                    time,
                } if own == agent => set.block_from(vertex, time),
                Self::FinishAfter { .. } | Self::BlockFrom { .. } => {}
            }
        }

        set
    }
}

/// The conflict of `node` to split, or `None` if its paths are conflict-free: with
/// `prioritize`, the earliest of the most cardinal class ([`class`]), else the earliest.
pub(super) fn choose<const N: usize>(node: &Node<N>, prioritize: bool) -> Option<Conflict> {
    if !prioritize {
        return first_conflict(&node.paths);
    }

    conflicts(&node.paths)
        .into_iter()
        .enumerate()
        .min_by_key(|&(index, conflict)| (class(node, conflict), index))
        .map(|(_, conflict)| conflict)
}

/// `0` if `conflict` is cardinal for both agents, `1` for one, `2` for neither.
fn class<const N: usize>(node: &Node<N>, conflict: Conflict) -> usize {
    let [a, b] = cardinal(node, conflict);

    2 - usize::from(a) - usize::from(b)
}

/// For each of the conflict's two agents, whether the conflict is cardinal for it: every
/// path in its Pareto set takes part, so whichever Pareto path it keeps, a child that
/// forbids the conflict to it must replace it. `false` without recorded sets.
fn cardinal<const N: usize>(node: &Node<N>, conflict: Conflict) -> [bool; 2] {
    let (a, b) = conflict.agents();
    let negatives = Constraint::resolving(conflict);

    [a, b].map(|agent| {
        let constraint = if agent == a {
            negatives[0]
        } else {
            negatives[1]
        };

        let (group, position) = node.seats[agent];
        node.pareto.get(group).is_some_and(|set: &ParetoSet<N>| {
            set.iter()
                .all(|(plan, _)| constraint.is_violated_by(&plan[position]))
        })
    })
}

/// The two restrictions that split `conflict` of `node`: a target split for a target
/// conflict (see the module docs), else two constraints. Disjoint splitting constrains the
/// second agent if the conflict is cardinal only for it, else the first.
pub(super) fn constraints<const N: usize>(
    node: &Node<N>,
    conflict: Conflict,
    splitting: Splitting,
) -> [Restriction; 2] {
    if let Some(split) = target_split(node, conflict) {
        return split;
    }

    let constraints = match splitting {
        Splitting::Standard => Constraint::resolving(conflict),
        Splitting::Disjoint => {
            let side = usize::from(cardinal(node, conflict) == [false, true]);

            Constraint::disjoint(conflict, side)
        }
    };

    constraints.map(Restriction::Constraint)
}

/// The target split of `conflict` if it is a vertex conflict at the goal of one of its
/// agents at or after that agent's final arrival; else `None`.
fn target_split<const N: usize>(node: &Node<N>, conflict: Conflict) -> Option<[Restriction; 2]> {
    let Conflict::Vertex {
        agents: (a, b),
        vertex,
        time,
    } = conflict
    else {
        return None;
    };

    // Paths end at the goal, so from index `len - 1` on the agent stays there.
    let is_parked = |agent: AgentId| {
        let path = &node.paths[agent];
        path.last() == Some(&vertex) && time as usize + 1 >= path.len()
    };
    let (parked, other) = if is_parked(a) {
        (a, b)
    } else if is_parked(b) {
        (b, a)
    } else {
        return None;
    };

    Some([
        Restriction::FinishAfter {
            agent: parked,
            time,
        },
        Restriction::BlockFrom {
            agent: other,
            vertex,
            time,
        },
    ])
}

/// `parent` with the plans `child` offers, if every replanned group has a plan of exactly
/// its cost in `parent` and the joint paths then have fewer conflicts; else `None`.
///
/// Those plans meet the parent's constraints (the child's are a superset), so the node
/// keeps its constraints and cost vectors. Each bypass removes a conflict, so bypasses
/// cannot repeat forever.
pub(super) fn bypass<const N: usize>(parent: &Node<N>, child: &Child<N>) -> Option<Node<N>> {
    let mut plans = parent.plans();
    let mut pareto = parent.pareto.clone();
    for (group, set) in &child.replanned {
        let cost = parent.costs[*group];
        let (plan, _) = set.iter().find(|(_, c)| *c == cost)?;
        plans[*group].0 = Rc::clone(plan);
        if let Some(slot) = pareto.get_mut(*group) {
            *slot = with_representative(slot, plan, cost);
        }
    }

    let node = Node::new(
        parent.constraints.clone(),
        parent.splits.clone(),
        Rc::clone(&parent.seats),
        &plans,
        pareto,
    );

    (conflicts(&node.paths).len() < conflicts(&parent.paths).len()).then_some(node)
}

/// `set` with `plan` as the representative of `cost`.
fn with_representative<const N: usize>(
    set: &ParetoSet<N>,
    plan: &Plan,
    cost: [u32; N],
) -> ParetoSet<N> {
    set.iter()
        .map(|(p, c)| (Rc::clone(if *c == cost { plan } else { p }), *c))
        .collect()
}

#[cfg(test)]
mod tests {
    //! Unit tests for conflict choice and bypass.

    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    /// A shared path.
    fn path(vertices: &[Vertex]) -> Rc<[Vertex]> {
        Rc::from(vertices)
    }

    /// The conflict both agents' only paths take part in is chosen over an earlier one
    /// that the first agent could avoid.
    #[test]
    fn prioritization_prefers_cardinal_conflicts() {
        // Agent 0 meets agent 1 at vertex 4 at time 1 on one of its two paths only; both
        // agents' every path is at vertex 2 at time 2.
        let a = [path(&[0, 4, 2]), path(&[0, 5, 2])];
        let b = path(&[4, 4, 2, 6]);
        let [direct, detour] = a.map(|path| Plan::from([path]));
        let b = Plan::from([b]);
        let pareto: Vec<ParetoSet<1>> = vec![
            Rc::from([(Rc::clone(&direct), [2]), (detour, [3])]),
            Rc::from([(Rc::clone(&b), [3])]),
        ];
        let node = Node::new(
            Vec::new(),
            Vec::new(),
            Rc::from([(0, 0), (1, 0)]),
            &[(direct, [2]), (b, [3])],
            pareto,
        );

        let earliest = first_conflict(&node.paths).expect("they meet at 4");
        let chosen = choose(&node, true).expect("they conflict");

        assert_eq!(earliest.time(), 1);
        assert_eq!(
            chosen.time(),
            2,
            "vertex 2 at time 2 is on every path of both"
        );
    }

    /// Bypass takes over an equally cheap path with fewer conflicts and keeps the costs.
    #[test]
    fn bypass_adopts_an_equally_cheap_path() {
        let parent = Node::new(
            Vec::new(),
            Vec::new(),
            Rc::from([(0, 0), (1, 0)]),
            &[
                (Plan::from([path(&[0, 1, 2])]), [2]),
                (Plan::from([path(&[5, 1])]), [1]),
            ],
            Vec::new(),
        );
        let child = Child {
            constraints: Vec::new(),
            replanned: vec![(0, Rc::from([(Plan::from([path(&[0, 4, 2])]), [2])]))],
        };

        let adopted = bypass(&parent, &child).expect("fewer conflicts at the same cost");

        assert_eq!(&*adopted.paths[0], [0, 4, 2]);
        assert_eq!(adopted.cost, parent.cost);
        assert_eq!(first_conflict(&adopted.paths), None);
    }
}
