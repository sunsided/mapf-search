//! Prints what every solver must return, as JSON for `tests/golden.test.js`.
//!
//! The expected results come from direct calls of [`mapf_search`] on this machine, not from
//! the WebAssembly module. Each case is the name of the JavaScript function, its arguments
//! and the expected result.

use mapf_search::{
    AdjacencyList, AdppConfig, Agent, CbsConfig, GbLacamConfig, Grid, Instance, LacamStarConfig,
    Limits, Lns2Config, MStarConfig, MapfResult, MoCbsConfig, Objective, TargetRule, TaskAgent,
    TaskInstance, UaInstance, Weight, WhcaConfig,
};
use mapf_search_wasm::output;
use serde_json::{Value, json};

/// The rows of the grid: a room with a wall and two doors.
const ROWS: [&str; 5] = [".....", "..@..", ".....", "..@..", "....."];

/// The start and goal of each agent: they cross in the middle.
const AGENTS: [(usize, usize); 4] = [(0, 24), (4, 20), (20, 4), (24, 0)];

/// The limit of every solver.
const LIMIT: u64 = 2_000;

/// The expected results of all cases.
#[derive(Default)]
struct Cases(Vec<Value>);

impl Cases {
    /// Adds a case.
    fn add(&mut self, name: &str, arguments: &Value, expected: &Value) {
        self.0
            .push(json!({ "name": name, "arguments": arguments, "expected": expected }));
    }

    /// Adds a solver that ran on [`instance`] with `options` and [`LIMIT`].
    fn solver(&mut self, name: &str, mut options: Value, result: &MapfResult) {
        options["maxExpansions"] = json!(LIMIT);
        let expected = output::mapf(result).expect("a known outcome");
        self.add(name, &json!([instance_json(), options]), &expected);
    }
}

/// The JSON form of [`instance`].
fn instance_json() -> Value {
    let agents: Vec<Value> = AGENTS
        .iter()
        .map(|(start, goal)| json!({ "start": start, "goal": goal }))
        .collect();

    json!({ "graph": { "type": "grid", "rows": ROWS }, "agents": agents })
}

/// The agents of [`AGENTS`].
fn agents() -> Vec<Agent> {
    AGENTS
        .iter()
        .map(|&(start, goal)| Agent { start, goal })
        .collect()
}

/// The instance that most cases solve.
fn instance() -> Instance<Grid> {
    Instance::new(Grid::parse(&ROWS), agents()).expect("valid")
}

/// The solvers of the CBS family and the other optimal ones.
fn optimal(cases: &mut Cases, instance: &Instance<Grid>) {
    let limits = Limits::expansions(LIMIT);
    let (sum, span) = (Objective::SumOfCosts, Objective::Makespan);
    cases.solver("cbs", json!({}), &mapf_search::cbs(instance, sum, limits));
    cases.solver(
        "cbs",
        json!({ "objective": "makespan" }),
        &mapf_search::cbs(instance, span, limits),
    );
    let plain = CbsConfig {
        prioritize_conflicts: true,
        ..CbsConfig::plain(sum)
    };
    cases.solver(
        "cbs",
        json!({ "preset": "plain", "prioritizeConflicts": true }),
        &mapf_search::cbs_with(instance, plain, limits),
    );
    cases.solver(
        "cbsStar",
        json!({}),
        &mapf_search::cbs_star(instance, sum, limits),
    );
    cases.solver(
        "cbsId",
        json!({}),
        &mapf_search::cbs_id(instance, CbsConfig::improved(sum), limits),
    );
    cases.solver("icts", json!({}), &mapf_search::icts(instance, sum, limits));
    cases.solver("epea", json!({}), &mapf_search::epea(instance, sum, limits));
    cases.solver(
        "mstar",
        json!({}),
        &mapf_search::mstar(instance, sum, limits),
    );
    cases.solver(
        "mstar",
        json!({ "recursive": false, "operatorDecomposition": false }),
        &mapf_search::mstar_with(instance, MStarConfig::basic(sum), limits),
    );
}

/// Goal-Branching `LaCAM`, by default and with every setting changed.
fn goal_branching(cases: &mut Cases, instance: &Instance<Grid>) {
    let limits = Limits::expansions(LIMIT);
    cases.solver(
        "gbLacam",
        json!({}),
        &mapf_search::gb_lacam(instance, limits),
    );
    let config = GbLacamConfig {
        seed: 7,
        first_plan: true,
        stall_after: 2,
        hold_limit: 5,
        blockers: 2,
        targets: 2,
        rule: TargetRule::Corridor,
        samples: 4,
        hindrance: true,
    };
    cases.solver(
        "gbLacam",
        json!({
            "seed": 7,
            "firstPlan": true,
            "stallAfter": 2,
            "holdLimit": 5,
            "blockers": 2,
            "targets": 2,
            "rule": "corridor",
            "samples": 4,
            "hindrance": true,
        }),
        &mapf_search::gb_lacam_with(instance, config, limits),
    );
}

/// The solvers without a proof of optimality.
fn fast(cases: &mut Cases, instance: &Instance<Grid>) {
    let limits = Limits::expansions(LIMIT);
    let sum = Objective::SumOfCosts;
    cases.solver(
        "ecbs",
        json!({ "weight": 1.5 }),
        &mapf_search::ecbs(instance, sum, Weight::new(1500, 1000), limits),
    );
    cases.solver("pbs", json!({}), &mapf_search::pbs(instance, sum, limits));
    cases.solver(
        "pbsLazy",
        json!({}),
        &mapf_search::pbs_lazy(instance, limits),
    );
    cases.solver("pibt", json!({}), &mapf_search::pibt(instance, limits));
    cases.solver("lacam", json!({}), &mapf_search::lacam(instance, limits));
    cases.solver(
        "lacamStar",
        json!({}),
        &mapf_search::lacam_star(instance, limits),
    );
    cases.solver(
        "lacamStar",
        json!({ "seed": 7 }),
        &mapf_search::lacam_star_with(instance, LacamStarConfig { seed: 7 }, limits),
    );
    goal_branching(cases, instance);
    let config = Lns2Config {
        neighborhood_size: 2,
        seed: 3,
    };
    cases.solver(
        "lns2",
        json!({ "neighborhoodSize": 2, "seed": 3 }),
        &mapf_search::lns2(instance, config, limits),
    );
    cases.solver("caStar", json!({}), &mapf_search::ca_star(instance, limits));
    let config = WhcaConfig { window: 8, step: 4 };
    cases.solver(
        "whcaStar",
        json!({ "window": 8, "step": 4 }),
        &mapf_search::whca_star(instance, config, limits),
    );
    let config = AdppConfig {
        max_delay: 2,
        seed: 5,
    };
    cases.solver(
        "adpp",
        json!({ "maxDelay": 2, "seed": 5 }),
        &mapf_search::adpp(instance, config, limits),
    );
}

/// The solvers with an instance, a graph or a result of their own.
fn special(cases: &mut Cases, instance: &Instance<Grid>) {
    let limits = Limits::expansions(LIMIT);
    let graph = json!({ "type": "grid", "rows": ROWS });

    let everywhere: Vec<(usize, usize)> = (0..25)
        .flat_map(|from| (from + 1..25).map(move |to| (from, to)))
        .collect();
    let comm = AdjacencyList::undirected(25, &everywhere);
    cases.solver(
        "rendezvous",
        json!({
            "interval": 2,
            "comm": { "type": "edges", "vertexCount": 25, "edges": everywhere, "directed": false },
        }),
        &mapf_search::rendezvous(instance, &comm, 2, limits),
    );

    let headings = [0, 2, 0, 2];
    let run = mapf_search::pibt_turns(instance, &headings, 1, limits);
    cases.add(
        "pibtTurns",
        &json!([instance_json(), { "headings": headings, "seed": 1, "maxExpansions": LIMIT }]),
        &output::turns(&run).expect("a known outcome"),
    );

    let goals = |start, goals: &[usize]| TaskAgent {
        start,
        goals: goals.to_vec(),
    };
    let tasks = TaskInstance::new(
        Grid::parse(&ROWS),
        vec![goals(0, &[24, 4]), goals(20, &[4, 24])],
    )
    .expect("valid");
    cases.add(
        "cbsTa",
        &json!([{
            "graph": graph,
            "agents": [{ "start": 0, "goals": [24, 4] }, { "start": 20, "goals": [4, 24] }],
        }]),
        &output::mapf(&mapf_search::cbs_ta(
            &tasks,
            Objective::SumOfCosts,
            Limits::NONE,
        ))
        .expect("a known outcome"),
    );

    let assigned = vec![Agent {
        start: 10,
        goal: 14,
    }];
    let mixed = UaInstance::new(Grid::parse(&ROWS), assigned, vec![12]).expect("valid");
    cases.add(
        "focbs",
        &json!([{ "graph": graph, "assigned": [{ "start": 10, "goal": 14 }], "unassigned": [12] }]),
        &output::unassigned(&mapf_search::focbs(&mixed, Limits::NONE)),
    );
}

/// Multi-objective CBS. `tests/golden.test.js` has the same cost functions, by name.
fn multi_objective(cases: &mut Cases) {
    let agents = vec![Agent { start: 0, goal: 8 }, Agent { start: 2, goal: 6 }];
    let instance = Instance::new(Grid::new(3, 3), agents).expect("valid");
    let arguments = |costs: &str, options: Value| {
        json!([
            {
                "graph": { "type": "grid", "rows": ["...", "...", "..."] },
                "agents": [{ "start": 0, "goal": 8 }, { "start": 2, "goal": 6 }],
            },
            costs,
            options,
        ])
    };
    let count = |vertex: usize| u32::try_from(vertex).expect("a small grid");

    let two = |_: usize, to: usize| [1, count(to) % 3];
    cases.add(
        "moCbs",
        &arguments("two", json!({})),
        &output::pareto(&mapf_search::mo_cbs(&instance, &two, Limits::NONE)),
    );
    let one = |_: usize, _: usize| [1];
    cases.add(
        "moCbs",
        &arguments("one", json!({ "maxExpansions": 50 })),
        &output::pareto(&mapf_search::mo_cbs(
            &instance,
            &one,
            Limits::expansions(50),
        )),
    );
    let four = |from: usize, to: usize| [1, count(to) % 2, count(from) % 2, 1];
    let config = MoCbsConfig {
        bypass: false,
        ..MoCbsConfig::tree_by_tree()
    };
    cases.add(
        "moCbs",
        &arguments(
            "four",
            json!({ "preset": "plain", "treeByTree": true, "maxExpansions": 200 }),
        ),
        &output::pareto(&mapf_search::mo_cbs_with(
            &instance,
            &four,
            config,
            Limits::expansions(200),
        )),
    );
    let three = |agent: usize, _: usize, to: usize| [1, count(to) % 3, count(agent)];
    cases.add(
        "moCbsPerAgent",
        &arguments("three", json!({})),
        &output::pareto(&mapf_search::mo_cbs_per_agent(
            &instance,
            &three,
            MoCbsConfig::improved(),
            Limits::NONE,
        )),
    );
}

fn main() {
    let mut cases = Cases::default();
    let instance = instance();
    optimal(&mut cases, &instance);
    fast(&mut cases, &instance);
    special(&mut cases, &instance);
    multi_objective(&mut cases);

    println!("{}", Value::Array(cases.0));
}
