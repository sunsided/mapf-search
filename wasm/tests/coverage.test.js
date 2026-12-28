// The package must offer everything the Rust crate does. These tests fail when the crate gets
// a public item, the module a function or the solvers a result that is not covered.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as mapf from "@sunsided/mapf-search";

const read = (path) => readFileSync(new URL(path, import.meta.url), "utf8");

/** The JavaScript export for each public Rust function. */
const functions = {
  adpp: "adpp",
  ca_star: "caStar",
  cbs: "cbs",
  cbs_id: "cbsId",
  cbs_star: "cbsStar",
  cbs_star_with: "cbsStar",
  cbs_ta: "cbsTa",
  cbs_ta_with: "cbsTa",
  cbs_with: "cbs",
  conflicts: "conflicts",
  ecbs: "ecbs",
  epea: "epea",
  first_conflict: "firstConflict",
  focbs: "focbs",
  focbs_with: "focbs",
  gb_lacam: "gbLacam",
  gb_lacam_with: "gbLacam",
  icts: "icts",
  lacam: "lacam",
  lacam_star: "lacamStar",
  lacam_star_with: "lacamStar",
  lns2: "lns2",
  makespan: "makespan",
  mo_cbs: "moCbs",
  mo_cbs_per_agent: "moCbsPerAgent",
  mo_cbs_with: "moCbs",
  mstar: "mstar",
  mstar_with: "mstar",
  parse_map: "parseMap",
  parse_scenario: "parseScenario",
  path_cost: "pathCost",
  pbs: "pbs",
  pbs_lazy: "pbsLazy",
  pibt: "pibt",
  pibt_turns: "pibtTurns",
  position_at: "positionAt",
  rendezvous: "rendezvous",
  scenario_instance: "scenarioInstance",
  space_time_astar: "spaceTimeAstar",
  sum_of_costs: "sumOfCosts",
  whca_star: "whcaStar",
};

/** Public Rust functions without a JavaScript export, and why. */
const missing = {
  cbs_id_par: "WebAssembly has no threads here; cbsId returns a plan of the same cost",
};

/** The TypeScript name for each public Rust type; `null` if JavaScript needs none. */
const types = {
  AdjacencyList: "EdgeGraph",
  AdppConfig: "AdppOptions",
  Agent: "Agent",
  AgentId: "AgentId",
  Budget: "Limits",
  CbsConfig: "CbsSettings",
  CbsHeuristic: "CbsSettings",
  Conflict: "Conflict",
  Constraint: "Constraint",
  ConstraintSet: "ConstraintSet",
  GbLacamConfig: "GbLacamOptions",
  Graph: "Graph",
  Grid: "GridGraph",
  Heading: "Heading",
  Instance: "Instance",
  InstanceError: null, // thrown as an Error
  LacamStarConfig: "SeedOptions",
  Limits: "Limits",
  Lns2Config: "Lns2Options",
  LowLevel: "MoCbsOptions",
  MStarConfig: "MStarOptions",
  MapfResult: "Result",
  MoCbsConfig: "MoCbsOptions",
  Objective: "Objective",
  OrientedGraph: "OrientedGraph",
  Outcome: "Result",
  ParetoOutcome: "ParetoResult",
  ParetoResult: "ParetoResult",
  ParetoSolution: "ParetoResult",
  ParseError: null, // thrown as an Error
  ParseErrorKind: null, // thrown as an Error
  Path: "Path",
  ScenarioEntry: "ScenarioEntry",
  ScenarioError: null, // thrown as an Error
  Solution: "Solution",
  Splitting: "CbsSettings",
  Stats: "Stats",
  TargetRule: "GbLacamOptions",
  TaskAgent: "TaskInstance",
  TaskInstance: "TaskInstance",
  Time: "Time",
  TurnResult: "TurnResult",
  UaInstance: "UaInstance",
  UaOutcome: "Result",
  UaResult: "Result",
  UaSolution: "UaSolution",
  Vertex: "Vertex",
  Weight: "EcbsOptions",
  WhcaConfig: "WhcaOptions",
};

/** The names that `src/lib.rs` of the crate exports. */
function rustItems() {
  const uses = [...read("../../src/lib.rs").matchAll(/^pub use [\w:]+::(?:\{([^}]*)\}|(\w+));/gm)];

  return uses.flatMap(([, list, single]) => (list ?? single).split(",").map((s) => s.trim())).filter(Boolean);
}

/** The names that `index.d.ts` declares. */
const declared = [
  ...read("../index.d.ts").matchAll(/^export (function|class|type|interface) (\w+)/gm),
].map(([, kind, name]) => ({ kind, name }));

test("every public Rust item has a counterpart", () => {
  const items = rustItems();
  assert.ok(items.length > 70, "src/lib.rs was read");
  const known = { ...functions, ...missing, ...types };
  assert.deepEqual(items.filter((item) => !(item in known)), []);
  assert.deepEqual(Object.keys(known).filter((item) => !items.includes(item)), []);
});

test("every counterpart exists", () => {
  for (const name of Object.values(functions)) {
    assert.equal(typeof mapf[name], "function", name);
  }

  const names = declared.map(({ name }) => name);
  for (const name of Object.values(types).filter(Boolean)) {
    assert.ok(names.includes(name), name);
  }
});

test("the declarations match the exports", () => {
  const values = declared.filter(({ kind }) => kind === "function" || kind === "class");
  assert.deepEqual(values.map(({ name }) => name).sort(), Object.keys(mapf).sort());
});

test("the package exports every function of the module", () => {
  const glue = read("../pkg/mapf_search_wasm.js");
  const names = [...glue.matchAll(/^export (?:function|class) (\w+)/gm)].map(([, name]) => name);
  assert.deepEqual(
    names.filter((name) => !["initSync", "start"].includes(name) && !(name in mapf)),
    [],
  );
});

test("every solver has a golden case", () => {
  const cases = JSON.parse(read("../target/golden.json")).map(({ name }) => name);
  const tools = /^(conflicts|firstConflict|makespan|parse|path|position|scenario|spaceTime|sumOf)/;
  const solvers = Object.values(functions).filter((name) => !tools.test(name));
  assert.deepEqual(solvers.filter((name) => !cases.includes(name)), []);
});
