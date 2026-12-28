// The module is part of the JavaScript and loads without `await`. With a separate file,
// every bundler and server would need to know about it, and a worker that imports the
// package would lose the messages that arrive while it loads.
import { initSync } from "./pkg/mapf_search_wasm.js";
import module from "./pkg/module.js";

initSync({ module: Uint8Array.from(atob(module), (byte) => byte.charCodeAt(0)) });

export {
  ConstraintSet,
  adpp,
  caStar,
  cbs,
  cbsId,
  cbsStar,
  cbsTa,
  conflicts,
  ecbs,
  epea,
  firstConflict,
  focbs,
  gbLacam,
  icts,
  impliedConstraints,
  lacam,
  lacamStar,
  lns2,
  makespan,
  moCbs,
  moCbsPerAgent,
  mstar,
  parseMap,
  parseScenario,
  pathCost,
  pbs,
  pbsLazy,
  pibt,
  pibtTurns,
  positionAt,
  rendezvous,
  scenarioInstance,
  spaceTimeAstar,
  sumOfCosts,
  violatesConstraint,
  whcaStar,
} from "./pkg/mapf_search_wasm.js";
