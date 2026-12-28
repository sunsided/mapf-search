/**
 * Multi-agent pathfinding on grids and graphs.
 *
 * Every solver runs to its end before it returns. Pass a limit, and in a browser call it
 * from a Web Worker, so that the page stays responsive. Invalid arguments throw an `Error`.
 */

/** A vertex id, from 0. On a grid, the cell in column `x` of row `y` is `y * width + x`. */
export type Vertex = number;

/** The index of an agent in its instance. */
export type AgentId = number;

/** A time step, from 0. */
export type Time = number;

/** The vertex of an agent at every time step from 0. It stays at the last one. */
export type Path = Vertex[];

/**
 * The direction an agent faces. On a grid: 0 is east, 1 is north (the row above), 2 is west
 * and 3 is south.
 */
export type Heading = number;

/** A 4-connected grid. */
export interface GridGraph {
  type: "grid";
  /** The rows from top to bottom, all of the same length: `.` is free, `@` is blocked. */
  rows: string[];
}

/** A graph given by its edges. Agents can always wait, so do not add self-loops. */
export interface EdgeGraph {
  type: "edges";
  /** The number of vertices. Their ids are `0` to `vertexCount - 1`. */
  vertexCount: number;
  edges: [from: Vertex, to: Vertex][];
  /** `false` if every edge goes both ways. */
  directed: boolean;
}

/** A graph on which agents face a heading and only move forward. */
export interface OrientedGraph {
  type: "oriented";
  /** `forward[vertex][heading]` is the vertex one step ahead, or `null` if there is none. */
  forward: (Vertex | null)[][];
  /** `turns[heading]` lists the headings one turn away. Turns must connect all headings. */
  turns: Heading[][];
}

export type Graph = GridGraph | EdgeGraph | OrientedGraph;

export interface Agent {
  start: Vertex;
  goal: Vertex;
}

/** Agents with one goal each. No two may share a start or a goal. */
export interface Instance<G extends Graph = Graph> {
  graph: G;
  agents: Agent[];
}

/** Agents whose goals the solver assigns. No two may share a start. */
export interface TaskInstance {
  graph: Graph;
  agents: { start: Vertex; goals: Vertex[] }[];
}

/** Agents with a goal, and agents without one that only have to make way. */
export interface UaInstance {
  graph: Graph;
  assigned: Agent[];
  /** The starts of the agents without a goal. */
  unassigned: Vertex[];
}

/** What a search minimizes: the sum of the agents' arrival times, or the last one. */
export type Objective = "sumOfCosts" | "makespan";

export interface ExpansionLimit {
  /** The most expansions, as counted in {@link Stats.expanded}. */
  maxExpansions?: number;
}

/** When a solver gives up. Without a limit it can run forever. */
export interface Limits extends ExpansionLimit {
  /** The longest time in milliseconds. The solver returns shortly after it. */
  timeoutMs?: number;
}

export interface ObjectiveOptions extends Limits {
  /** Default: `"sumOfCosts"`. */
  objective?: Objective;
}

export interface SeedOptions extends Limits {
  /** The seed of every random choice, an integer. Default: 0. */
  seed?: number;
}

export interface CbsSettings {
  /** What to start from; the other settings change it. Default: `"improved"`. */
  preset?: "plain" | "improved";
  /** Split cardinal conflicts first. */
  prioritizeConflicts?: boolean;
  /** Take over the paths of an equally cheap child with fewer conflicts, without a split. */
  bypass?: boolean;
  splitting?: "standard" | "disjoint";
  /** The high-level heuristic. Ignored for the objective `"makespan"`. */
  heuristic?: "none" | "cg" | "dg" | "wdg";
  /** Prefer paths with fewer conflicts among equally cheap ones. */
  conflictAvoidance?: boolean;
}

export interface CbsOptions extends CbsSettings, ObjectiveOptions {}

export interface EcbsOptions extends ObjectiveOptions {
  /**
   * How much the plan may cost, as a factor of the optimal cost, from 1 to 1000. Rounded
   * down to thousandths.
   */
  weight: number;
}

export interface MStarOptions extends ObjectiveOptions {
  /** Plan disjoint collision groups separately (rM*). Default: `true`. */
  recursive?: boolean;
  /** Move colliding agents one at a time (OD-M*). Default: `true`. */
  operatorDecomposition?: boolean;
}

export interface WhcaOptions extends Limits {
  /** How many steps ahead each round plans. Default: 16. */
  window?: number;
  /** How many steps of a plan the agents take before the next round. Default: 8. */
  step?: number;
}

export interface AdppOptions extends SeedOptions {
  /** The longest time a message takes, in ticks. Default: 3. */
  maxDelay?: number;
}

export interface GbLacamOptions extends SeedOptions {
  /** Stop at the first plan (`"feasible"`) instead of improving it. Default: `false`. */
  firstPlan?: boolean;
  /** Steps without progress after which the search is stuck. Default: 200. */
  stallAfter?: number;
  /** The most steps for which an agent keeps a temporary goal. Default: 64. */
  holdLimit?: number;
  /** How many blocking agents get temporary goals at a time. Default: 4. */
  blockers?: number;
  /** How many temporary goals to try for each of them. Default: 3. */
  targets?: number;
  /**
   * How to choose them: near random free vertices, or the nearest vertices off the way of the
   * blocked agent. Default: `"random"`.
   */
  rule?: "random" | "corridor";
  /** How many random vertices to choose from. Default: 32. */
  samples?: number;
  /**
   * Prefer moves that hinder fewer agents. Plans get cheaper, but on large crowded maps the
   * search finds fewer of them. Default: `false`.
   */
  hindrance?: boolean;
}

export interface Lns2Options extends SeedOptions {
  /** How many agents each iteration replans. Default: 8. */
  neighborhoodSize?: number;
}

export interface RendezvousOptions extends Limits {
  /** Which vertices can communicate: a graph over the vertices of the instance's graph. */
  comm: Graph;
  /** The agents must be connected every this many steps. */
  interval: number;
}

export interface TurnOptions extends SeedOptions {
  /** The heading each agent starts with. */
  headings: Heading[];
}

export interface MoCbsOptions extends Limits {
  /** What to start from; the other settings change it. Default: `"improved"`. */
  preset?: "plain" | "improved";
  /** Search one tree to its end before the next. */
  treeByTree?: boolean;
  /** The single-agent search: BOA* for two objectives, or always NAMOA*dr. */
  lowLevel?: "auto" | "namoaDr";
  /** First prove instances unsolvable that are. */
  feasibilityCheck?: boolean;
  /** Split cardinal conflicts first. */
  prioritizeConflicts?: boolean;
  /** Take over the paths of an equally cheap child with fewer conflicts, without a split. */
  bypass?: boolean;
  splitting?: "standard" | "disjoint";
}

/** The counters of a search. What they count depends on the solver. */
export interface Stats {
  expanded: number;
  generated: number;
  reopened: number;
  evaluations: number;
}

/** A conflict-free plan. */
export interface Solution {
  /** The path of each agent. */
  paths: Path[];
  sumOfCosts: number;
  makespan: number;
}

/**
 * How a run ended:
 *
 * - `"solved"`: the solver finished. The plan is as good as the solver promises.
 * - `"feasible"`: a limit stopped the solver, which returns the best plan so far.
 * - `"unsolvable"`: there is proof that no plan exists.
 * - `"limitReached"`: a limit stopped the solver before it found a plan.
 * - `"exhausted"`: an incomplete solver found no plan, which proves nothing.
 */
export type Result<S = Solution> =
  | { status: "solved" | "feasible"; solution: S; stats: Stats }
  | { status: "unsolvable" | "limitReached" | "exhausted"; solution?: undefined; stats: Stats };

/** A plan for an {@link UaInstance}. */
export interface UaSolution {
  /** The plan of the agents with a goal. */
  assigned: Solution;
  /** The paths of the agents without one. */
  unassigned: Path[];
  /** How many moves the agents without a goal make. */
  unassignedMoves: number;
}

/** A {@link Result} with the heading of each agent at every step of its path. */
export type TurnResult =
  | { status: "solved" | "feasible"; solution: Solution; headings: Heading[][]; stats: Stats }
  | {
      status: "unsolvable" | "limitReached" | "exhausted";
      solution?: undefined;
      headings?: undefined;
      stats: Stats;
    };

export interface ParetoResult {
  /** `"limitReached"`: the front may lack plans, or have plans that a later one beats. */
  status: "complete" | "unsolvable" | "limitReached";
  /** One plan per cost vector, sorted by cost. */
  front: { paths: Path[]; cost: number[] }[];
  stats: Stats;
}

/** A collision of two agents, the smaller id first. */
export type Conflict =
  | { type: "vertex"; agents: [AgentId, AgentId]; vertex: Vertex; time: Time }
  /** The first agent moves `from -> to`, the second one `to -> from`. */
  | { type: "edge"; agents: [AgentId, AgentId]; from: Vertex; to: Vertex; time: Time };

/** Forbids one agent a vertex or a move at a time, or requires it (`positive...`). */
export type Constraint =
  | { type: "vertex" | "positiveVertex"; agent: AgentId; vertex: Vertex; time: Time }
  | { type: "edge" | "positiveEdge"; agent: AgentId; from: Vertex; to: Vertex; time: Time };

/** Conflict-based search with its improvements. Optimal. */
export function cbs(instance: Instance, options?: CbsOptions): Result;

/** CBS*: CBS that always ends, because it proves instances without a plan unsolvable. Optimal. */
export function cbsStar(instance: Instance, options?: CbsOptions): Result;

/** CBS with independence detection: solves agents apart as long as they do not collide. Optimal. */
export function cbsId(
  instance: Instance,
  options?: CbsSettings & ExpansionLimit & { objective?: Objective },
): Result;

/** CBS-TA: also assigns the goals. Optimal. */
export function cbsTa(instance: TaskInstance, options?: CbsOptions): Result;

/** FOCBS: CBS for agents with and without a goal. Optimal for the sum of costs. */
export function focbs(instance: UaInstance, options?: CbsSettings & Limits): Result<UaSolution>;

/** Enhanced CBS: at most `weight` times the optimal cost. */
export function ecbs(instance: Instance, options: EcbsOptions): Result;

/** Increasing cost tree search. Optimal. */
export function icts(instance: Instance, options?: ObjectiveOptions): Result;

/** Enhanced partial expansion A* over the joint positions. Optimal. */
export function epea(instance: Instance, options?: ObjectiveOptions): Result;

/** M*: A* that couples agents only where they collide. Optimal. */
export function mstar(instance: Instance, options?: MStarOptions): Result;

/** Priority-based search. Good plans, neither optimal nor complete. */
export function pbs(instance: Instance, options?: ObjectiveOptions): Result;

/** Lazy priority-based search: plans only the child it visits next. */
export function pbsLazy(instance: Instance, options?: Limits): Result;

/** PIBT: very fast, not complete. Can run forever: pass a limit. */
export function pibt(instance: Instance, options?: Limits): Result;

/**
 * PIBT for agents that face a heading and need a step to turn. Can run forever: pass a
 * limit.
 */
export function pibtTurns(
  instance: Instance<GridGraph | OrientedGraph>,
  options: TurnOptions,
): TurnResult;

/** LaCAM: very fast and complete, not optimal. */
export function lacam(instance: Instance, options?: Limits): Result;

/**
 * LaCAM*: finds a plan like {@link lacam}, then improves it until a limit stops it
 * (`"feasible"`) or the plan is proven to have the lowest sum of loss (`"solved"`): each
 * agent pays 1 for every step that it does not start and end at its goal.
 */
export function lacamStar(instance: Instance, options?: SeedOptions): Result;

/**
 * Goal-Branching LaCAM: {@link lacamStar} for very crowded maps with bottlenecks. When the
 * search is stuck, agents in the way get temporary goals.
 */
export function gbLacam(instance: Instance, options?: GbLacamOptions): Result;

/** MAPF-LNS2: repairs a plan with collisions. Can run forever: pass a limit. */
export function lns2(instance: Instance, options?: Lns2Options): Result;

/** Cooperative A*: plans the agents one after the other. Not complete. */
export function caStar(instance: Instance, options?: Limits): Result;

/** Windowed hierarchical cooperative A*. Can run forever: pass a limit. */
export function whcaStar(instance: Instance, options?: WhcaOptions): Result;

/** Asynchronous decentralized prioritized planning, with simulated messages. */
export function adpp(instance: Instance, options?: AdppOptions): Result;

/**
 * Plans for agents that must be connected at regular times. Can run forever: pass a limit.
 */
export function rendezvous(instance: Instance, options: RendezvousOptions): Result;

/**
 * Multi-objective CBS: the Pareto front for 1 to 4 objectives.
 *
 * `costs(from, to)` is the cost vector of a move, or of a wait if `from === to`: integers
 * from 0, always the same number of them. It is called once per step before the search. Keep
 * the sums over a plan below 2^32. The search ends on every instance, also where a
 * wait is free, but it can take exponential time: pass a limit for large ones.
 */
export function moCbs(
  instance: Instance,
  costs: (from: Vertex, to: Vertex) => number[],
  options?: MoCbsOptions,
): ParetoResult;

/** {@link moCbs} with costs that differ between agents. */
export function moCbsPerAgent(
  instance: Instance,
  costs: (agent: AgentId, from: Vertex, to: Vertex) => number[],
  options?: MoCbsOptions,
): ParetoResult;

/** What one agent must not do, and when. */
export class ConstraintSet {
  constructor();

  /**
   * What `constraints` mean for `agent`: those that name it, and what the positive ones of
   * other agents imply for it.
   */
  static forAgent(agent: AgentId, constraints: Constraint[]): ConstraintSet;

  /** Adds a constraint. Ignores which agent it names. */
  insert(constraint: Constraint): void;

  /** Forbids `vertex` from `time` on, forever. */
  blockFrom(vertex: Vertex, time: Time): void;

  /** Whether the agent may move, or wait if `from === to`, from `time` to `time + 1`. */
  allows(from: Vertex, to: Vertex, time: Time): boolean;

  /** Whether the agent may be at `vertex` at `time`. */
  allowsVertex(vertex: Vertex, time: Time): boolean;

  /** The last time step that a constraint touches. */
  latestStep(): Time;

  /**
   * The last time `vertex` is forbidden: `Infinity` if it is blocked forever, `undefined` if
   * it never is.
   */
  blockedUntil(vertex: Vertex): Time | undefined;

  /** Frees the memory now instead of when the object is garbage collected. */
  free(): void;
}

/** The shortest path of one agent under constraints; `undefined` if there is none. */
export function spaceTimeAstar(
  graph: Graph,
  agent: Agent,
  constraints: ConstraintSet,
): Path | undefined;

/** What a positive constraint of another agent implies for `agent`. */
export function impliedConstraints(constraint: Constraint, agent: AgentId): Constraint[];

/** Whether the agent of `constraint` breaks it on `path`. */
export function violatesConstraint(path: Path, constraint: Constraint): boolean;

/** Every collision between the paths, sorted by time. */
export function conflicts(paths: Path[]): Conflict[];

/** The earliest collision between the paths; `undefined` if there is none. */
export function firstConflict(paths: Path[]): Conflict | undefined;

/** The time at which an agent on `path` arrives at its last vertex for good. */
export function pathCost(path: Path): number;

/** The sum of {@link pathCost} over `paths`. */
export function sumOfCosts(paths: Path[]): number;

/** The largest {@link pathCost} of `paths`. */
export function makespan(paths: Path[]): number;

/** Where an agent on `path` is at `time`. */
export function positionAt(path: Path, time: Time): Vertex;

/** One agent of a Moving AI scenario file. */
export interface ScenarioEntry {
  bucket: number;
  /** The name of the map file. */
  map: string;
  mapWidth: number;
  mapHeight: number;
  start: [x: number, y: number];
  goal: [x: number, y: number];
  /** The shortest path with diagonal moves, as the file says. */
  optimalLength: number;
}

/** Reads a Moving AI `.map` file. */
export function parseMap(text: string): GridGraph;

/** Reads a Moving AI `.scen` file. */
export function parseScenario(text: string): ScenarioEntry[];

/** The instance of the first `agents` entries of a scenario on its map. */
export function scenarioInstance(
  grid: GridGraph,
  entries: ScenarioEntry[],
  agents: number,
): Instance<GridGraph>;
