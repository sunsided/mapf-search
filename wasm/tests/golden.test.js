// Every solver must return exactly what the Rust crate returns natively.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import * as mapf from "@sunsided/mapf-search";

const cases = JSON.parse(readFileSync(new URL("../target/golden.json", import.meta.url)));

/** The cost functions that `examples/golden.rs` uses, since JSON cannot hold them. */
const costs = {
  one: () => [1],
  two: (from, to) => [1, to % 3],
  three: (agent, from, to) => [1, to % 3, agent],
  four: (from, to) => [1, to % 2, from % 2, 1],
};

for (const [index, { name, arguments: args, expected }] of cases.entries()) {
  test(`${index}: ${name}`, () => {
    const actual = mapf[name](...args.map((arg) => (typeof arg === "string" ? costs[arg] : arg)));
    assert.deepEqual(actual, expected);
  });
}

test("the cases are worth something", () => {
  const found = cases.filter(({ expected }) => expected.solution || expected.front?.length);
  assert.ok(found.length >= cases.length - 2, `only ${found.length} of ${cases.length} have a plan`);
  for (const { name, expected } of found) {
    if (expected.solution?.paths) {
      assert.equal(mapf.firstConflict(expected.solution.paths), undefined, name);
    }
  }
});
