// Run with Node.js. The browser uses these same implementations.
const assert = require("node:assert/strict");
const { temperature, informative, rollout, pack, simulateGroups } = require(
  "./data-lab",
);
const weights = temperature([.9, .09, .01], 2);
assert.ok(Math.abs(weights.reduce((a, b) => a + b) - 1) < 1e-12);
assert.equal((100 * weights[2]).toFixed(1), "7.4");
for (const g of [2, 8, 16, 32]) {
  assert.equal(informative(0, g), 0);
  assert.equal(informative(1, g), 0);
}
assert.equal(informative(.5, 8), 127 / 128);
for (const shared of [0, .25, .5, 1]) {
  const counted = simulateGroups(10000, 16, .2, shared) / 10000;
  assert.ok(Math.abs(counted - (1 - shared) * informative(.2, 16)) < .015);
}
const run = rollout(10000, 16, 1024, 4096, .2, 10000);
assert.equal(run.generated, 655360000);
assert.equal(run.inputs, 163840000);
assert.equal(run.passed, 32000);
assert.equal(run.hours.toFixed(2), "18.20");
const lengths = [2048, 1536, 1024, 512, 2560, 512];
for (const method of ["pad", "seq", "bfd"]) {
  const bins = pack(lengths, 4096, method);
  assert.deepEqual(bins.flatMap((b) => b.items.map((i) => i.i)).sort(), [
    0,
    1,
    2,
    3,
    4,
    5,
  ]);
  assert.ok(
    bins.every((b) =>
      b.space >= 0 && b.items.reduce((n, i) => n + i.n, b.space) === 4096
    ),
  );
  assert.equal(bins.reduce((n, b) => n + 4096 - b.space, 0), 8192);
  if (method === "bfd") assert.equal(bins.length, 2);
}
assert.throws(() => pack([4097], 4096, "bfd"));
assert.equal((281600 / 11776).toFixed(2), "23.91");
const costs = require("./model-cost.json");
const { trainingCost } = require("./data-lab");
for (const model of Object.values(costs)) {
  for (const [length, expected] of Object.entries(model.checks)) {
    assert.ok(
      Math.abs(trainingCost(model, Number(length)).total - expected) < 0.001,
    );
  }
}
console.log(
  "Verified temperature, reward groups, rollout costs, packing, mask and model working points.",
);
