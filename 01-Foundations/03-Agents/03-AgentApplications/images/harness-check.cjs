const assert = require("node:assert/strict");
const lab = require("./harness-lab.js");

assert.deepEqual(lab.tokenCost(lab.full, 1), {logical: 41000, ceiling: 28000, hit: 28000, fresh: 13000});
assert.deepEqual(lab.tokenCost(lab.external, 0.5), {logical: 6950, ceiling: 5050, hit: 2525, fresh: 4425});
assert.equal(lab.tokenCost(lab.external, 0, 6050).fresh, 13000);
const dense = lab.restoreTransfer("dense", 32768, 1, 24, 100);
assert.equal(dense.bytes, 2353528832);
assert.equal(dense.milliseconds.toFixed(1), "98.1");
const dsa = lab.restoreTransfer("moe", 32768, 1, 24, 100);
assert.equal(dsa.bytes / 2**30, 1.78125);
assert.equal(dsa.milliseconds.toFixed(1), "79.7");
assert.equal(lab.restoreTransfer("moe", 32768, 2, 48, 100).milliseconds, dsa.milliseconds);
assert.equal(lab.restoreTransfer("dense", 65536, 1, 24, 100).bytes-dense.bytes, 2**31);
assert.equal(lab.restoreTransfer("moe", 65536, 1, 24, 100).bytes, 2*dsa.bytes);
assert.equal(lab.checkpoint(61, 4, 0, 0.5), 69);
const costs = lab.candidates.map(k => lab.checkpoint(60, k, 0.05, 0.5));
assert.equal(lab.candidates[costs.indexOf(Math.min(...costs))], 4);
assert.equal(Math.min(...costs).toFixed(1), "75.8");
for (const interval of [1, 4, 10]) {
  const exact = lab.checkpoint(60, interval, 0.05, 0.5);
  const sampled = lab.monteCarlo(60, interval, 0.05, 0.5, 30000, 43);
  assert.ok(Math.abs(sampled.mean - exact) < 4 * sampled.standardError);
  console.log({ interval, exact, ...sampled });
}
assert.equal(lab.retry(4, 1, 1, 30).local, 150);
assert.deepEqual(lab.retry(4, 1, 2, 30), {initial:60, fullRetry:60, localRetry:30, full:120, local:90, fullJobs:8, localJobs:5});
assert.equal(lab.retry(4, 1, 4, 30).full, lab.retry(4, 1, 4, 30).local);
assert.equal(lab.retry(4, 0, 2, 30).localJobs, 4);
assert.deepEqual(lab.scheduleBatches(3, 2, 30, 60), [
  {shot: 1, worker: 0, start: 60}, {shot: 2, worker: 1, start: 60},
  {shot: 3, worker: 0, start: 90}
]);
console.log("Harness analytical checks passed.");
