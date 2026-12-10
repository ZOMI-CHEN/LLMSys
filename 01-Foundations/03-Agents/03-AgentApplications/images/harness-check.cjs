const assert = require("node:assert/strict");
const lab = require("./harness-lab.js");

assert.deepEqual(lab.tokenCost(lab.full, 1), {logical: 41000, ceiling: 28000, hit: 28000, fresh: 13000});
assert.deepEqual(lab.tokenCost(lab.external, 0.5), {logical: 6950, ceiling: 5050, hit: 2525, fresh: 4425});
assert.equal(lab.tokenCost(lab.external, 0, 6050).fresh, 13000);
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
console.log("Harness analytical checks passed.");
