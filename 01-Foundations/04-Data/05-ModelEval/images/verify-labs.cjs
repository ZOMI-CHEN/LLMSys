// Run from any directory with Node.js. Checks the same functions used by the page.
const assert = require('node:assert/strict');
const { horizons, horizon, training, sampling, sigmoid, needlePositions } = require('./eval-model.js');

function close(actual, expected, eps = 1e-10) {
  assert.ok(Math.abs(actual - expected) < eps, actual + ' versus ' + expected);
}
training(8, .30).forEach((value, index) => close(value, [1.927, 80.5, 73.3, 81.8][index]));
close(training(8, .80)[1] - training(8, .30)[1], 6);
close(training(8, .80)[3] - training(8, .30)[3], -4);
for (const [, t50, t80] of horizons) {
  close(horizon(t50, t50, t80), .50);
  close(horizon(t80, t50, t80), .80);
}
close(sigmoid(3) + sigmoid(-3), 1);
close(sampling(.35, 8)[0], sampling(.5775, 4)[0]);
close(sampling(.35, 1)[0], .35);
close(sampling(.35, 8)[1], .35**8);
for (const n of [32768, 131072, 262144, 1048576]) {
  for (const depth of [0,.25,.5,.75,1]) {
    for (const count of [1,3,5]) {
      const indices = needlePositions(n, depth, count);
      assert.equal(new Set(indices).size, count);
      assert.ok(indices.every(i => Number.isInteger(i) && i >= 0 && i < n));
      assert.deepEqual(indices,[...indices].sort((a,b) => a-b));
    }
  }
}
assert.deepEqual(needlePositions(131072,.5,1), [65536]);
console.log('Checkpoint, IRT, token budgets, six METR thresholds and 60 insertion configurations passed.');
const {delivery, upper} = require('./eval-model.js');
close(delivery(.35,8,.8), .8*(1-.65**8));
close(delivery(.35,8,0),0);
assert.ok(upper(2994)>.001 && upper(2995)<.001);
const fs = require('node:fs');
const path = require('node:path');
const result = JSON.parse(fs.readFileSync(path.join(__dirname,'../results/scheduler.json')));
close(result.grid[8][9].delay,5.012);
close(result.grid[8][9].tokens / result.grid[8][0].tokens,.11125);
const payload = fs.readFileSync(path.join(__dirname,'scheduler-data.js'),'utf8');
assert.deepEqual(JSON.parse(payload.slice('const schedule = '.length,-2)),result);
console.log('Verifier, zero-failure bounds and scheduler data passed.');
