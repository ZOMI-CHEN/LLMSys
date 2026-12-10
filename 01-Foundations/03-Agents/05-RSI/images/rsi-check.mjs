import assert from "node:assert/strict";
import {budget, defaults, objective, search, selection, workflow} from "./rsi-lab.mjs";

const curves = search(defaults);
assert.deepEqual(curves, search(defaults));
for (const {points} of curves) {
    assert.equal(points.length, defaults.budget);
    assert.ok(Math.abs(points[0][1] - objective(defaults.start)) < 1e-12);
    assert.ok(points.every(([, y], i) => i === 0 || y >= points[i - 1][1] - 1e-12));
}
assert.ok(curves[0].points.at(-1)[1] < 0.751);
assert.deepEqual([1, 2, 3].map(p => workflow(3, p, 1024, 256, 0.2).parallel.seconds), [7, 5, 3]);
assert.equal(workflow(3, 2, 1024, 256, 0.05).conditional.p95, 2);
assert.equal(workflow(3, 2, 1024, 256, 0.06).conditional.p95, 5);
assert.ok(Math.abs(selection(50, 1, 0.6) - 0.6) < 1e-12);
assert.ok(Math.abs(selection(1, 3, 0.6) - (1 - 0.4 ** 3)) < 1e-12);
assert.ok(selection(50, 100, 0.6) > selection(100, 100, 0.6));
const resources = budget(20, 8, 50, 4096, 1, 0);
assert.equal(resources.runs, 8000);
assert.equal(resources.evaluated, 32768000);
console.log(JSON.stringify({
    search: curves.map(({name, points, hits}) => ({name, finalMean: points.at(-1)[1], hits})),
    selection: selection(50, 100, 0.6), resources
}, null, 2));
