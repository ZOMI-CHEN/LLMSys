// Fixed-budget generation keeps at most one verified sample per task.
function production(pa, pb, ka, kb, ca, cb, cascade = false) {
  const failB = (1 - pb) ** kb;
  const pass = 1 - (1 - pa) ** ka * failB;
  const cost = kb * cb + ka * ca * (cascade ? failB : 1);
  return {pass, cost, unit: pass > 0 ? cost / pass : Infinity};
}

function tailSeries(initial, retention, injection, rounds) {
  const series = {replace: [initial], mix: [initial], archive: [initial]};
  for (let t = 1; t <= rounds; t++) {
    const last = series.archive[t - 1];
    series.replace.push(retention * series.replace[t - 1]);
    series.mix.push(injection * initial + (1 - injection) * retention * series.mix[t - 1]);
    series.archive.push((t * last + retention * last) / (t + 1));
  }
  return series;
}

if (typeof module !== 'undefined') {
  module.exports = {production, tailSeries};
  if (require.main === module) {
    const assert = require('node:assert/strict');
    const fixed = production(.4, .2, 2, 4, 5, 1);
    const fallback = production(.4, .2, 2, 4, 5, 1, true);
    assert.ok(Math.abs(fixed.pass - .852544) < 1e-12);
    assert.equal(fixed.cost, 14);
    assert.ok(Math.abs(fallback.cost - 8.096) < 1e-12);
    assert.equal(production(0, 0, 2, 4, 5, 1).unit, Infinity);
    assert.equal(production(1, 1, 0, 0, 5, 1).pass, 0);
    for (const rho of [0, .8, 1]) {
      for (const alpha of [0, .2, 1]) {
        const data = tailSeries(.05, rho, alpha, 20);
        const q = (1 - alpha) * rho;
        const expected = q === 1 ? .05 : .05 * (q ** 20 + alpha * (1 - q ** 20) / (1 - q));
        assert.ok(Math.abs(data.mix[20] - expected) < 1e-12);
        assert.ok(Math.abs(data.replace[20] - .05 * rho ** 20) < 1e-12);
      }
    }
    console.log({fixed, fallback, tail: Object.fromEntries(Object.entries(tailSeries(.05, .8, .2, 20)).map(([k,v]) => [k,v[20]]))});
  }
}

function quality(prior, sensitivity, falsePositive) {
  const correct = prior * sensitivity;
  const yieldRate = correct + (1 - prior) * falsePositive;
  return {yieldRate, precision: yieldRate > 0 ? correct / yieldRate : null};
}

// Dedicated replicas per candidate. Rates are hypothetical per-replica service rates.
function systemCost(profile, moe, ka, kb, pb, cascade, pass, preRate, decodeRate, verifyMs, envMs) {
  const secondStage = cascade ? (1 - pb) ** kb : 1;
  const a = ka * secondStage;
  const calls = a + kb;
  const genSec = profile.input / preRate + (profile.output - 1) / decodeRate;
  const phase = genSec + (verifyMs + envMs) / 1000;
  const gpu = genSec * (a * (moe ? 8 : 4) + kb * 4);
  const teacher = moe ? profile.moe : profile.dense;
  const pre = a * teacher.prefill + kb * profile.dense.prefill;
  const dec = a * teacher.decode + kb * profile.dense.decode;
  const twoStages = cascade && ka > 0 && kb > 0;
  return {calls, input: calls * profile.input, output: calls * profile.output, gpu, pre, dec,
          verify: calls * verifyMs / 1000, env: calls * envMs / 1000,
          p95: !calls ? 0 : phase * (twoStages && secondStage > .05 ? 2 : 1),
          perGpuHour: gpu > 0 ? 3600 * pass / gpu : 0};
}
