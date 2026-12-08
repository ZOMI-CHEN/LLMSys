"use strict";

const scaling = {
  chinchilla(compute, parameters) {
    const [floor, a, b, alpha, beta] = [1.69, 406.4, 410.7, 0.34, 0.28];
    const tokens = n => compute / (6 * n);
    const loss = n => floor + a * n ** -alpha + b * tokens(n) ** -beta;
    const optimum = (alpha * a / (beta * b)) ** (1 / (alpha + beta))
      * (compute / 6) ** (beta / (alpha + beta));
    return { tokens: tokens(parameters), loss: loss(parameters), optimum,
      optimumTokens: tokens(optimum), optimumLoss: loss(optimum) };
  },

  fullSuccess(probability, steps) {
    return probability ** steps;
  },

  mixedRollout(probability, group, samples) {
    const mixed = Math.max(0, 1 - probability ** group - (1 - probability) ** group);
    const prompts = Math.floor(samples / group);
    return { mixed, prompts, used: prompts * group, expected: prompts * mixed };
  },

  bestOf(probability, count, selectCorrect = 1) {
    if (probability === 1) return selectCorrect;
    return -Math.expm1(count * Math.log1p(-probability)) * selectCorrect;
  },

  agent(probability, steps, tries) {
    const stage = scaling.bestOf(probability, tries);
    const expectedTries = Array.from({ length: tries }, (_, i) => (1 - probability) ** i)
      .reduce((sum, term) => sum + term, 0);
    const reached = Array.from({ length: steps }, (_, i) => stage ** i)
      .reduce((sum, term) => sum + term, 0);
    return { stage, success: stage ** steps, expectedTries,
      totalTries: reached * expectedTries };
  },

  team(parallel, overhead, topology, count) {
    const edges = topology === "mesh" ? count * (count - 1) / 2 : count - 1;
    const time = 1 - parallel + parallel / count + overhead * edges;
    return { edges, time, speedup: 1 / time };
  },
};

if (typeof module !== "undefined") {
  module.exports = scaling;
  if (require.main === module) {
    const assert = require("node:assert/strict");
    const close = (actual, expected, tolerance = 1e-8) =>
      assert.ok(Math.abs(actual - expected) < tolerance, String(actual));
    const fit = scaling.chinchilla(6e23, 50e9);
    close(fit.tokens, 2e12);
    close(fit.optimum / 1e9, 32.7888070679);
    close(fit.loss, 1.9312570153);
    close(fit.optimumLoss, 1.9292437758);
    close(scaling.fullSuccess(0.95, 20), 0.3584859224);
    close(scaling.mixedRollout(0.2, 4, 64).expected, 9.4208);
    close(scaling.mixedRollout(0.2, 8, 64).expected, 6.65780224);
    close(scaling.bestOf(0.2, 8), 0.83222784);
    close(scaling.bestOf(1, 64, 0.5), 0.5);
    close(scaling.bestOf(0, 64), 0);
    close(scaling.agent(0.8, 10, 2).success, 0.66483263599);
    close(scaling.agent(1, 10, 3).totalTries, 10);
    close(scaling.agent(0, 10, 3).totalTries, 3);
    for (const [topology, best] of [["star", 7], ["mesh", 4]]) {
      const choices = Array.from({ length: 32 }, (_, i) => i + 1);
      const speed = n => scaling.team(0.9, 0.02, topology, n).speedup;
      assert.equal(choices.reduce((a, b) => speed(a) >= speed(b) ? a : b), best);
      close(speed(1), 1);
    }
    console.log("Scaling Law default and boundary cases passed.");
  }
}
