/* Shared analytical model for the interactive page and the Node verification. */
(function (root) {
  const full = [1000, 5000, 9000, 13000, 13000];
  const external = [1000, 1300, 1350, 1400, 1900];
  const candidates = [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60];
  const architectures = {
    dense: {name: "LLMSys-50B Dense", nominal: 50e9, active: 50416609280, shape: "64 层 · [GDN, GDN, GDN, Gated GQA] × 16 · Dense FFN"},
    moe: {name: "LLMSys-500B-A40 MoE", nominal: 40e9, active: 39340422144, shape: "48 层 · DSA · 每 4 层共享索引 · 256 路由专家 / Top-16 + 1 共享"}
  };

  function tokenCost(lengths, reuse, extra = 0) {
    const logical = lengths.reduce((a, b) => a + b, extra);
    const ceiling = lengths.slice(1).reduce((total, length, i) => total + Math.min(length, lengths[i]), 0);
    const hit = Math.round(reuse * ceiling);
    return { logical, ceiling, hit, fresh: logical - hit };
  }

  // One logical prefix snapshot per sequence, using the frozen model-spec layouts.
  function prefixSnapshot(model, tokens, sequences = 1) {
    if (model === "dense") {
      return [
        {name: "Gated GQA · KV", bytes: sequences * tokens * 16 * 2 * 4 * 256 * 2},
        {name: "GDN · Recurrent state", bytes: sequences * 48 * 64 * 128 * 128 * 4},
        {name: "GDN · Conv1D state", bytes: sequences * 48 * 12288 * 4 * 2}
      ];
    }
    return [
      {name: "DSA · Latent KV", bytes: sequences * tokens * 48 * (512 + 64) * 2},
      {name: "DSA · Indexer key", bytes: sequences * tokens * 12 * 128 * 2}
    ];
  }

  function restoreTransfer(model, tokens, sequences, bandwidthGBs, budgetMs) {
    const components = prefixSnapshot(model, tokens, sequences);
    const bytes = components.reduce((total, item) => total + item.bytes, 0);
    return { components, bytes, milliseconds: bytes / (bandwidthGBs * 1e6), requiredGBs: bytes / (budgetMs * 1e6) };
  }

  function checkpoint(steps, interval, probability, save) {
    const segment = k => probability === 0 ? k : Math.expm1(-k * Math.log1p(-probability)) / probability;
    const fullSegments = Math.floor(steps / interval);
    const tail = steps % interval;
    return fullSegments * (segment(interval) + save) + (tail ? segment(tail) + save : 0);
  }

  function monteCarlo(steps, interval, probability, save, runs, seed) {
    let state = seed >>> 0;
    let mean = 0, m2 = 0;
    for (let trial = 1; trial <= runs; trial++) {
      let elapsed = 0;
      for (let saved = 0; saved < steps; saved += interval) {
        const size = Math.min(interval, steps - saved);
        let streak = 0;
        while (streak < size) {
          state = (Math.imul(1664525, state) + 1013904223) >>> 0;
          streak = state / 4294967296 < probability ? 0 : streak + 1;
          elapsed++;
        }
        elapsed += save;
      }
      const delta = elapsed - mean;
      mean += delta / trial;
      m2 += delta * (elapsed - mean);
    }
    return {mean, standardError: Math.sqrt(m2 / (runs * (runs - 1)))};
  }

  function retry(shots, failed, workers, seconds) {
    const initial = Math.ceil(shots / workers) * seconds;
    const fullRetry = failed ? initial : 0;
    const localRetry = Math.ceil(failed / workers) * seconds;
    return {initial, fullRetry, localRetry, full: initial + fullRetry, local: initial + localRetry,
      fullJobs: shots + (failed ? shots : 0), localJobs: shots + failed};
  }

  function scheduleBatches(count, workers, seconds, offset = 0) {
    return Array.from({length: count}, (_,i) => ({
      shot: i + 1,
      worker: i % workers,
      start: offset + Math.floor(i / workers) * seconds
    }));
  }

  const api = {full, external, candidates, architectures, tokenCost, restoreTransfer, checkpoint, monteCarlo, retry, scheduleBatches};
  if (typeof module === "object" && module.exports) module.exports = api;
  else root.HarnessLab = api;
})(globalThis);
