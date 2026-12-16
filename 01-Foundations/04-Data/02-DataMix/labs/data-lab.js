// All lengths count token positions. Packed segments include their delimiter.
function temperature(weights, t) {
  const powers = weights.map((w) => Math.pow(w, 1 / t));
  const total = powers.reduce((a, b) => a + b);
  return powers.map((x) => x / total);
}
function informative(p, g) {
  return 1 - p ** g - (1 - p) ** g;
}
function rollout(tasks, group, prompt, output, p, rate) {
  const count = tasks * group;
  return {
    count,
    generated: count * output,
    inputs: count * prompt,
    passed: count * p,
    mixed: tasks * informative(p, group),
    hours: count * output / rate / 3600,
  };
}
function pack(lengths, limit, method) {
  const items = lengths.map((n, i) => ({ n, i }));
  if (method === "bfd") items.sort((a, b) => b.n - a.n);
  const bins = [];
  for (const item of items) {
    if (item.n > limit || item.n <= 0) throw Error("Segment outside capacity");
    let selected;
    for (const bin of method === "seq" ? bins.slice(-1) : bins) {
      if (
        method !== "pad" && bin.space >= item.n &&
        (!selected || bin.space < selected.space)
      ) selected = bin;
    }
    if (!selected) {
      selected = { space: limit, items: [] };
      bins.push(selected);
    }
    selected.space -= item.n;
    selected.items.push(item);
  }
  return bins;
}

// With probability shared, all members of a group reuse one Bernoulli outcome.
// A fixed 32-bit LCG makes the finite-sample check reproducible in Node and browsers.
function simulateGroups(tasks, groupSize, p, shared, seed = 52) {
  function next() {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  let mixed = 0;
  for (let task = 0; task < tasks; task++) {
    if (next() < shared) continue;
    let successes = 0;
    for (let draw = 0; draw < groupSize; draw++) {
      if (next() < p) successes++;
    }
    if (successes > 0 && successes < groupSize) mixed++;
  }
  return mixed;
}

// Normalize pair counts by sequence length to report mean FLOPs per token.
function trainingCost(model, length) {
  const causal = (length + 1) / 2;
  const k = Math.min(length, model.topK);
  const selected = (k * (k + 1) / 2 + (length - k) * k) / length;
  const fullCost = causal * model.perCausalPair;
  const selectedCost = selected * model.perSelectedPair;
  return {
    fullCost,
    selectedCost,
    total: model.perToken + fullCost + selectedCost,
  };
}

if (typeof module !== "undefined") {
  module.exports = {
    temperature,
    informative,
    rollout,
    pack,
    simulateGroups,
    trainingCost,
  };
}
