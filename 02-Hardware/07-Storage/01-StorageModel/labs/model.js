// GB = 10^9 bytes, request sizes in bytes. Times are seconds (load) or μs (lookup).
"use strict";
const storage = (() => {
  const models = {
    Dense: {name: "LLMSys-50B", layers: 64, params: 50416609280, active: 50416609280, experts: 0},
    MoE: {name: "LLMSys-500B-A40", layers: 48, params: 501384950784, active: 39340422144,
          experts: 48 * 257 * 40108032},
  };
  const tables = 4, row = 512 * 2, embedding = tables * 39062500 * 512;
  const sizes = {BF16: 2, INT8: 1, INT4: 0.5};
  function parts(model, dtype) {
    const m = models[model];
    return [m.params - m.experts, m.experts, embedding].map(n => n * sizes[dtype] / 1e9);
  }
  function load(p) {
    const [base, experts, table] = parts(p.model, p.dtype);
    const gb = (p.scope === "表" ? 0 : base + experts) + (p.scope === "Backbone" ? 0 : table);
    const rates = {SSD: p.ssd};
    if (p.path === "暂存") rates.DRAM = p.dram / 2;
    rates.Link = p.link;
    rates.HBM = p.write;
    const bw = Math.min(...Object.values(rates));
    const limit = Object.keys(rates).filter(k => rates[k] === bw);
    return {gb, rates, bw, limit, time: gb / bw, spare: p.capacity - p.reserve - gb};
  }

  // A slot stays occupied from issue through the return of the compacted row.
  // Independent fixed delays overlap. Each transfer stage is a FIFO server.
  const probe = 0.1;
  const profiles = {
    "host": {latency: 1, grain: 1024, source: 100},
    "固态盘": {latency: 80, grain: 4096, source: 10},
  };
  // Q is time-averaged occupancy. L includes all waiting and transfer.
  function steadyIO(bytes, q, latencyUs, limitGBs) {
    const iops = q * 1e6 / latencyUs;
    const required = iops * bytes / 1e9;
    const minimumUs = q * bytes / (limitGBs * 1000);
    return {iops, required, minimumUs, feasible: required <= limitGBs};
  }
  function stage(p) {
    const a = p.grain / (1000 * p.source), b = row / (1000 * p.link);
    const q = Math.min(p.depth, p.ready);
    const cycle = p.latency + a + b;
    const period = Math.max(cycle / q, a, b);
    return {a, b, q, cycle, bandwidth: row / (1000 * period),
            saturation: Math.ceil(cycle / Math.max(a, b))};
  }
  function timeline(p, count) {
    const {a, b, q} = stage(p), rows = [];
    for (let i = 0; i < count; i++) {
      const issue = rows[i-q]?.done ?? probe;
      const start = Math.max(issue + p.latency, rows[i-1]?.read ?? 0);
      const read = start + a, send = Math.max(read, rows[i-1]?.done ?? 0);
      rows.push({issue, start, read, send, done: send + b});
    }
    return rows;
  }
  function lookup(p) {
    const h = p.hit / 100, rows = timeline(p, tables);
    let mean = 0, wait = 0, cdf = 0, p99 = null;
    const distribution = [1,4,6,4,1].map((choose,k) => {
      const prob = choose * h ** (tables-k) * (1-h) ** k;
      const time = k ? rows[k-1].done : probe;
      mean += prob * time;
      wait += prob * Math.max(0, time - p.window);
      cdf += prob;
      if (cdf >= 0.99 - 1e-12 && p99 === null) p99 = time;
      return {k, prob, time};
    });
    return {...stage(p), rows, mean, wait, p99, distribution, miss: 1-h**tables,
            lowerBytes: tables * (1-h) * p.grain, misses: tables * (1-h), linkBytes: tables * (1-h) * row};
  }
  return {models, sizes, embedding, row, parts, load, profiles, stage, timeline, lookup, probe, steadyIO};
})();
if (typeof module !== "undefined") module.exports = storage;
