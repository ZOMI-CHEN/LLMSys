"use strict";

const defaults = Object.freeze({
  architecture: "flow",
  controlHz: 50,
  horizon: 50,
  executeSteps: 10,
  expertEvals: 10,
  expertMs: 8,
  worldTokens: 200,
  candidates: 16,
  worldHorizon: 16
});

const fixedMs = 25 + 45 + 10;
const shiftStep = 23;
const sample = (start, end, step = 1) =>
  Array.from({length: Math.floor((end - start) / step) + 1}, (_, i) => start + i * step);

function evaluate(input) {
  const values = {...defaults, ...input};
  const {architecture, controlHz, horizon, executeSteps, expertEvals,
    expertMs, worldTokens, candidates, worldHorizon} = values;
  const periodMs = 1000 / controlHz;
  const executed = Math.min(executeSteps, horizon);
  const joint = architecture === "joint";
  const evaluations = architecture === "regression" ? 1 : expertEvals;
  // The joint branch adds an assumed 4 ms per evaluation, independent of token count.
  const policyMs = fixedMs + evaluations * (expertMs + (joint ? 4 : 0));
  const budgetMs = executed * periodMs;
  return {
    policyMs, budgetMs, periodMs, executed,
    marginMs: budgetMs - policyMs,
    spareSlots: horizon - 2 * executed,
    maxHz: 1000 * executed / policyMs,
    coverSeconds: horizon / controlHz,
    passedSteps: Math.ceil(policyMs / periodMs),
    transitions: candidates * worldHorizon,
    pairs: (horizon + (joint ? worldTokens : 0)) ** 2,
    pairRatio: ((horizon + (joint ? worldTokens : 0)) / horizon) ** 2,
    evaluations
  };
}

function tracking(executed, horizon = 50, end = 55) {
  let position = 0;
  let estimatedTarget = 1;
  const data = [];
  for (const step of sample(0, end)) {
    const target = step < shiftStep ? 1 : 1.35;
    const update = step === 0 || (executed > 0 && step % executed === 0);
    if (update) estimatedTarget = target;
    // Without another observation, consume the finite opening action block.
    if (executed > 0 || step < horizon) {
      const displacement = estimatedTarget - position;
      position += Math.sign(displacement) * Math.min(0.07, Math.abs(displacement));
    }
    data.push([step, Math.abs(target - position)]);
  }
  return data;
}

const palette = ["#286399", "#26836c", "#a85429"];

function plot({title, xLabel, yLabel, domainX, domainY, curves, ticksX, ticksY, mark}, width = 520, height = 230) {
  const left = 58;
  const right = width - 19;
  const top = 49;
  const bottom = height - 47;
  const x = value => left + (right - left) * (value - domainX[0]) / (domainX[1] - domainX[0]);
  const y = value => bottom - (bottom - top) * (value - domainY[0]) / (domainY[1] - domainY[0]);
  const label = (x, y, text, format = "") => '<text x="' + x + '" y="' + y + '" ' + format + '>' + text + '</text>';
  const line = (x1, y1, x2, y2, color, dash = "") =>
    '<line x1="' + x1 + '" y1="' + y1 + '" x2="' + x2 + '" y2="' + y2 + '" stroke="' + color + '" stroke-dasharray="' + dash + '"/>';
  const content = [label(13, 21, title, 'class="chart-title"'), label(left, 40, yLabel)];
  for (const tick of ticksY) {
    content.push(line(left, y(tick), right, y(tick), tick === 0 ? "#8394a7" : "#e1e8f0"));
    content.push(label(left - 7, y(tick) + 4, tick, 'text-anchor="end"'));
  }
  for (const tick of ticksX) {
    content.push(line(x(tick), bottom, x(tick), bottom + 5, "#8394a7"));
    content.push(label(x(tick), bottom + 18, tick, 'text-anchor="middle"'));
  }
  content.push(line(left, top, left, bottom, "#8394a7"), line(left, bottom, right, bottom, "#8394a7"));
  content.push(label(right, bottom + 36, xLabel, 'text-anchor="end"'));
  if (mark !== undefined) content.push(line(x(mark), top, x(mark), bottom, "#b06940", "4 4"));
  curves.forEach(({name, values}, i) => {
    const points = values.map(([step, value]) => x(step).toFixed(2) + "," + y(value).toFixed(2));
    const color = palette[i];
    content.push('<polyline points="' + points.join(" ") + '" stroke="' + color + '" stroke-width="2.8" fill="none"/>');
    content.push(line(13 + i * ((width - 20) / curves.length), height - 9, 29 + i * ((width - 20) / curves.length), height - 9, color));
    content.push(label(34 + i * ((width - 20) / curves.length), height - 5, name));
    if (values.length <= 7) {
      for (const [step, value] of values) {
        content.push('<circle cx="' + x(step) + '" cy="' + y(value) + '" r="3.6" fill="' + color + '"><title>' + name + " · " + step + " / " + value + "</title></circle>");
      }
    }
  });
  return content.join("");
}

function chartSpecs(input) {
  const values = {...defaults, ...input};
  const result = evaluate(values);
  const steps = [...new Set([Math.max(1, Math.floor(result.executed / 2)), result.executed, Math.min(values.horizon, result.executed * 2)])];
  const hz = sample(20, 100, 2);
  const margins = steps.map(executeSteps => ({
    name: "K = " + executeSteps,
    values: hz.map(controlHz => [controlHz, evaluate({...values, controlHz, executeSteps}).marginMs])
  }));
  const bounds = margins.flatMap(curve => curve.values.map(point => point[1]));
  const lower = Math.min(-100, Math.floor(Math.min(...bounds) / 100) * 100);
  const upper = Math.max(100, Math.ceil(Math.max(...bounds) / 100) * 100);
  const yStep = Math.ceil((upper - lower) / 600) * 100;
  const candidates = [1, 4, 8, 16, 32];
  const worldHorizons = [...new Set([Math.max(1, Math.floor(values.worldHorizon / 2)), values.worldHorizon, values.worldHorizon * 2])];
  const fast = Math.max(1, Math.floor(result.executed / 2));
  const trackingSteps = [...new Set([0, fast, result.executed])];
  return [{
    title: "动作供给余量", yLabel: "余量 (ms)", xLabel: "控制频率 (Hz)",
    domainX: [20, 100], domainY: [lower, upper], ticksX: [20, 40, 60, 80, 100],
    ticksY: [...new Set([...sample(lower, upper, yStep), 0])].sort((a, b) => a - b),
    curves: margins
  }, {
    title: "显式轨迹搜索", yLabel: "状态转移次数", xLabel: "候选轨迹数",
    domainX: [1, 32], domainY: [0, Math.max(...worldHorizons) * 32], ticksX: candidates,
    ticksY: [0, 8, 16, 24, 32].map(k => k * Math.max(...worldHorizons)),
    curves: worldHorizons.map(worldHorizon => ({
      name: "H = " + worldHorizon,
      values: sample(1,32).map(count => [count, evaluate({...values, candidates: count, worldHorizon}).transitions])
    }))
  }, {
    title: "目标移动后的跟踪", yLabel: "绝对位置误差", xLabel: "控制步",
    domainX: [0, 55], domainY: [0, 1], ticksX: [0, 10, 20, 30, 40, 50], ticksY: [0, 0.25, 0.5, 0.75, 1],
    mark: shiftStep,
    curves: trackingSteps.map(k => ({name: k ? "K = " + k : "开环", values: tracking(k, values.horizon)}))
  }];
}

const svgStyle = 'text{font-family:system-ui,"PingFang SC",sans-serif;font-size:12px;fill:#34445a}.chart-title{font-size:16px;font-weight:700}';

function svg(specs, width, height) {
  return '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="' + specs.map(spec => spec.title).join("、") +
    '" viewBox="0 0 ' + width * specs.length + " " + height + '"><style>' + svgStyle +
    '</style><rect width="100%" height="100%" fill="white"/>' +
    specs.map((spec, index) => '<g transform="translate(' + (index * width) + ' 0)">' + plot(spec, width, height) + '</g>').join("") +
    '</svg>';
}

function mount() {
  const form = document.querySelector("form");
  const frequency = form.elements.controlHz;
  const periodOutput = document.querySelector("#readings");
  const diagram = document.querySelector("#structure");
  const charts = document.querySelector("#charts");
  const inspect = document.querySelector("#inspect");
  let specs;
  function updateInspect() {
    const spec = specs[Number(inspect.elements.chart.value)];
    const control = inspect.elements.sample;
    control.min = spec.domainX[0];
    control.max = spec.domainX[1];
    control.step = 1;
    const selected = Number(control.value);
    inspect.querySelector("output").textContent = spec.curves.map(({name, values}) => {
      const [x, y] = values.reduce((best, point) =>
        Math.abs(point[0] - selected) < Math.abs(best[0] - selected) ? point : best);
      return name + "，" + x + " → " + Number(y.toFixed(2));
    }).join("　");
  }
  function update() {
    const input = {};
    for (const key of Object.keys(defaults)) {
      const value = form.elements[key].value;
      input[key] = key === "architecture" ? value : Number(value);
    }
    form.elements.executeSteps.max = input.horizon;
    input.executeSteps = Math.min(input.horizon, input.executeSteps);
    form.elements.executeSteps.value = input.executeSteps;
    form.elements.expertEvals.disabled = input.architecture === "regression";
    form.elements.worldTokens.disabled = input.architecture !== "joint";
    for (const field of form.querySelectorAll('input[type="range"]')) {
      field.closest("label").querySelector("output").textContent = field.value;
    }
    const result = evaluate(input);
    const structure = {
      regression: ["视觉语言条件", "连续回归头 ×1", "连续动作块"],
      flow: ["视觉语言前缀 / KV", "动作专家 ×" + result.evaluations, "连续动作块"],
      joint: ["视觉语言前缀 / KV", "动作 " + input.horizon + " / 世界 " + input.worldTokens + " tokens ×" + result.evaluations, "动作块 + 未来表征"]
    };
    diagram.innerHTML = structure[input.architecture].map(text => '<span>' + text + '</span>').join('<b aria-hidden="true">→</b>');
    const metrics = [
      ["策略时延", result.policyMs + " ms"],
      ["控制周期", result.periodMs.toFixed(1) + " ms"],
      ["预测覆盖", result.coverSeconds.toFixed(2) + " s"],
      ["供给预算", result.budgetMs.toFixed(1) + " ms"],
      ["理想余量", result.marginMs.toFixed(1) + " ms"],
      ["生成期间经过", result.passedSteps + " 步"],
      ["零余量频率", result.maxHz.toFixed(2) + " Hz"],
      ["换块后再执行 K 步的余量", result.spareSlots + " 步"],
      ["候选状态转移", result.transitions + " 次"],
      ["块内查询配对", result.pairRatio.toFixed(2) + " ×"]
    ];
    periodOutput.innerHTML = metrics.map(([label, value]) => '<div><dt>' + label + '</dt><dd>' + value + '</dd></div>').join("");
    document.querySelector("#deadline").textContent =
      (result.marginMs < 0 ? "推理超过换块期限。" : "推理可按时完成。") +
      (result.spareSlots < 0 ? "按请求时刻对齐，换块后剩余动作不足 K 步。" : "按请求时刻对齐，准时换块可覆盖下一段。");
    specs = chartSpecs(input);
    charts.innerHTML = specs.map(spec => svg([spec], 480, 237)).join("");
    updateInspect();
  }
  form.addEventListener("input", update);
  form.addEventListener("reset", () => {
    for (const control of form.elements) control.disabled = false;
    form.elements.executeSteps.max = Number(form.elements.horizon.defaultValue);
    setTimeout(update, 0);
  });
  inspect.addEventListener("input", updateInspect);
  frequency.value = defaults.controlHz;
  update();
  new ResizeObserver(() => {
    if (window.parent !== window) window.parent.postMessage({type: "world-lab-height", height: document.body.offsetHeight}, "*");
  }).observe(document.body);
}

if (typeof document !== "undefined") mount();
if (typeof module !== "undefined") {
  module.exports = {evaluate, tracking};
  if (require.main === module && process.argv.includes("--verify")) {
    const assert = require("node:assert/strict");


    const normal = evaluate({});
    assert.deepEqual([normal.policyMs, normal.periodMs, normal.budgetMs, normal.marginMs, normal.passedSteps, normal.transitions], [160, 20, 200, 40, 8, 256]);
    assert.equal(evaluate({controlHz: 100}).marginMs, -60);
    assert.equal(evaluate({controlHz: 100, executeSteps: 16}).marginMs, 0);
    assert.equal(evaluate({horizon: 3, executeSteps: 10}).executed, 3);
    assert.equal(evaluate({architecture: "regression"}).policyMs, 88);
    assert.equal(evaluate({architecture: "joint"}).pairRatio, 25);
    assert.equal(evaluate({architecture: "joint", worldTokens: 50}).pairRatio, 4);
    assert.equal(evaluate({architecture: "joint"}).policyMs, 200);
    assert.ok(tracking(0).at(-1)[1] > 0.34);
    assert.equal(tracking(5)[24][1], tracking(10)[24][1]);
    assert.ok(tracking(5)[26][1] < tracking(10)[26][1]);
    assert.ok(tracking(10).at(-1)[1] < 1e-12);
    assert.equal(evaluate({horizon: 16}).spareSlots, -4);
    assert.equal(evaluate({horizon: 20}).spareSlots, 0);
    assert.equal(normal.maxHz, 62.5);
    process.stdout.write(JSON.stringify(normal, null, 2) + "\n");
  }
}
