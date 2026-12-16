"use strict";

const $ = id => document.getElementById(id);
const { lengths, presets, models } = globalThis.sftData;
const mode = new URLSearchParams(location.search).get("mode");
const gradient = mode === "gradient", sampling = mode === "sampling";
const palette = ["#235a8a", "#13765e", "#a75c18", "#735a93"];
const eflops = work => `${(work / 1e18).toFixed(2)} EFLOPs`;
const billions = tokens => `${(tokens / 1e9).toFixed(4)} B`;
const gb = bytes => `${(bytes / 1e9).toFixed(2)} GB`;
const number = id => Number($(id).value);

function slider(id, label, min, max, step, value) {
  return `<label>${label}<b id="${id}-value"></b><input id="${id}" type="range"
    min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
}

function select(id, label, options) {
  return `<label>${label}<select id="${id}">${options.map(([value, name]) =>
    `<option value="${value}">${name}</option>`).join("")}</select></label>`;
}

function reflect(id, value) {
  $(`${id}-value`).textContent = value;
  $(id).setAttribute("aria-valuetext", value);
}

function metrics(entries) {
  $("metrics").innerHTML = entries.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join("");
}

function chart({ title, ticks, series, current, max }) {
  const svg = $("plot");
  const width = Math.max(225, svg.clientWidth);
  const height = 280, left = 51, right = width - 21, top = 29, bottom = 237;
  const x = i => left + (right - left) * i / (ticks.length - 1);
  const y = value => bottom - (bottom - top) * value / max;
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const label = (px, py, value, anchor = "start") =>
    `<text x="${px}" y="${py}" text-anchor="${anchor}" fill="#314a56" font-size="11">${value}</text>`;
  const grid = Array.from({length: 5}, (_, i) => {
    const value = max * i / 4;
    return `<line x1="${left}" x2="${right}" y1="${y(value)}" y2="${y(value)}" stroke="#d9e4e7"/>`
      + label(left - 6, y(value) + 4, +(value.toPrecision(3)), "end");
  }).join("");
  const labels = ticks.map((t, i) => ticks.length > 8 && i % (ticks.length === 16 ? 3 : 5) ? "" : label(x(i), bottom + 21, t, "middle")).join("");
  const paths = series.map(({ values, color, name }) =>
    `<polyline fill="none" stroke="${color}" stroke-width="2.5" points="${values.map((value, i) => `${x(i)},${y(value)}`).join(" ")}"/>`
    + values.map((value, i) => ticks.length <= 8 || i === current
      ? `<circle cx="${x(i)}" cy="${y(value)}" r="${i === current ? 5 : 2.8}" fill="${color}"><title>${name} · ${ticks[i]} · ${value.toPrecision(5)}</title></circle>`
      : "").join("")).join("");
  svg.innerHTML = `<title id="plot-title">${title}</title>` + label(left, 15, title) + grid + labels
    + `<line x1="${x(current)}" x2="${x(current)}" y1="${top}" y2="${bottom}" stroke="#82939a" stroke-dasharray="4 4"/>`
    + paths;
  $("legend").innerHTML = series.map(s => `<span><i class="key" style="color:${s.color}"></i>${s.name}</span>`).join("");
}

function gradientValues(p, weight) {
  return [1 - p, p * (1 - p), weight * (1 - p)];
}

function renderGradient() {
  const current = number("probability"), p = current / 20, weight = number("weight") / 100;
  reflect("probability", p.toFixed(2));
  reflect("weight", weight.toFixed(2));
  const names = ["标准 SFT", "DFT", "固定权重 SFT"];
  const values = gradientValues(p, weight);
  metrics(names.map((name, i) => [name + " · 梯度绝对值", values[i].toFixed(4)]));
  const all = Array.from({length: 21}, (_, i) => i / 20);
  chart({ title: "目标 logit 梯度绝对值", ticks: all.map(x => x.toFixed(2)), current, max: 1,
    series: names.map((name,i) => ({ name, color: palette[i], values: all.map(x => gradientValues(x, weight)[i]) })) });
  $("reading").textContent = `横轴为目标 token 概率 p。当前 p = ${p.toFixed(2)}，DFT 梯度为 ${values[1].toFixed(4)}。`;
}

function renderSampling() {
  const p = number("success") / 100, n = number("attempts"), questions = number("questions");
  reflect("success", number("success") + "%");
  reflect("attempts", n + " 条");
  reflect("questions", questions + " 道");
  const coverage = k => 1 - (1 - p) ** k;
  const expected = p ? coverage(n) / p : n;
  metrics([["至少一次通过", (100 * coverage(n)).toFixed(2) + "%"],
    ["预计覆盖题数", (questions * coverage(n)).toFixed(1)],
    ["全部采样并验证", questions * n + " 条"],
    ["首次通过即停 · 期望", (questions * expected).toFixed(1) + " 条"]]);
  const ticks = Array.from({length:16}, (_,i) => i+1);
  chart({title:"覆盖概率与边际增益（%）", ticks, current:n-1, max:100, series:[
    {name:"至少一次通过",color:palette[0],values:ticks.map(k=>100*coverage(k))},
    {name:"恰在第 k 次首次通过",color:palette[1],values:ticks.map(k=>100*p*(1-p)**(k-1))}
  ]});
  $("reading").textContent = `采样上限从 ${n-1} 增至 ${n}，预计多覆盖 ${(questions*p*(1-p)**(n-1)).toFixed(1)} 道题。`;
}

function subtotal(row, fraction, headMode) {
  return row.body + row.attention + row.indexer + row.head * (headMode === "selected" ? fraction : 1);
}

function renderLoad() {
  const key = $("model").value, model = models[key];
  const idx = number("length"), length = lengths[idx], samples = number("samples") * 1000;
  const epoch = number("epoch"), ratio = number("rho"), rho = ratio / 100, head = $("head").value;
  const batch = number("micro"), count = samples * epoch, tokens = count * length;
  const row = model.rows[idx], work = subtotal(row, rho, head);
  const supervised = (length * ratio) / 100;
  const logitPositions = head === "selected" ? supervised : length;
  for (const [id, value] of Object.entries({
    length: `${length.toLocaleString()} token`, samples: `${samples.toLocaleString()} 条`,
    epoch: `${epoch} 轮`, rho: `${ratio}%`, micro: `${batch} 条`,
  })) reflect(id, value);
  $("path").innerHTML = [
    `输入 [${batch}, ${length}]<br>N-gram 表与融合投影`,
    `${model.gdn ? `${model.gdn}× GDN + ${model.gqa}× Gated GQA` :
      `${model.layers}× DSA · 取 ${model.window} 条<br>${model.indexer} 个 Indexer`}`,
    model.k ? `每层激活 ${model.k} / ${model.routed} 个路由专家 + ${model.shared} 个共享专家` : "每层执行 Dense SwiGLU",
    `LM Head · 词表 ${model.vocab.toLocaleString()}<br>${head === "selected" ? "先选择监督行" : "所有位置投影"}`
  ].map(label => `<span>${label}</span>`).join("");
  metrics([
    ["骨干处理位置", billions(tokens)], ["有效标签", billions(tokens * rho)],
    ["LM Head 投影行", billions(logitPositions * count)],
    ["算子小计", eflops(work * count)],
    ["6PD · 矩阵算量基线", eflops(6 * model.budget * tokens)],
    ["整数预算 · BF16 全骨干", gb(2 * model.backboneBudget)],
    ["骨干 BF16 权重", gb(2 * model.total)], ["N-gram BF16 表", gb(2 * model.table)],
    ["骨干名义激活参数", billions(model.active)],
    ["全参数 AdamW · 骨干含权重", gb(16 * model.total)],
    ["单份层输入 · 每 microbatch", gb(2 * batch * length * model.width * model.layers)],
    ["BF16 logits 等效矩阵", gb(2 * batch * logitPositions * model.vocab)]
  ]);
  const kind = $("curve").value;
  const baseline = ["dense", "moe", ...(["moe8", "moe32"].includes(key) ? [key] : [])];
  let series, title;
  if (kind === "capacity") {
    title = "BF16 张量等效容量（GB）";
    series = [
      {name:"各层输入合计", color:palette[0], values:lengths.map(l => 2*batch*l*model.width*model.layers/1e9)},
      {name:"词表投影输出", color:palette[1], values:lengths.map(l => 2*batch*l*model.vocab*(head==="selected"?rho:1)/1e9)}
    ];
  } else if (kind === "routing") {
    title = "MoE 路由对照（EFLOPs）";
    series = ["moe8","moe","moe32"].map((m,i)=>({
      name:"Top-"+models[m].k, color:palette[i],
      values:models[m].rows.map(r=>subtotal(r,rho,head)*count/1e18)
    }));
  } else if (kind === "operators") {
    title = "同一模型的算子训练量（EFLOPs）";
    series = ["body", "attention", "indexer", "head"].filter(col => row[col]).map((col, i) => ({
      name: {body:"骨干与 GDN 已计项", attention:"Attention 核心", indexer:"Indexer 评分", head:"LM Head"}[col],
      color: palette[i],
      values: model.rows.map(r => r[col] * count * (col === "head" && head === "selected" ? rho : 1) / 1e18)
    }));
  } else {
    title = kind === "density" ? "每千个监督 token（TFLOPs）" : "算子训练量小计（EFLOPs）";
    series = baseline.map((m, i) => ({
      name: models[m].name, color: palette[i],
      values: models[m].rows.map(r => kind === "density" ?
        subtotal(r, rho, head) / (rho * r.length) / 1e9 : subtotal(r, rho, head) * count / 1e18)
    }));
  }
  const max = Math.max(...series.flatMap(s => s.values));
  chart({ title, ticks: lengths.map(n => n / 1024 + "K"), series, current: idx, max: Math.max(1, Math.ceil(max * 1.08)) });
  $("reading").textContent = `长度档位 ${length.toLocaleString()} token · ` +
    series.map(s => `${s.name} ${s.values[idx].toLocaleString("zh-CN", {maximumFractionDigits: 2})}`).join(" · ");
}

if (sampling) {
  $("heading").textContent = "拒绝采样的覆盖率与验证预算";
  $("controls").innerHTML = slider("success","单次通过率",0,100,5,20)
    + slider("attempts","每题采样上限",1,16,1,4)
    + slider("questions","题目数量",100,5000,100,1000);
  $("note").textContent = "横轴为每题最多采样的条数 k。各题每次独立、同一通过率，验证器固定。两种策略达到相同覆盖率，提前停止按顺序采样计数，实际时延还取决于并行度。";
} else if (gradient) {
  $("heading").textContent = "标准 SFT 与 DFT 的局部梯度";
  $("controls").innerHTML = slider("probability", "目标 token 概率", 0, 20, 1, 10)
    + slider("weight", "固定监督权重", 0, 100, 5, 50);
  $("note").textContent = "曲线给出同一位置、同一分母下目标 logit 的梯度幅值。p=0 和 p=1 表示极限。";
} else {
  $("heading").textContent = "SFT 训练负载与结构变化";
  $("controls").innerHTML = select("preset", "训练场景", [
    ["custom","自定义（8K 基准）"], ...presets.map((p,i) => [i,p.name])
  ]) + select("model", "当前模型", Object.entries(models).map(([key, m]) => [key, m.name]))
    + slider("samples", "训练样本", 10, 200, 10, 100)
    + slider("length", "每条序列长度", 0, lengths.length - 1, 1, 3)
    + slider("epoch", "Epoch", 1, 6, 1, 2)
    + slider("rho", "有效监督比例", 5, 100, 5, 50)
    + slider("micro", "Microbatch", 1, 8, 1, 1)
    + select("head", "LM Head 路径", [["all","全长投影"],["selected","只投影监督行"]])
    + select("curve", "观察指标", [["total","模型对照"],["operators","算子分解"],["density","单位监督成本"],["capacity","激活与词表容量"],["routing","MoE 路由对照"]]);
  // Compare the three fixed teaching presets independently of the live controls.
  const baseline = $("baselines");
  baseline.hidden = false;
  const rows = presets.flatMap(p => ["dense", "moe"].map(key => ({
    label:p.name.split(" ")[0], key,
    value:6*models[key].budget*p.samples*p.epoch*p.length/1e18
  })));
  const peak = Math.max(...rows.map(r=>r.value));
  baseline.innerHTML = "<strong>三种场景的 6PD 矩阵算量基线（EFLOPs）</strong>" +
    "<p>固定 10 万条、两轮。蓝色为 50B Dense，绿色为 500B-A40 MoE。</p>" +
    rows.map(({label,key,value})=>`<div class="bar"><span>${label}</span><i style="width:${100*value/peak}%;background:${palette[key==="dense"?0:1]}"></i><b>${value.toFixed(2)}</b></div>`).join("");
  $("reproduce").hidden = false;
  $("note").textContent = "横轴为等距排列的长度档位，K = 1024。常驻骨干按 50B / 500B 估算，6PD 档位采用 50B / 40B，路由变体按实际名义激活量。按等长、无 padding 样本估算，忽略逐样本首位的差一；算子小计省略 GDN 分块核心及其反向、通信、查表更新、重计算等。激活读数只计算每层留一份输入和等效 logits 矩阵。";
}

const render = sampling ? renderSampling : gradient ? renderGradient : renderLoad;
$("settings").addEventListener("input", event => {
  if (!gradient && !sampling) {
    if (event.target.id === "curve" && $("curve").value === "routing" && !$("model").value.startsWith("moe")) $("model").value = "moe";
    if (event.target.id === "model" && $("model").value === "dense" && $("curve").value === "routing") $("curve").value = "total";
    if (event.target.id === "preset" && event.target.value !== "custom") {
      const p = presets[event.target.value];
      $("samples").value = p.samples / 1000;
      $("length").value = lengths.indexOf(p.length);
      $("epoch").value = p.epoch;
      $("rho").value = p.ratio;
    } else if (["samples", "length", "epoch", "rho"].includes(event.target.id)) {
      $("preset").value = "custom";
    }
  }
  render();
});
$("settings").addEventListener("reset", () => requestAnimationFrame(render));
window.addEventListener("resize", render);
new ResizeObserver(() => {
  if (window.frameElement) window.frameElement.style.height = `${document.querySelector("main").offsetHeight + 2}px`;
}).observe(document.querySelector("main"));
render();
