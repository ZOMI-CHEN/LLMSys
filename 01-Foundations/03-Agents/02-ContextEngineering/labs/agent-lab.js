"use strict";

const palette = ["#416d96", "#527e68", "#a37631", "#775c96", "#427d89", "#a45657", "#75808b"];
const fmt = (n, digits = 1) => n.toLocaleString("zh-CN", { maximumFractionDigits: digits });
const percent = n => fmt(n * 100, 0) + "%";
const k = n => fmt(n / 1000) + "K";
const m = n => fmt(n / 1e6, 3) + "M";
const lab = document.querySelector("#lab");
const el = id => document.getElementById(id);

function slider(id, title, min, max, step, value) {
  return `<label for="${id}">${title}<output id="${id}-value" for="${id}"></output>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${value}"></label>`;
}

function input(id, format = fmt) {
  const value = el(id).valueAsNumber;
  el(id + "-value").textContent = format(value);
  return value;
}

function legend(items) {
  return `<div class="legend">${items.map(({name, color}) =>
    `<span><i class="swatch" style="background:${color}"></i>${name}</span>`).join("")}</div>`;
}

function readouts(items) {
  return `<div class="readouts">${items.map(([name, value]) =>
    `<div>${name}<strong>${value}</strong></div>`).join("")}</div>`;
}

function table(head, rows) {
  return `<table><thead><tr>${head.map(h => `<th scope="col">${h}</th>`).join("")}</tr></thead>
    <tbody>${rows.map(row => `<tr>${row.map(cell => `<td>${cell}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}

function plot(title, series, {xName, xTicks, yFormat = fmt, max, marks = [], width = 640} = {}) {
  const height = 228;
  const left = 59, right = width - 16, top = 12, bottom = height - 49;
  const all = series.flatMap(s => s.data);
  const xMin = xTicks[0][0], xMax = xTicks.at(-1)[0];
  const yMax = max ?? Math.max(1, ...all.map(p => p[1])) * 1.03;
  const x = val => left + (val - xMin) * (right - left) / (xMax - xMin || 1);
  const y = val => bottom - val * (bottom - top) / yMax;
  let content = "";
  for (let i = 0; i <= 4; i++) {
    const value = i * yMax / 4;
    content += `<path d="M${left},${y(value)} H${right}" stroke="#dbe3ea"/>
      <text class="axis" x="${left - 7}" y="${y(value) + 4}" text-anchor="end">${yFormat(value)}</text>`;
  }
  for (const [value, label] of xTicks) {
    content += `<text class="axis" x="${x(value)}" y="${bottom + 17}" text-anchor="middle">${label}</text>`;
  }
  for (const mark of marks.filter(v => v.x >= xMin && v.x <= xMax)) {
    content += `<path d="M${x(mark.x)},${top} V${bottom}" stroke="#647688" stroke-dasharray="3 4"><title>${mark.label}</title></path>`;
  }
  for (const {name, data, color, dashed} of series) {
    const points = data.map(([a, b]) => `${x(a).toFixed(2)},${y(b).toFixed(2)}`).join(" ");
    content += `<polyline points="${points}" fill="none" stroke="${color}" stroke-width="2.2"
      ${dashed ? 'stroke-dasharray="6 4"' : ""}><title>${name}</title></polyline>`;
    for (const [a, b] of data) {
      content += `<circle cx="${x(a)}" cy="${y(b)}" r="2.0" fill="${color}"><title>${name} · ${fmt(a)} · ${yFormat(b)}</title></circle>`;
    }
  }
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${title}">
    ${content}<text class="axis" x="${(left+right)/2}" y="${height-10}" text-anchor="middle">${xName}</text></svg>`;
}

function build(title, controls, hint, update) {
  lab.innerHTML = `<h1>${title}</h1><div class="controls">${controls}</div>
    <div id="results"></div><p class="hint">${hint}</p>`;
  lab.addEventListener("input", update);
  update();
}

function budget() {
  const colors = ["#789bbb", "#a7bfdb", "#9d90bc", "#78ae99", "#d4b277", "#91b8c5", "#a4a6b0"];
  build("64K Context Window 动态装配",
    slider("history", "历史交互", 0, 32, 1, 12) +
    slider("evidence", "外部知识", 0, 36, 1, 14) +
    slider("tools", "工具返回结果", 0, 24, 1, 8),
    "单位为千 Token。系统指令、任务状态、长期记忆及输出预留固定。超过窗口后需换出或压缩，再发起模型调用。",
    () => {
      const sizes = [5, 2, input("history", n => n + "K"), input("evidence", n => n + "K"),
        2, input("tools", n => n + "K"), 8];
      const parts = ["系统指令与工具", "任务状态", "历史交互", "外部知识", "长期记忆", "工具观测", "输出预留"];
      const total = sizes.reduce((a, b) => a + b, 0);
      const items = sizes.map((value, i) => ({name: `${parts[i]} · ${value}K`, value, color: colors[i]}));
      let remaining = 64;
      const bar = items.map(({name, value, color}) => {
        const shown = Math.min(remaining, value);
        remaining -= shown;
        return `<div style="width:${shown/64*100}%;background:${color}" title="${name}"></div>`;
      }).join("");
      el("results").innerHTML = readouts([["输入 Token", (total - 8) + "K"],
        ["总预算需求", total + "K / 64K"], [total > 64 ? "超出容量" : "剩余空间", Math.abs(64 - total) + "K"]])
        + `<div class="bar" role="img" aria-label="64K 上下文占用">${bar}</div>${legend(items)}`;
    });
}

function contextTrace(turns, delta, window, stable, reuse) {
  const names = ["完整历史", "滑动窗口", "定期压缩", "按需加载", "定期清理工具结果"];
  const historyBase = 7000;
  const summary = 2000;
  const stub = Math.min(delta, 250);
  const rows = names.map(() => []);
  for (let turn = 1; turn <= turns; turn++) {
    const h = turn - 1;
    const cycles = Math.floor(h / window), recent = h % window;
    const checkpoint = h > 0 && recent === 0;
    const logical = [
      historyBase + h * delta,
      historyBase + Math.min(h, window) * delta,
      historyBase + (cycles ? summary + recent * delta : h * delta),
      8000,
      historyBase + cycles * window * stub + recent * delta,
    ];
    const rewritten = [false, h > window, checkpoint, true, checkpoint];
    for (let i = 0; i < names.length; i++) {
      const prev = rows[i].at(-1);
      const reusable = rewritten[i] ? stable : Math.min(prev?.logical ?? 0, logical[i]);
      const cached = prev ? Math.floor(reusable * reuse / 100) : 0;
      const uncached = logical[i] - cached;
      const generated = 250;
      const compressNow = i === 2 && checkpoint;
      const auxiliaryInput = compressNow ? historyBase + window * delta + (cycles > 1 ? summary : 0) : 0;
      const auxiliaryOutput = compressNow ? summary : 0;
      const cumulative = (prev?.cumulative ?? 0) + uncached + generated + auxiliaryInput + auxiliaryOutput;
      rows[i].push({turn, logical:logical[i], cached, uncached, generated, auxiliaryInput, auxiliaryOutput, cumulative});
    }
  }
  return names.map((name, i) => ({name, color:palette[i], rows:rows[i]}));
}

function prefixComparison(before, after, hitBefore, hitAfter) {
  const summarize = (logical, rate) => {
    const cached = Math.floor(logical * rate / 100);
    return {logical, cached, uncached:logical-cached};
  };
  return [summarize(before, hitBefore), summarize(after, hitAfter)];
}

function context() {
  build("上下文与缓存联合仿真",
    slider("turns", "任务执行轮数", 8, 120, 1, 80) +
    slider("delta", "每轮新增历史", 500, 6000, 500, 2500) +
    slider("window", "压缩 / 清理周期", 2, 16, 1, 6) +
    slider("stable", "改写后可复用的固定前缀", 0, 7000, 500, 0) +
    slider("reuse", "相同前缀的缓存保留率", 0, 100, 5, 100) +
    slider("before", "对照：原输入", 1000, 56000, 1000, 50000) +
    slider("after", "对照：编辑后输入", 1000, 56000, 1000, 20000) +
    slider("hit-before", "对照：原前缀命中率", 0, 100, 5, 90) +
    slider("hit-after", "对照：新前缀命中率", 0, 100, 5, 0) +
    '<label>查看策略<select id="strategy"><option value="0">完整历史</option><option value="1">滑动窗口</option><option value="2" selected>定期压缩</option><option value="3">按需加载</option><option value="4">定期清理工具结果</option></select></label>',
    "超出 56K 的逻辑输入为理论需求。假设内容相同的前缀按所选比例驻留，改写轮仅复用指定的固定前缀，后续轮次从新的前缀继续。清理模型把旧工具结果换成每轮 250 Token 的占位。假设缓存只复用已处理的输入前缀，每轮输出 250 Token。摘要输入和输出单列，检索和 I/O 未计入。累计为 Token 处理量。",
    () => {
      const turns = input("turns"), delta = input("delta", k), window = input("window");
      const stable = input("stable", k), reuse = input("reuse", x=>x+"%");
      const trace = contextTrace(turns, delta, window, stable, reuse);
      const [old, edited] = prefixComparison(input("before", k), input("after", k),
        input("hit-before", x=>x+"%"), input("hit-after", x=>x+"%"));
      const opts = {xName:"调用轮次", xTicks:[[1,"1"],[Math.floor(turns/2),fmt(Math.floor(turns/2))],[turns,fmt(turns)]]};
      const makeSeries = (item, key) => ({name:item.name,color:item.color,data:item.rows.map(r=>[r.turn,r[key]])});
      const selected = trace[Number(el("strategy").value)];
      const logical = trace.map(s=>makeSeries(s,"logical"));
      logical.push({name:"56K 输入上限",color:palette[6],dashed:true,data:[[1,56000],[turns,56000]]});
      const selectedSeries = [["逻辑输入","logical"],["未缓存输入","uncached"],["辅助输入","auxiliaryInput"],["辅助输出","auxiliaryOutput"],["主模型生成","generated"]]
        .map(([name,key],i)=>makeSeries({...selected,name,color:palette[i]},key));
      const columns = ["logical","cached","uncached","generated","auxiliaryInput","auxiliaryOutput","cumulative"];
      const csv = [
        "strategy,turn,logical_input_tokens,cached_prefix_tokens,uncached_input_tokens,generated_output_tokens,auxiliary_input_tokens,auxiliary_output_tokens,cumulative_processed_tokens,history_increment,edit_interval,stable_prefix,reuse_percent",
        ...trace.flatMap(s=>s.rows.map(r=>[s.name,r.turn,...columns.map(key=>r[key]),delta,window,stable,reuse].join(","))),
      ].join("\n");
      el("results").innerHTML = "<h2>单轮编辑对照</h2>"
        + table(["状态","逻辑输入","缓存前缀","新算输入"], [old,edited].map((r,i)=>[i?"编辑后":"编辑前",k(r.logical),k(r.cached),k(r.uncached)]))
        + readouts([["逻辑输入变化",fmt((edited.logical / old.logical-1)*100)+"%"],["新算输入差额",k(edited.uncached-old.uncached)]])
        + "<h2>任务轨迹</h2>" + legend(logical)
        + plot("各策略逻辑输入",logical,{...opts,yFormat:k})
        + legend(selectedSeries) + plot("所选策略的单轮 Token",selectedSeries,{...opts,yFormat:k})
        + plot("累计 Token 处理量",trace.map(s=>makeSeries(s,"cumulative")),{...opts,yFormat:m})
        + table(["策略（末轮）","逻辑输入","缓存前缀","未缓存输入","主输出","辅助输入","辅助输出","累计处理量"],trace.map(s=>[s.name,...columns.map(key=>k(s.rows.at(-1)[key]))]))
        + `<p><a download="agent-context-trace.csv" href="data:text/csv;charset=utf-8,${encodeURIComponent("\ufeff" + csv)}">下载完整逐轮数据（CSV）</a></p>`;
    });
}

function models(data) {
  build("相同知识工作集的模型计算路径",
    '<label>参考模型<select id="model"><option value="dense">LLMSys-50B Dense</option><option value="moe">LLMSys-500B-A40 MoE</option></select></label>' +
    '<label>命中前缀占输入比例<select id="prefix"><option>0</option><option>50</option><option>90</option></select></label>' +
    '<label>输入 Token<select id="length"></select></label>\n<label>观察范围<select id="range"><option value="full">全窗口</option><option value="short">2Ki 拐点附近</option></select></label>',
    "复用仓库配置和估算器。Batch=1，KV 与索引 Key 为 BF16，GDN 循环状态为 FP32。Dense 前缀命中假定已有同位置的 GDN 检查点。输出头只算最后一个位置。混合 Dense 的 GDN chunkwise 核未计入，MoE 未计通信。曲线提供算子小计及持有完整工作集的状态容量。",
    () => {
      const alias = el("model").value, fraction = el("prefix").value;
      const model = data[alias], samples = model.prefix[fraction];
      if (!el("length").options.length) {
        el("length").innerHTML = samples.map(({length}) => `<option value="${length}" ${length===8192?"selected":""}>${fmt(length)}</option>`).join("");
      }
      const length = Number(el("length").value), row = samples.find(p => p.length === length);
      const state = alias === "dense" ? "48 × GDN + 16 × Gated GQA → Dense SwiGLU" :
        "48 × DSA + 12 组共享索引 → 16 路由专家 + 1 共享专家";
      const by = (name, key, color) => ({name, color,data:samples.map(p => [p.length,p[key]/1e12])});
      const flops = [by("投影、FFN 与输出头","linear",palette[0]),by("Attention 主计算","attention",palette[1]),
        by("DSA 索引评分","index",palette[2]),by("其他计入算子","other",palette[4])];
      const totals = Object.entries(model.prefix).map(([mode, values], i) =>
        ({name:`前缀 ${mode}%`, color:palette[i+2], data:values.map(p=>[p.length,p.total/1e12])}));
      const caches = [["主 KV / MLA 潜状态","main_kv_bytes"],["索引 Key","index_key_bytes"],
        ["GDN 循环状态","recurrent_state_bytes"],["短卷积状态","convolution_state_bytes"]]
        .map(([name,key], i) => ({name, color:palette[i], data:samples.map(p=>[p.length,p[key]/2**20])}));
      const short = el("range").value === "short";
      const rangeEnd = short ? 8192 : 65536;
      const withinRange = series => series.map(item =>
        ({...item, data:item.data.filter(([length]) => length <= rangeEnd)}));
      const opts = {xName:"输入 Token", xTicks:short ? [[512,"512"],[2048,"2Ki"],[4096,"4Ki"],[8192,"8Ki"]] : [[512,"512"],[16384,"16Ki"],[32768,"32Ki"],[49152,"48Ki"],[65536,"64Ki"]],
        marks:[{x:length,label:"当前读数"}]};
      const pairs = alias === "moe" ? [
        {name:"可见历史 / 新 Query",color:palette[0],data:samples.map(p=>[p.length,p.causal_pairs/p.new])},
        {name:"实际选中 / 新 Query",color:palette[1],data:samples.map(p=>[p.length,p.selected_pairs/p.new])},
      ] : [];
      const cache = caches.reduce((s,c)=>s+c.data.find(p=>p[0]===length)[1],0);
      el("results").innerHTML = `<p><strong>${state}</strong></p>` + readouts([
        ["命中 / 新算", fmt(row.cached,0)+" / "+fmt(row.new,0)],
        ["Prefill 算子小计",fmt(row.total/1e12,2)+" TFLOPs"],
        ["状态驻留",fmt(cache,2)+" MiB"]])
        + `<div class="panel"><div><h2>前缀命中与 Prefill（TFLOPs）</h2>${plot("不同前缀比例", withinRange(totals), opts)}${legend(totals)}</div>
        <div><h2>当前前缀下的算子分解（TFLOPs）</h2>${plot("算子分解", withinRange(flops), opts)}${legend(flops)}</div></div>
        <h2 style="font-size:1rem">工作集状态（MiB）</h2>${plot("工作集缓存状态容量", withinRange(caches), opts)}${legend(caches)}`
        + (pairs.length ? `<h2 style="font-size:1rem">DSA 每个新 Query 的平均配对数</h2>
        ${plot("DSA 每个新 Query 的平均配对数", withinRange(pairs), opts)}${legend(pairs)}` : "");
    });
}

function netSaving(jobs, saving, maintenance, oneOff) {
  return jobs * (saving - maintenance) - oneOff;
}

function savingHeatmap(maxJobs, maintenance, oneOff, selectedSaving) {
  const jobs = Array.from({length: 5}, (_, i) => Math.round(maxJobs * (i + 1) / 5));
  const savings = [...new Set([0, 10000, 20000, 30000, 40000, 50000, selectedSaving])].sort((a,b)=>b-a);
  const limit = Math.max(1, ...savings.flatMap(s=>jobs.map(n=>Math.abs(netSaving(n,s,maintenance,oneOff)))));
  return table(["每次节省 / 任务数", ...jobs.map(n=>fmt(n,0))], savings.map(s=>
    [k(s), ...jobs.map(n=>{
      const value = netSaving(n,s,maintenance,oneOff);
      const color = value > 0 ? "46,131,102" : "175,100,57";
      const opacity = Math.abs(value) / limit * 0.38;
      return '<span class="heat-cell" style="background:rgba('+color+','+opacity+')">'+(value>0?"+":"")+m(value)+'</span>';
    })]));
}

function amortize() {
  build("Dreaming 计算成本摊销实验",
    slider("one-off","一次整理成本",0,5000000,100000,2000000) +
    slider("saving","每任务节省",0,50000,1000,20000) +
    slider("maintenance","日常维护摊到每任务",0,25000,1000,5000) +
    slider("jobs","复用任务数",10,500,10,200),
    "单位是等效 Token。直接检索每次固定 50K。模型假定两条路径的任务质量相同。",
    () => {
      const oneOff = input("one-off",m), saving = input("saving",k), maintenance = input("maintenance",k), jobs = input("jobs");
      const net = saving-maintenance;
      const threshold = oneOff === 0 && net >= 0 ? 0 : net > 0 ? Math.ceil(oneOff/net) : Infinity;
      const series = [
        {name:"每次直接检索",color:palette[0],data:[[0,0],[jobs,jobs*50000]]},
        {name:"先整理再复用",color:palette[1],data:[[0,oneOff],[jobs,oneOff+jobs*(50000-net)]]}
      ];
      const marks = Number.isFinite(threshold) ? [{x:threshold,label:"成本平衡"}] : [];
      el("results").innerHTML = readouts([["平衡点",Number.isFinite(threshold) ? fmt(threshold,0)+" 次任务" : "无法达到成本平衡"],
        ["当前复用净节省",m(netSaving(jobs,saving,maintenance,oneOff))+" 等效 Token"]]) + legend(series) +
        plot("直接检索与整理后复用的累计成本",series,{xName:"任务次数",xTicks:[[0,"0"],[jobs/2,fmt(jobs/2)],[jobs,fmt(jobs)]],yFormat:m,marks})
        + "<h2>累计净收益（M 等效 Token）</h2><p>横向为复用次数，纵向为单任务节省量。绿色表示净节省，橙色表示净支出。</p>"
        + savingHeatmap(jobs,maintenance,oneOff,saving);
    });
}

function evaluation(retrieval, memory) {
  const entries = Object.entries(retrieval), names = entries.map(([name])=>name);
  build("证据覆盖与记忆版本评测",
    `<label>检索策略<select id="policy">${names.map(name=>`<option>${name}</option>`).join("")}</select></label>
    <label>核对的查询<select id="query">${entries[0][1].rows.map((row,i)=>`<option value="${i}">${row.query}</option>`).join("")}</select></label>` +
    slider("search-cost","每次搜索的等效词数",0,40,1,0),
    "数据由 agent_experiment.py 执行后生成。全部证据基线的表格指标以加载全集计算，曲线显示按文档顺序截取的前 K 项。成本轴将加载词数与搜索次数按当前权重折算。搜索权重可调，是教学假设。",
    () => {
      const row = retrieval[el("policy").value].rows[Number(el("query").value)];
      const curves = entries.map(([name,r],i)=>({name,color:palette[i],data:r.recall_curve.map((v,k)=>[k+1,v])}));
      const searchCost = input("search-cost");
      const points = entries.map(([name,r],i) =>
        ({name,color:palette[i],data:[[r.words+searchCost*r.calls,r.complete]]}));
      const ordered = points.map(p=>p.data[0]).sort((a,b)=>a[0]-b[0] || b[1]-a[1]);
      const frontier = [];
      for (const point of ordered) {
        if (point[1] > (frontier.at(-1)?.[1] ?? -1)) frontier.push(point);
      }
      const maxWords = Math.ceil(Math.max(...ordered.map(p=>p[0]))/20)*20;
      const costSeries = [...points,{name:"非支配策略",color:"#374651",dashed:true,data:frontier}];
      const coverage = entries.map(([name,r]) => [name, ...r.rows.map(q => {
        const full = q.coverage;
        return `<span class="${full ? "hit" : "miss"}" title="${q.query}">${full ? "齐" : "缺"}</span>`;
      })]);
      el("results").innerHTML = legend(curves) +
        `<div class="panel"><div><h2>Recall@K</h2>${plot("实际证据召回结果",curves,{xName:"排名深度 K",xTicks:[[1,"1"],[4,"4"],[8,"8"]],max:1,yFormat:percent})}</div>
        <div><h2>确定性任务通过率与等效成本</h2>${plot("质量与等效成本",costSeries,{xName:"每任务等效词数",xTicks:[[0,"0"],[maxWords/2,fmt(maxWords/2)],[maxWords,fmt(maxWords)]],max:1,yFormat:percent})}</div></div>` +
        table(["策略","Recall","Precision","通过率","词数","搜索"],entries.map(([n,r])=>[n,percent(r.recall),percent(r.precision),percent(r.complete),fmt(r.words),fmt(r.calls,2)])) +
        "<h2 style='font-size:1rem'>任务证据覆盖</h2>" + table(["策略","Q1","Q2","Q3","Q4","Q5","Q6"],coverage) +
        "<pre id='case-trace'></pre><h2 style='font-size:1rem'>记忆版本与可见性</h2>" +
        table(["情形","日志","摘要","版本化","期望"],memory.rows.map(r=>[r.case,r.log,r.summary,r.versioned,r.expected])) +
        readouts([["日志",percent(memory.accuracy.log)],["摘要",percent(memory.accuracy.summary)],["版本化",percent(memory.accuracy.versioned)]]);
      el("case-trace").textContent = `应加载：${row.gold.join(", ")}\n实际加载：${row.loaded.join(", ")}\n抽取：${row.answer.join(", ")}\n路径：${row.trace.map(t=>t.query).join(" → ") || "完整输入"}`;
    });
}

async function init() {
  const view = location.hash.slice(1) || "budget";
  if (view === "models" || view === "evaluation") {
    const response = await fetch("experiment-data.json");
    if (!response.ok) throw new Error("实验数据读取失败");
    const data = await response.json();
    if (view === "models") models(data.models);
    else evaluation(data.retrieval, data.memory);
    return;
  }
  ({budget, context, amortize}[view] ?? budget)();
}

new ResizeObserver(() => {
  if (window.frameElement) window.frameElement.style.height = `${Math.ceil(lab.getBoundingClientRect().height)}px`;
}).observe(lab);
init().catch(error => {
  lab.textContent = error.message;
  lab.classList.add("error");
});
