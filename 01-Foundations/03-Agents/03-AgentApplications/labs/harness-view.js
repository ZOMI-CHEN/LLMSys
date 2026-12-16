const lab = HarnessLab;
const select = id => document.getElementById(id);
const number = id => Number(select(id).value);
const ink = {blue:"#466d98", pale:"#a8c1d8", green:"#38775f", gold:"#c69849"};
const format = n => n.toLocaleString("en-US");
const percent = n => (100 * n).toFixed(1) + "%";
const lf = n => n.toFixed(1);
const panel = new URLSearchParams(location.search).get("view");
const validPanel = ["cache", "checkpoint", "retry"].includes(panel);
const active = validPanel ? panel : "cache";
document.querySelector("nav").hidden = validPanel;
select(active).hidden = false;

function label(id, value) {
  document.querySelector(`output[for="${id}"]`).value = value;
}
function reads(id, entries) {
  select(id).innerHTML = entries.map(([name, value]) =>
    `<div class="read"><small>${name}</small><strong>${value}</strong></div>`).join("");
}
function legend(id, series) {
  select(id).innerHTML = series.map(([name,color]) =>
    `<span class="key" style="--ink:${color}">${name}</span>`).join("");
}
function bars(id, title, rows, colors) {
  const max = Math.max(...rows.map(([,v]) => v.reduce((a,b) => a+b,0)), 1);
  const marks = rows.map(([name, segments, unit], i) => {
    let x = 108;
    const y = 12 + i * 38;
    let row = `<text x="102" y="${y+15}" text-anchor="end">${name}</text>`;
    segments.forEach((v,j) => {
      const w = 460 * v / max;
      row += `<rect x="${x}" y="${y}" width="${w}" height="21" fill="${colors[j]}"/>`;
      x += w;
    });
    return row + `<text x="${x+7}" y="${y+15}">${unit}</text>`;
  }).join("");
  select(id).innerHTML = `<svg viewBox="0 0 690 87" role="img" aria-label="${title}" font-size="14" fill="#193653">${marks}</svg>`;
}
function chart(id, title, labels, series) {
  const max = Math.max(1, ...series.flatMap(s => s.values.filter(Number.isFinite)));
  const x = i => 63 + i * 598 / (labels.length - 1);
  const y = v => 208 - v * 169 / max;
  const grid = Array.from({length:5}, (_,i) => {
    const value = max*i/4, axis = y(value);
    return `<path d="M63 ${axis}H661" stroke="#dce5ed"/><text x="56" y="${axis+4}" text-anchor="end">${format(+value.toPrecision(3))}</text>`;
  }).join("");
  const lines = series.map(({name, color, values, dot}) => {
    const points = values.map((v,i) => [x(i),y(v)]);
    const line = `<polyline points="${points.map(p=>p.join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
    return line + points.map(([px,py],i) =>
      `<circle cx="${px}" cy="${py}" r="${i===dot?7:3}" fill="${color}"><title>${name} · ${labels[i]} · ${format(+values[i].toFixed(2))}</title></circle>`).join("");
  }).join("");
  select(id).innerHTML = `<svg viewBox="0 0 690 238" role="img" aria-label="${title}" font-size="13" fill="#193653">
  <text x="63" y="22" font-size="15" font-weight="bold">${title}</text>${grid}${lines}
  ${labels.map((s,i)=>`<text x="${x(i)}" y="230" text-anchor="middle">${s}</text>`).join("")}</svg>`;
}

function restore(model) {
  const tokens = number("prefix-tokens"), sequences = number("restore-sequences");
  const bandwidth = number("restore-bandwidth"), budget = number("restore-budget");
  label("restore-sequences", sequences);
  label("restore-bandwidth", bandwidth+" GB/s");
  label("restore-budget", budget+" ms");
  const snapshot = lab.restoreTransfer(model,tokens,sequences,bandwidth,budget);
  const colors = [ink.blue,ink.green,ink.gold];
  const gib = bytes => (bytes / 2**30).toFixed(3)+" GiB";
  const overdue = snapshot.milliseconds > budget;
  select("restore-flow").innerHTML = `<span>主机内存 · 前缀快照</span> → <span class="${overdue?"alert":""}">${bandwidth} GB/s · ${overdue?"超出传输窗口":"满足传输窗口"}</span> → <span>GPU · ${lab.architectures[model].name}</span>`;
  select("restore-components").innerHTML = `<div class="component-bar" aria-hidden="true">${snapshot.components.map((c,i) =>
    `<span style="width:${100*c.bytes/snapshot.bytes}%;background:${colors[i]}"></span>`).join("")}</div><div class="component-list">${snapshot.components.map((c,i) =>
    `<span class="key" style="--ink:${colors[i]}">${c.name} · ${gib(c.bytes)}</span>`).join("")}</div>`;
  reads("restore-read",[["本批逻辑数据量",gib(snapshot.bytes)],["传输时间下界",lf(snapshot.milliseconds)+" ms"],
    ["限时完成所需带宽",lf(snapshot.requiredGBs)+" GB/s"]]);
  const links = [4,8,12,16,20,24,32,48,64];
  chart("restore-chart","主机到 GPU 带宽（GB/s）与恢复时间（ms）",links,[
    {name:"传输时间下界",color:ink.blue,values:links.map(link => snapshot.bytes/(link*1e6)),dot:links.indexOf(bandwidth)},
    {name:"传输窗口",color:ink.gold,values:links.map(()=>budget)}]);
  legend("restore-legend",[["传输时间下界",ink.blue],["传输窗口",ink.gold]]);
}

function cache() {
  const a = number("full") / 100, b = number("external") / 100, extra = number("extra");
  label("full", percent(a)); label("external", percent(b)); label("extra", format(extra) + " token");
  const f = lab.tokenCost(lab.full, a), e = lab.tokenCost(lab.external, b, extra);
  const model = select("model").value;
  const config = lab.architectures[model];
  const p = n => (2 * config.nominal * n / 1e15).toFixed(3) + " PFLOP";
  const exact = n => (2 * config.active * n / 1e15).toFixed(3);
  const block = model === "dense"
    ? '<span class="attention">GDN</span><span class="attention">GDN</span><span class="attention">GDN</span><span class="attention">Gated GQA</span> × 16 <span class="ffn">每层 Dense FFN</span>'
    : '<span class="attention">DSA × 4 → 共享索引</span> × 12 <span class="ffn">每层 Top-16 / 256 路由专家 + 1 共享专家</span>';
  select("topology").innerHTML = `<strong>${config.name}</strong><div class="layers" aria-label="${config.shape}">${block}</div>`;
  reads("cache-read", [["全文新计算", format(f.fresh)+" token"], ["外置新计算", format(e.fresh)+" token"],
    ["名义参数预算 · 全文／外置", p(f.fresh)+"／"+p(e.fresh)],
    ["冻结激活参数代理 · 全文／外置", exact(f.fresh)+"／"+exact(e.fresh)+" PFLOP"]]);
  bars("cache-bars","累计逻辑输入与缓存分解",[["全文回填",[f.fresh,f.hit],format(f.logical)],["文件外置",[e.fresh,e.hit],format(e.logical)]],[ink.blue,ink.pale]);
  legend("cache-legend",[["新计算 Token",ink.blue],["命中 Token",ink.pale],["外置策略曲线",ink.green]]);
  const cumulative = steps => steps.map((_,i) => steps.slice(0,i+1).reduce((x,y) => x+y,0));
  chart("logical-chart","五次调用的累计逻辑输入（Token）",["规划","报告 1","报告 2","报告 3","复核"],[
    {name:"全文回填",color:ink.blue,values:cumulative(lab.full)},
    {name:"文件外置",color:ink.green,values:cumulative(lab.external)}]);
  const points = Array.from({length:8}, (_,i)=>i*2000);
  chart("cache-chart","额外回读输入与新计算 Token",points.map(x=>x/1000+"k"),[
    {name:"全文回填",color:ink.blue,values:points.map(()=>f.fresh)},
    {name:"文件外置",color:ink.green,values:points.map(x=>lab.tokenCost(lab.external,b,x).fresh)}]);
  restore(model);
}
function checkpoint() {
  const p = number("probability")/100, save = number("save"), steps = number("steps");
  label("probability",percent(p)); label("save",lf(save));
  const candidates = [...new Set([...lab.candidates.filter(k=>k<=steps),steps])];
  const curve = (prob,cost) => candidates.map(k=>lab.checkpoint(steps,k,prob,cost));
  const best = values => values.indexOf(Math.min(...values));
  const baseline = curve(p,save), idx = best(baseline);
  const sample = lab.monteCarlo(steps,candidates[idx],p,save,3000,43);
  const interval = candidates[idx], commits = Math.ceil(steps/interval), saving = commits*save;
  select("checkpoint-flow").innerHTML = `<span>执行 ${interval} 步一段</span> → <span>提交 ${commits} 次 · ${lf(saving)} 成本单位</span> → <span>中断后回到最近保存点 · 期望额外执行 ${lf(Math.max(0,baseline[idx]-steps-saving))} 步</span>`;
  reads("checkpoint-read",[["最优候选",candidates[idx]+" 步"],["解析期望成本",lf(baseline[idx])],
    ["故障注入均值 · 3,000 次",lf(sample.mean)+" ± "+(1.96*sample.standardError).toFixed(2)]]);
  chart("checkpoint-chart","离散候选间隔与期望成本",candidates,[
    {name:"有中断与保存成本",color:ink.blue,values:baseline,dot:idx},
    {name:"无中断，同一保存成本",color:ink.green,values:curve(0,save)}]);
  legend("checkpoint-legend",[["当前概率",ink.blue],["无中断",ink.green]]);
  const costs = [0,0.25,0.5,1,2,4,6], probabilities = [0,0.01,0.025,0.05,0.075,0.1,0.15];
  select("checkpoint-heat").innerHTML = `<table><caption>最优候选间隔</caption><thead><tr><th scope="col">中断率 / 保存开销</th>
  ${costs.map(c=>`<th scope="col">${c}</th>`).join("")}</tr></thead><tbody>
  ${probabilities.map(prob=>`<tr><th scope="row">${percent(prob)}</th>${costs.map(c=>{
    const k = candidates[best(curve(prob,c))];
    return `<td style="background:hsl(210 48% ${97-Math.min(k,32)}%)">${k}</td>`;
  }).join("")}</tr>`).join("")}</tbody></table>`;
}

function schedule(shots, failed, workers, seconds, result) {
  const initial = lab.scheduleBatches(shots,workers,seconds);
  const total = Math.max(result.full,1), startX = 85, axisWidth = 560;
  const failedStart = Math.max(1, shots - failed);
  const plans = [
    ["全量重试",failed ? lab.scheduleBatches(shots,workers,seconds,result.initial) : []],
    ["局部重试",lab.scheduleBatches(failed,workers,seconds,result.initial).map(job => ({...job,shot:job.shot+failedStart-1}))]
  ];
  const groupHeight = workers*21+37;
  const timeX = time => startX+axisWidth*time/total;
  select("retry-schedule").innerHTML = `<svg viewBox="0 0 690 ${groupHeight*2+19}" role="img" aria-label="逐资源镜头调度时间线，局部策略只重试失效镜头" font-size="12" fill="#193653">${plans.map(([title,retries],i) => {
    const base = 17+i*groupHeight;
    const rows = Array.from({length:workers},(_,j)=>`<text x="78" y="${base+28+j*21}" text-anchor="end">资源 ${j+1}</text><path d="M${startX} ${base+33+j*21}H${startX+axisWidth}" stroke="#e4ebf0"/>`).join("");
    const cells = [...initial.map(job=>({...job,color:ink.blue})),...retries.map(job=>({...job,color:ink.gold}))].map(job=>{
      const x = timeX(job.start), y = base+15+job.worker*21, width = axisWidth*seconds/total;
      return `<rect x="${x+1}" y="${y}" width="${width-2}" height="17" fill="${job.color}"><title>镜头 ${job.shot} · ${job.start}–${job.start+seconds} 秒</title></rect>${width>24?`<text x="${x+width/2}" y="${y+13}" text-anchor="middle" fill="#fff">${job.shot}</text>`:""}`;
    }).join("");
    return `<text x="${startX}" y="${base}" font-weight="bold">${title}</text>${rows}${cells}<path d="M${timeX(result.initial)} ${base+13}v${workers*21}" stroke="#193653" stroke-dasharray="3 3"/>`;
  }).join("")}<text x="${startX}" y="${groupHeight*2+10}">0 秒</text><text x="${startX+axisWidth}" y="${groupHeight*2+10}" text-anchor="end">${total} 秒</text></svg>`;
}
function retry() {
  const shots = number("shots"), workers = number("workers"), seconds = number("seconds");
  select("failed").max = shots;
  const failed = number("failed");
  label("shots",shots); label("failed",failed); label("seconds",seconds+" 秒");
  const r = lab.retry(shots,failed,workers,seconds);
  reads("retry-read",[["全量／局部生成秒数",r.full+"／"+r.local],
    ["时延降低",percent(1-r.local/r.full)],["生成资源消耗降低",percent(1-r.localJobs/r.fullJobs)]]);
  bars("retry-bars","初始与重试生成用时",[["全量重试",[r.initial,r.fullRetry],r.full+" 秒"],["局部重试",[r.initial,r.localRetry],r.local+" 秒"]],[ink.blue,ink.gold]);
  legend("retry-legend",[["初始生成／全量曲线",ink.blue],["重试生成",ink.gold],["局部曲线",ink.green]]);
  const candidates = [1,2,3,4,5,6,7,8];
  const series = candidates.map(w=>lab.retry(shots,failed,w,seconds));
  chart("retry-chart","并行生成资源与生成时间（秒）",candidates,[
    {name:"全量重试",color:ink.blue,values:series.map(x=>x.full),dot:workers-1},
    {name:"局部重试",color:ink.green,values:series.map(x=>x.local),dot:workers-1}]);
  schedule(shots,failed,workers,seconds,r);
}
const render = {cache, checkpoint, retry};
render[active]();
document.querySelector("main").addEventListener("input", render[active]);
