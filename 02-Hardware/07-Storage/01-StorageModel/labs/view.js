"use strict";
const $ = id => document.getElementById(id);
const loading = !!$("load");
const rates = [5,10,14,25,32,50,64,100,128,200,250,500,1000];
const qds = Array.from({length:14}, (_,i) => 2**i);
const range = (n, step=1) => Array.from({length:n+1}, (_,i) => i*step);
const knobs = loading ? {
  model:["模型",["Dense","MoE"],"Dense"],
  dtype:["精度",["BF16","INT8","INT4"],"BF16",""],
  scope:["加载对象",["表","Backbone","完整"],"表"],
  path:["传输路径",["暂存","直达"],"暂存"],
  capacity:["单设备 HBM",[80,96,128,144,180,192,256,288],192," GB"],
  reserve:["运行时预留",range(10,8),16," GB"],
  ssd:["SSD 聚合读",rates,25," GB/s"],
  dram:["DRAM 读写合计",rates,200," GB/s"],
  link:["单向链路",rates,50," GB/s"],
  write:["HBM 接收",rates,500," GB/s"]
} : {
  tier:["未命中去向",["固态盘","host"],"固态盘"],
  grain:["下层请求",[1024,4096,16384],4096," Byte"],
  depth:["Queue Depth",qds,32,""],
  ready:["可并发请求",qds,512,""],
  latency:["固定时延",[0.1,0.5,1,2,5,10,20,40,80,100,200,500],80," μs"],
  source:["下层带宽",rates,10," GB/s"],
  link:["回传带宽",rates,25," GB/s"],
  hit:["行命中率",range(1000).map(x=>x/10),90,"%"],
  window:["预取窗口",[0,0.5,1,2,5,10,20,40,60,80,81,82,100,160,200,500],40," μs"]
};
const p = {};
const labels = {Dense:"LLMSys-50B", MoE:"LLMSys-500B-A40",表:"80B N-gram",完整:"Backbone + 表",
  暂存:"经 Host Memory",直达:"直达设备",固态盘:"SSD → Host → GPU",host:"Host Memory → GPU"};
for (const [id,[name,list,initial,unit]] of Object.entries(knobs)) {
  const select = unit === undefined;
  const ctrl = select ? `<select id="${id}">${list.map(x=>`<option value="${x}">${labels[x]||x}</option>`).join("")}</select>` :
    `<b id="${id}Val"></b><input id="${id}" type="range" min="0" max="${list.length-1}">`;
  $("controls").insertAdjacentHTML("beforeend", `<label>${name}${ctrl}</label>`);
}
function set(id,value) {
  const [,list,,unit] = knobs[id];
  p[id] = value;
  $(id).value = unit === undefined ? value : list.indexOf(value);
  if (unit !== undefined) {
    $(id+"Val").textContent = value+unit;
    $(id).setAttribute("aria-valuetext",value+unit);
  }
}
function readIO() {
  const bytes = +$("ioBytes").value, q = +$("ioQ").value, us = +$("ioL").value;
  const limit = 10, r = storage.steadyIO(bytes, q, us, limit);
  $("ioQLabel").textContent = q;
  $("ioLLabel").textContent = us+" μs";
  $("ioL").setAttribute("aria-valuetext",us+" 微秒");
  $("io-values").innerHTML = metrics([
    ["理论 IOPS",Math.round(r.iops).toLocaleString("en-US")],
    ["所需带宽",f(r.required,r.required<1?3:2)+" GB/s"],
    ["10 GB/s 接口的延迟下限",f(r.minimumUs,2)+" μs"]
  ]);
  $("io-note").textContent = r.feasible ?
    "未超过 10 GB/s。还需确认设备能否持续完成这么多次 I/O。" :
    "超过 10 GB/s。维持当前在途数时，平均完成延迟至少为 "+f(r.minimumUs,2)+" μs。";
}
if (!loading) $("io-budget").addEventListener("input", readIO);
function reset() {
  if (!loading) {
    $("ioBytes").selectedIndex = 0;
    for (const id of ["ioQ","ioL"]) $(id).value = $(id).defaultValue;
    readIO();
  }
  for(const id in knobs) set(id,knobs[id][2]);
  render();
}
$("reset").onclick=reset;
$("controls").oninput = e => {
  const {id,value} = e.target;
  set(id, knobs[id][3] === undefined ? value : knobs[id][1][+value]);
  if (id==="tier") for(const [key,v] of Object.entries(storage.profiles[value])) set(key,v);
  render();
};
const colors=["#2474a4","#8254b3","#148271","#c55a21","#bbb"];
const f=(x,n=2)=>Number(x.toFixed(n)).toString();
const legend = names => '<div class="legend">'+names.map((s,i)=>
  `<span><i style="background:${colors[i]}"></i>${s}</span>`).join("")+'</div>';
const metrics = items => '<div class="metrics">'+items.map(([s,v])=>`<div>${s}<b>${v}</b></div>`).join("")+'</div>';
function bar(label, vals, max, end, on=false, palette=colors) {
  return `<div class="row ${on?"on":""}"><span>${label}</span><div class="track">${vals.map((v,i)=>
    `<i style="background:${palette[i]};width:${100*v/max}%"></i>`).join("")}</div><span>${end}</span></div>`;
}
// x is a list of numeric coordinates. The P99 series uses a right-continuous staircase.
function chart(title,xs,at,series,names,unit,log=false) {
  const w = Math.max(236,$("result").clientWidth), h=186;
  const tx=x=>log?Math.log2(x):x, start=tx(xs[0]);
  const X=x=>46+(tx(x)-start)/(tx(xs.at(-1))-start)*(w-69);
  const max = Math.max(...series.flat())*1.05;
  const Y=y=>151-y*136/max;
  let body = "";
  for (let j=0;j<=4;j++){
    const y=max*j/4;
    body+=`<path stroke="#dde5ed" d="M46 ${Y(y)}H${w-23}"/><text x="40" y="${Y(y)+4}" text-anchor="end">${f(y,2)}</text>`;
  }
  let last=-99;
  xs.forEach(x=>{
    const goodTick = unit==="%" ? x % (w<480?25:10)===0 :
      unit===" GB/s" ? [5,10,20,40,80,160,320,500,640].includes(x) : true;
    if (x===xs.at(-1) || (goodTick && X(x)-last>40 && X(xs.at(-1))-X(x)>40)){
      body+=`<text x="${X(x)}" y="173" text-anchor="middle">${f(x,2)}</text>`;
      last=X(x);
    }
  });
  body+=`<path stroke="#835421" stroke-dasharray="4 3" d="M${X(at)} 6V151"/>`;
  const describe=i=>`${xs[i]}${unit}　${names.map((k,j)=>k+" "+f(series[j][i],4)).join("　")}`;
  series.forEach((ys,j)=>{
    const pts=ys.map((v,i)=>i===0?`M${X(xs[i])} ${Y(v)}`:
      names[j]==="P99"?`H${X(xs[i])}V${Y(v)}`:`L${X(xs[i])} ${Y(v)}`).join("");
    body+=`<path d="${pts}" fill="none" stroke="${colors[j]}" stroke-width="2.2"/>`;
    ys.forEach((v,i)=>{
      if (xs[i]!==at && (unit==="%" ? i%50 && xs[i]!==99.8 :
          unit===" GB/s" && ![5,10,20,25,40,80,100,160,320,500,640,1000].includes(xs[i]))) return;
      const info=describe(i);
      body+=`<circle cx="${X(xs[i])}" cy="${Y(v)}" r="${xs[i]===at?5:3}" fill="${colors[j]}"
        aria-label="${info}" tabindex="0"><title>${info}</title></circle>`;
    });
  });
  return `<div class="chart"><h4>${title}</h4>${legend(names)}<svg height="${h}" role="group" aria-label="${title}"
    font-size="12" fill="#405767">${body}</svg><output class="read">${describe(xs.indexOf(at))}</output></div>`;
}
const sorted = xs => [...new Set(xs)].sort((a,b)=>a-b);
function loadingView() {
  $("dram").parentElement.hidden=p.path==="直达";
  const {gb,rates,bw,limit,time,spare}=storage.load(p), m=storage.models[p.model];
  const structure=p.model==="Dense"?"48 GDN + 16 GQA · Dense FFN":"48 DSA · 每层 256 选 16 + 1 Shared Expert";
  const max=storage.parts("MoE","BF16").reduce((a,b)=>a+b);
  const layers = Array.from({length:m.layers},(_,i)=>{
    const type = p.model==="MoE" ? "DSA" : (i%4===3 ? "GQA" : "GDN");
    return `<i title="Block ${i+1} · ${type}" class="${type}"></i>`;
  });
  let html=`<strong>${m.name}　${structure}</strong>
    <div class="layers" aria-hidden="true">${layers.join("")}</div>
    <small>每格一层。${p.model==="MoE"?"紫色为 DSA，所有层都含 Routed Expert。":"蓝色为 GDN，绿色为保留历史 KV 的 GQA。"}</small>
    <p>Backbone ${f(m.params/1e9,3)}B，单 Token 名义激活 ${f(m.active/1e9,3)}B。四张表另计 80B。</p>
    <h4>完整模型的参数容量 · GB</h4>${legend(["非专家项","全部专家","N-gram"])}`;
  for(const model in storage.models) for(const d in storage.sizes) {
    const vals=storage.parts(model,d);
    html+=bar(model+" "+d,vals,max,f(vals.reduce((a,b)=>a+b)),model===p.model&&d===p.dtype);
  }
  html+=`<h4>${labels[p.scope]||p.scope} · 各段折算有效带宽（GB/s）</h4><div class="flow">`+
    Object.entries(rates).map(([s,v])=>`<span class="${limit.includes(s)?"slow":""}">${s}　${v}</span>`).join("<i>→</i>")+"</div>";
  html+=metrics([["本次传输",f(gb)+" GB"],["瓶颈",limit.join(" + ")],["时间下界",f(time,4)+" s"],[spare>=0?"剩余":"缺口",f(Math.abs(spare))+" GB"]]);
  const ceiling=Math.min(...Object.entries(rates).filter(([s])=>s!=="SSD").map(([,v])=>v));
  html+=`<small>${spare<0?"容量不足，时间只表示分块流过，无法同时驻留。":"容量按单个设备估算。"}SSD 达 ${ceiling} GB/s 后继续提速无益。${p.path==="暂存"?"Host Memory 写入、读出各一次。":"直达时不计 Host 暂存流量。"}</small>`;
  const xs=sorted([...range(80).map(i=>5*200**(i/80)),5,10,20,25,40,80,100,160,320,500,640,1000,bw]);
  html+=chart("有效带宽（GB/s，对数轴）与耗时（s）",xs,bw,[xs.map(x=>gb/x)],["耗时"]," GB/s",true);
  const ticks=[10,25,50,100,500], links=sorted([...ticks,p.link]);
  html+=`<h4>加载时间（s）与瓶颈</h4><small>行是 SSD，列是链路（GB/s）。色深表示耗时，边框标出当前组合。S 为 SSD，L 为链路，D 为 DRAM，H 为 HBM。</small>
    <table><thead><tr><th>↓ / →</th>${links.map(v=>"<th>"+v+"</th>").join("")}</tr></thead><tbody>`;
  for(const ssd of sorted([...ticks,p.ssd])) {
    html+="<tr><th>"+ssd+"</th>";
    for(const link of links) {
      const r=storage.load({...p,ssd,link});
      html+=`<td class="${ssd===p.ssd&&link===p.link?"focus":""}" style="background:rgba(25,151,146,${0.06+0.46*Math.sqrt(5/r.bw)})">${f(r.time,3)}<br>${r.limit.map(s=>s[0]).join("")}</td>`;
    }
    html+="</tr>";
  }
  return html+"</tbody></table>";
}
function lookupView() {
  const r=storage.lookup(p);
  let html=`<strong>4 张 BF16 表 · 160 GB → 每 Token 4 × 1024 Byte</strong>
    <p>HBM 命中行平均 ${f(4-r.misses,3)} 条，另有 ${f(r.misses,3)} 条从下层取回。</p>
    <div class="flow"><span>${p.tier==="host"?"Host Memory":"SSD"} <br>${f(r.lowerBytes,2)} Byte</span><i>→</i>
    <span>CPU 选行 <br>${f(r.linkBytes,2)} Byte</span><i>→</i><span>GPU 合并 <br>4096 Byte</span></div>
    <small>每 Token 期望值。下层每次未命中放大 ${p.grain / storage.row} 倍，至少一次未命中的概率为 ${f(r.miss*100,3)}%。</small>`;
  html+=metrics([["平均就绪",f(r.mean,3)+" μs"],["P99 就绪",f(r.p99,3)+" μs"],["平均等待",f(r.wait,3)+" μs"]]);
  html+=`<h4>四行全部未命中 · 每行完成时间（μs）</h4>${legend(["排队与探测","固定时延","下层传输","回传"])}`;
  const max=r.rows.at(-1).done;
  for (const [i,t] of r.rows.entries()) {
    html+=bar("Table "+(i+1),[t.issue,p.latency,t.start-t.issue-p.latency,t.read-t.start,t.send-t.read,t.done-t.send],
      max,f(t.done,3),false,[colors[0],colors[1],colors[0],colors[2],colors[0],colors[3]]);
  }
  html+=`<small>同时在途上限 ${r.q}，单 Token 最多发出 4 个请求。末行比 ${p.window} μs 的窗口${max>p.window?"晚":"早"} ${f(Math.abs(max-p.window),3)} μs。</small>`;
  const alt=p.tier==="host"?"固态盘":"host";
  const other=storage.lookup({...p,...storage.profiles[alt]});
  html+="<h4>不同路径的平均等待（μs）</h4>";
  const scale=Math.max(r.wait,other.wait,storage.probe);
  for (const [label,wait] of [["HBM 全命中",Math.max(0,storage.probe-p.window)],[(p.tier==="host"?"Host":"SSD")+" · 当前",r.wait],[(alt==="host"?"Host":"SSD")+" · 预设",other.wait]])
    html+=bar(label,[wait],scale,f(wait,3),label.endsWith("当前"));
  const altP=storage.profiles[alt];
  html+=`<small>切换去向会重置粒度、固定时延及下层带宽。对照组为 ${altP.grain} Byte、${altP.latency} μs、${altP.source} GB/s。两条下层路径共用命中率、队列、窗口和回传带宽。</small>`;
  const qs=sorted([...qds,Math.min(8192,r.saturation)]);
  html+=chart("Queue Depth（对数轴）与有效行带宽（GB/s）",qs,p.depth,
    [qs.map(depth=>storage.stage({...p,depth}).bandwidth)],["持续未命中"]," 项",true);
  html+=`<small>独立未命中请求源源不断时，需 ${r.saturation} 个在途请求才能达到 ${f(1.024/Math.max(r.a,r.b),3)} GB/s。${p.ready<r.saturation?"当前可并发请求不足。":"Queue Depth 决定能否达到该值。"}</small>`;
  const xs=knobs.hit[1], stats=xs.map(hit=>storage.lookup({...p,hit}));
  html+=chart("行命中率（%）与四行就绪时间（μs）",xs,p.hit,
    [stats.map(s=>s.mean),stats.map(s=>s.p99)],["均值","P99"],"%");
  html+="<small>独立命中，步长 0.1 个百分点。P99 取离散分布的下分位数，含 0.1 μs 的并行探测，不含外部排队。预取只抵扣等待。</small>";
  return html;
}
function render() {
  $("result").innerHTML = loading ? loadingView() : lookupView();
}
for (const event of ["focusin","mouseover"]) $("result").addEventListener(event,e=>{
  if (e.target.matches("circle")) e.target.closest(".chart").querySelector("output").textContent=e.target.getAttribute("aria-label");
});
reset();
let width = $("result").clientWidth;
new ResizeObserver(() => {
  if ($("result").clientWidth!==width) {
    width=$("result").clientWidth;
    render();
  }
  if (window.frameElement) window.frameElement.style.height=Math.ceil(document.querySelector("main").getBoundingClientRect().height+3)+"px";
}).observe(document.querySelector("main"));
