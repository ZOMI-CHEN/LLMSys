"use strict";
const $ = id => document.getElementById(id);
const search = !!$("index");
const seq = n => Array.from({length:n+1}, (_,i)=>i);
const knobs = search ? {
  agents:["在线任务数",[1,100,1000,5000,10000,20000],10000,""],
  rate:["每任务执行速率",[0.1,0.2,0.5,1],0.2," 步/s"],
  lookups:["每步检索次数",[1,2,4,8],2," 次"],
  payload:["单次检索返回",[16,64,256],64," KB"],
  reuse:["可复用结果占比",[0,20,40,60,80,100],80,"%"],
  origin:["后端有效带宽",[50,100,150,200,500,1000],200," MB/s"],
  updates:["知识更新率",[0,100,250,500,750,1000,1200],0," 条/s"],
  burst:["同步到达上限",[1,4,16,64,256],16," 项"],
  slo:["核对时限",[25,50,100,200,500],50," ms"],
  n:["向量数",[1e6,1e7,1e8,1e9],1e7,""],
  d:["维度",[768,1024,1536],1024,""],
  type:["元素格式",["FP32","FP16","INT8"],"FP32"],
  replicas:["副本数",[1,2,3],1,""],
  ram:["单节点 DRAM",[8,16,32,64,128,256,512],64," GB"],
  hit:["分层路径命中率",seq(100),90,"%"],
  latency:["SSD 单页读取",[25,50,75,100,150,200,400],100," μs"],
  iops:["SSD 随机读 IOPS",[20000,50000,100000,200000,500000],100000,""],
  visits:["每次查询扩展节点",[5,10,20,40,80],20,""]
} : {
  jobs:["并发任务数",[1,4,16,32,64,128],64,""],
  hbm:["KV 可用 HBM",[1,2,4,8,16,32],4," GB"],
  kv:["每项 KV",[64,128,256,512,768],256," MB"],
  bw:["host 传输带宽",[4,8,16,32,64],32," GB/s"],
  remoteBW:["远端有效带宽",[4,8,16,32,64],16," GB/s"],
  remoteHit:["远端目标命中率",[0,25,50,75,100],75,"%"],
  wait:["工具等待",[10,50,100,250,500,1000,2000],500," ms"],
  rebuild:["重算前缀",[20,40,90,150,300],90," ms"],
  deadline:["整波到达后时限",[500,1000,2000,5000,10000],2000," ms"],
  fault:["故障前完成步数",seq(100),73," 步"],
  interval:["快照间隔",[5,10,20,50],10," 步"],
  lag:["日志未持久化尾部",seq(10),0," 步"],
  snapshot:["完整快照",[100,500,1000,2000,4000],1000," KB"],
  event:["单步日志",[1,2,4,8,16,32],4," KB"],
  step:["重做一步（含工具）",[10,50,100,200,500,1000],200," ms"],
  replay:["回放一条",[0.5,1,2,5,10],2," ms"],
  load:["加载一次快照",[5,10,20,50,100],20," ms"]
};
const p = {};
const extra=document.createElement("details");
extra.innerHTML="<summary>"+(search?"调整索引与设备参数":"调整持久化与故障位置")+"</summary><div id='inputs'></div>";
$("controls").after(extra);
let detail=false;
const format = (v,k=3) => Number(v.toFixed(k)).toLocaleString("en-US",{maximumFractionDigits:k});
const scale = n => ["1M","10M","100M","1B"][knobs.n[1].indexOf(n)];
for(const [id,[label,list,,unit]] of Object.entries(knobs)) {
  const field = unit===undefined ? `<select id="${id}">${list.map(x=>`<option>${x}</option>`).join("")}</select>` :
    `<b class="reading" id="${id}-value"></b><input id="${id}" type="range" min="0" max="${list.length-1}">`;
  if(id==="n" || id==="fault")detail=true;
  $(detail?"inputs":"controls").insertAdjacentHTML("beforeend",`<label>${label}${field}</label>`);
}
function set(id,v) {
  const [,list,,unit]=knobs[id];
  p[id]=v;
  if(unit===undefined) { $(id).value=v; return; }
  const reading=(id==="n"?scale(v):format(v))+unit;
  $(id).value=list.indexOf(v);
  $(id+"-value").textContent=reading;
  $(id).setAttribute("aria-valuetext",reading);
}
const colors=["#236ca1","#14836e","#bd5b25","#e5ebef"];
const lineColor=i=>i===3?"#79489b":colors[i];
const legend=(names,color=i=>colors[i])=>`<div class="legend">${names.map((n,i)=>`<span><i style="background:${color(i)}"></i>${n}</span>`).join("")}</div>`;
const metrics=(items,cls="metrics")=>`<div class="${cls}">${items.map(([l,v])=>`<div>${l}<b>${v}</b></div>`).join("")}</div>`;
function bar(label,values,full,note,marker=null) {
  const bars=values.map((v,i)=>`<i style="background:${colors[i]};width:${100*v/full}%"></i>`).join("");
  return `<div class="row"><b>${label}</b><span>${note}</span></div><div class="track">${bars}${marker===null?"":`<em style="left:calc(${marker}% - 1px)"></em>`}</div>`;
}
// Explicitly ordinal x axis. Each point is readable with pointer or keyboard.
function plot(title,xs,selected,names,values,unit,label=String,log=false) {
  const w=$("result").clientWidth;
  const percent=unit===" μs";
  const X=i=>54+(w-76)*(percent ? xs[i]/100 : i/(xs.length-1));
  const high=Math.max(...values.flat(),1);
  const low=log?Math.floor(Math.log10(Math.min(...values.flat()))):0;
  const top=log?Math.ceil(Math.log10(high)):(high<4?high:Math.ceil(high/4)*4);
  const Y=v=>155-138*((log?Math.log10(v):v)-low)/(top-low);
  const info=i=>label(xs[i])+"  ·  "+names.map((n,j)=>n+" "+format(values[j][i])+unit).join("  /  ");
  let svg="";
  const ticks=log?top-low:4;
  for(let i=0;i<=ticks;i++) {
    const v=log?10**(low+i):top*i/4;
    svg+=`<path d="M49 ${Y(v)}H${w-14}" stroke="#dbe4e8"/><text x="44" y="${Y(v)+4}" text-anchor="end">${v>=10000?short(Math.round(v/100)*100):format(v,2)}</text>`;
  }
  xs.forEach((v,i)=>{
    if(v===selected) svg+=`<path d="M${X(i)} 7V155" stroke="#465862" stroke-dasharray="4 3"/>`;
    if(percent ? v%(w>460?10:20)===0 : (w>420 || xs.length<=4 || i===xs.length-1 || (i%2===0 && i<xs.length-2))) svg+=`<text x="${X(i)}" y="176" text-anchor="middle">${label(v)}</text>`;
  });
  values.forEach((series,j)=>{
    svg+=`<polyline fill="none" stroke="${lineColor(j)}" stroke-width="2.2" points="${series.map((v,i)=>X(i)+","+Y(v)).join(" ")}"/>`;
    series.forEach((v,i)=>{
      svg+=`<circle tabindex="0" aria-label="${info(i)}" fill="${lineColor(j)}" r="${selected===xs[i]?5:4}" cx="${X(i)}" cy="${Y(v)}"/>`;
    });
  });
  return `<div class="plot"><h4>${title}</h4>${legend(names,lineColor)}<svg height="188" aria-label="${title}">${svg}</svg><output>${info(xs.indexOf(selected))}</output></div>`;
}
function indexView() {
  const r=indexCost(p), ns=knobs.n[1], types=knobs.type[1];
  let html=metrics([["单份向量",format(r.raw)+" GB"],["单份含图和元数据",format(r.logical)+" GB"],["全部副本",format(r.total)+" GB"]]);
  html+=`<h4>单节点布局 · ${r.mode}</h4>`;
  html+=metrics([["全量布局 · DRAM",format(r.logical)+" / "+p.ram+" GB"],
    ["分层布局 · DRAM","PQ "+format(r.pq)+" GB"],
    ["分层布局 · SSD",r.record+" B / 节点"]],"tiers");
  html+=`<small>每条另计 260 B 图记录与 64 B 元数据。分层时元数据留在下层，32 B PQ 码常驻后，剩余 DRAM 最多容纳 ${format(r.cached)} 个完整节点。命中率由访问分布决定，独立设定。</small>`;
  const route=r.logical<=p.ram ? "全量驻留时，搜索只访问 DRAM 中的图和向量。"
    : r.pq<=p.ram ? "先在 DRAM 比较压缩码，未命中热点缓存的节点转向 SSD。"
    : "若只算 PQ 码，至少需 "+Math.ceil(r.pq/p.ram)+" 个等容量节点，尚未给缓存留空间。";
  html+=`<p><b>查询路径</b>　${route}</p>`;
  html+=legend(["向量","邻居及长度","跨至下一页"]);
  const first=Math.min(4096,r.vector);
  html+=bar("节点从页首开始",[first,Math.min(4096-first,260),Math.max(0,r.record-4096)],4096*r.pages,
    `${r.pages} × 4096 B，尾部空闲 ${4096*r.pages-r.record} B`,r.pages>1?50:null);
  html+=plot("向量数与单份容量（GB，双对数轴）",ns,p.n,types,
    types.map(type=>ns.map(n=>indexCost({...p,n,type}).raw))," GB",scale,true);
  html+=`<small>1M = 100 万，1B = 10 亿。仅计向量。图中可悬停或用 Tab 读数。</small>`;
  const hits=seq(10).map(x=>x*10);
  if(!hits.includes(p.hit)) hits.push(p.hit);
  hits.sort((a,b)=>a-b);
  html+=plot("命中率与单页平均访问时间（μs）",hits,p.hit,["单页"],
    [hits.map(hit=>indexCost({...p,hit}).mean)]," μs",v=>v+"%");
  html+=metrics([["每查询期望 SSD 读数",format(r.reads)+" 页"],["仅按 IOPS 估算",r.reads?format(r.qps,0)+" QPS":"无 SSD 读"]]);
  html+=`<small>分层路径独立估算，未命中时每页发一个请求。两条路径始终可对照。${r.pq>p.ram?"当前单机放不下全部 PQ 码，读数仅作假设对照。":""}不含排队、网络和计算。</small>`;
  return html;
}
function recoveryView() {
  const rows=recovery(p);
  let html=`<h4>任务进度 · 第 ${p.fault} 步后中断（红线）</h4>`+legend(["快照覆盖","回放日志","必须重做","尚未执行"]);
  rows.forEach(r=>html+=bar(r.label,[r.base,r.applied,r.redo,100-p.fault],100,`快照 ${r.base} 步 · 回放 ${r.applied} 步 · 重做 ${r.redo} 步 · 写 ${format(r.kb)} KB`,p.fault));
  html+=`<h4>从故障到追平原进度（共用时间轴）</h4>`+legend(["加载快照","事件回放","重新执行"]);
  const max=Math.max(...rows.map(r=>r.time),1);
  rows.forEach(r=>html+=bar(r.label,r.ms,max,`${r.ms.join(" + ")} = ${format(r.time)} ms`));
  html+=`<small>${p.fault<100?"追平后从第 "+(p.fault+1)+" 步继续。":"追平后任务完成。"}每步含一次可安全重试的工具调用。已写入但未持久化的日志仍计入提交量。</small>`;
  return html;
}
const policies=[0,1,2];
const short=v=>v>=1000?(v/1000)+"k":String(v);
function demandView(){
  const names=["无结果缓存","节点本地","分布式共享"];
  const xs=knobs.agents[1],hs=knobs.reuse[1];
  const tests=policies.map(j=>xs.map(agents=>traffic({...p,agents},j)));
  const rows=tests.map(s=>s[xs.indexOf(p.agents)]);
  const base=rows[0];
  let html=metrics([["目标检索量",format(base.queries)+" QPS"],["每秒返回",format(base.sourceMB,4)+" MB"],["状态日志",format(base.logMB,4)+" MB/s"]]);
  html+=`<small>每条更新写 8 页，每页 4096 B。后台写入 ${format(base.writeMB,4)} MB/s，查询可用 ${format(base.readIOPS)} IOPS 和 ${format(base.readMB,4)} MB/s。可复用比例独立设定。</small>`;
  html+=metrics(rows.map((r,i)=>[names[i]+" · 命中 "+format(100*r.hit)+"%",
    "回源 "+format(r.sourceMB,4)+" MB/s<br>回传 "+format(r.networkMB,4)+" MB/s<br>完成 "+format(r.throughput,2)+" 项/s"]),"tiers");
  html+=`<small>每项为一次证据核对。共享缓存可命中全部可复用结果，本地仅覆盖其中 60%。回源与网络回传按目标负载计。后端索引访存按下方分层参数估算。</small>`;
  const field=key=>tests.map(s=>s.map(r=>r[key]));
  html+=plot("在线任务数与后端结果读取需求（MB/s）",xs,p.agents,names,field("sourceMB")," MB/s",short);
  html+=plot("在线任务数与单次检索 P99（ms）",xs,p.agents,names,field("p99")," ms",short);
  const curve=policies.map(j=>hs.map(reuse=>traffic({...p,reuse},j).good));
  html+=plot("可复用比例与任务 Goodput（项/s）",hs,p.reuse,names,curve," 项/s",v=>v+"%");
  html+=`<small>本档按时完成 ${rows.map(r=>r.passed).join(" / ")} 项，各提交 4096 项。横轴按档位等距排列，k 表示千。悬停或 Tab 可读数。</small>`;
  return html;
}
function timelines(rows,names){
  const palette={lookup:"#536575",pre:"#246998",tool:"#b3c8d8",out:"#d67b2e",in:"#8e5599",redo:"#b64037",decode:"#14735d"};
  const labels={lookup:"查目录",pre:"首轮",tool:"工具",out:"卸出",in:"回迁",redo:"重算",decode:"续推"};
  let html='<h4>抽样任务的交错执行（ms）</h4><div class="legend">'+Object.keys(palette).map(k=>`<span><i style="background:${palette[k]}"></i>${labels[k]}</span>`).join("")+'</div>';
  const n=rows[0].jobs.length;
  const ids=n<=4?seq(n-1):[0,4,Math.floor(n/2),n-1];
  const end=Math.max(...rows.map(r=>r.elapsed));
  rows.forEach((r,i)=>{
    html+=`<div class="row"><b>${names[i]}</b><span>0 → ${format(end)} ms</span></div>`;
    ids.forEach(j=>{
      const job=r.jobs[j];
      html+=`<div class="lane"><span>#${j+1}</span><div class="track">${job.map(([k,a,b])=>{
        const tip=`任务 ${j+1} · ${labels[k]} ${format(a)}–${format(b)} ms`;
        return `<i tabindex="0" aria-label="${tip}" title="${tip}" style="position:absolute;top:${k==="tool"?0:10}px;height:10px;left:${100*a/end}%;width:${100*(b-a)/end}%;background:${palette[k]}"></i>`;
      }).join("")}</div></div>`;
    });
  });
  return '<div class="timeline">'+html+'<output>上轨为工具，下轨为计算、查找或搬运。空白为等待，可聚焦读数。</output></div>';
}
function cacheView(){
  const names=["常驻","卸载","重算","远端"],xs=knobs.jobs[1],ws=knobs.wait[1];
  const tests=names.map((_,j)=>xs.map(jobs=>wave({...p,jobs},j)));
  const rows=tests.map(s=>s[xs.indexOf(p.jobs)]);
  const field=key=>tests.map(s=>s.map(r=>r[key]));
  let html=metrics(rows.map((r,i)=>[names[i]+" · 达标 "+r.passed+"/"+p.jobs,format(r.elapsed)+" ms<br>"+format(r.good)+" 项/s"]),"tiers");
  html+=`<small>每波 ${p.jobs} 项，最多 ${Math.floor(p.hbm*1000/p.kv)} 个 KV 槽。host 单向传输 ${format(p.kv/p.bw)} ms，整波卸载往返 ${format(rows[1].transferred/1000)} GB。四条计算通道共用一个双向分时传输引擎。</small>`;
  const shared=rows[3];
  html+=`<small>远端策略先写入共享层，工具和写入都完成后查目录（1 ms）。实际命中 ${shared.hits}/${p.jobs} 项，读回 ${format(shared.hits*p.kv/1000)} GB，未命中重算。含写入共跨网 ${format(shared.transferred/1000)} GB。</small>`;
  html+=timelines(rows,names);
  html+=plot("并发任务数与 KV 峰值（GB）",xs,p.jobs,names,field("peak")," GB");
  const waits=ws.map(wait=>policies.map(j=>wave({...p,wait},j).elapsed));
  html+=plot("工具等待（ms）与整波完成时间比",ws,p.wait,["常驻 / 卸载","重算 / 卸载","持平"],[waits.map(r=>r[0]/r[1]),waits.map(r=>r[2]/r[1]),ws.map(()=>1)],"×",short);
  html+="<small>此图只比较本地策略。比值大于 1，卸载更快。调小传输带宽或调大每项 KV，观察交叉点是否改变。</small>";
  html+=plot("并发任务数与整波完成时间（ms）",xs,p.jobs,names,field("elapsed")," ms",short);
  html+=plot("并发任务数与任务 Goodput（项/s）",xs,p.jobs,names,field("good")," 项/s",short);
  html+="<small>横轴按档位等距排列。每条轨迹从整波到达时计时，超过时限的任务仍占用资源。四种策略均保存相同的任务状态。</small>";
  return html;
}

function render() { $("result").innerHTML=search?demandView()+"<h4>索引容量与分层路径</h4>"+indexView():cacheView()+"<h4>独立的任务恢复</h4>"+recoveryView(); }
function reset() {
  for(const [id,def] of Object.entries(knobs)) set(id,def[2]);
  render();
}
$("reset").onclick=reset;
document.querySelector("main").oninput=e=>{
  const {id,value}=e.target;
  set(id,knobs[id][3]===undefined?value:knobs[id][1][value]);
  render();
};
for(const ev of ["focusin","mouseover"]) $("result").addEventListener(ev,e=>{
  if(e.target.matches(".timeline i")) e.target.closest(".timeline").querySelector("output").textContent=e.target.title;
  if(e.target.matches("circle")) e.target.closest(".plot").querySelector("output").textContent=e.target.getAttribute("aria-label");
});
reset();
let width=$("result").clientWidth;
new ResizeObserver(()=>{
  if(width!==$("result").clientWidth){ width=$("result").clientWidth; render(); }
  if(window.frameElement) window.frameElement.style.height=Math.ceil(document.querySelector("main").getBoundingClientRect().height+4)+"px";
}).observe(document.querySelector("main"));
