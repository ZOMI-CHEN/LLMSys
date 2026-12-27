"use strict";
const el=id=>document.getElementById(id);
const single=!!el("node"), main=document.querySelector("main");
const defaults=single?IO.nodeDefault:IO.clusterDefault;
const p={...defaults}, range=(n,step=1)=>Array.from({length:n+1},(_,i)=>i*step);
const rates=[4,8,12,16,20,24,32,40,48,64,80,100,128];
const fields=single?{
 model:["装载范围",Object.keys(IO.models)],dtype:["权重格式",["FP8","BF16"]],
 g:["节点 GPU",[4,8,16]," 张"],hit:["本地字节命中率",range(200,.5),"%"],
 r:["远端可用读带宽",rates," GB/s"],l:["本地 SSD 读带宽",rates," GB/s"],
 p:["共享 GPU 入口",rates," GB/s"],m:["host DRAM 读写合计",rates," GB/s"],
 kb:["请求大小",IO.sizes," KB"],q:["每路在途请求",[1,2,4,8,16,32,64,128,256],""]
}:{
 profile:["存储配置",Object.keys(IO.profiles)],g:["GPU 总数",IO.gpus," 张"],n:["存储节点",IO.nodes," 台"],
 f:["存储网络上限",[80,160,320,400,640,800,1280,1600,2560,4096,9000,12000,24000]," GB/s"],
 hot:["集中到同一台的比例",range(16,5),"%"],write:["写入占用服务能力",range(18,5),"%"],
 lag:["Rank 5 额外延迟",range(40,5)," ms"]
};
const advanced = single ? ["g","m","kb","q","model","dtype"] : ["write","lag"];
const controls = el("controls");
const extra = document.createElement("details");
extra.innerHTML = "<summary>"+(single?"高级参数 · GPU、内存、队列与装载范围":"高级参数 · 写入占用与 Rank 5 延迟")+"</summary><div id='inputs'></div>";
controls.after(extra);
for(const [key,[label,list,unit]] of Object.entries(fields)){
 const input=unit===undefined?'<select id="'+key+'">'+list.map(v=>'<option>'+v+'</option>').join("")+'</select>':
 '<b class="reading" id="v'+key+'"></b><input type="range" id="'+key+'" min="0" max="'+(list.length-1)+'">';
 (advanced.includes(key)?el("inputs"):controls).insertAdjacentHTML("beforeend",'<label>'+label+input+'</label>');
 el(key).oninput=()=>{p[key]=unit===undefined?el(key).value:list[+el(key).value];update()};
}
function update(){
 for(const [key,[,list,unit]] of Object.entries(fields)){
  el(key).value=unit===undefined?p[key]:list.indexOf(p[key]);
  if(unit!==undefined){
   el("v"+key).textContent=p[key]+unit;
   el(key).setAttribute("aria-valuetext",p[key]+unit);
  }
 }
 if(single)drawNode();else drawCluster();
}
el("reset").onclick=()=>{Object.assign(p,defaults);update()};
const colors=["#3164be","#10836c","#bd601a","#8052aa"];
const fmt=(v,n=2)=>Number(v.toFixed(n)).toString();
const percent=v=>fmt(100*v,2)+"%";
const metrics=items=>'<div class="metrics">'+items.map(([key,v])=>'<div>'+key+'<strong>'+v+'</strong></div>').join("")+'</div>';
const stack=f=>'<div class="stack"><span style="width:'+f*100+'%"></span><span style="flex:1"></span></div>';
function bar(label,x,max,unit,color){
 return '<div class="row"><span>'+label+'</span><div class="bar"><i style="background:'+color+';width:'+x/max*100+'%"></i></div><b>'+fmt(x)+' '+unit+'</b></div>';
}
// Sampled curves with one keyboard-accessible cursor per plot.
function plot(id,xs,at,axis,unit,series){
 const box=el(id), w=box.clientWidth, h=174, left=48, right=w-19;
 const top=14, base=h-30;
 const maxValue=Math.max(...series.flatMap(s=>s[1]));
 const quantum=10**Math.floor(Math.log10(maxValue/4));
 const mx=4*quantum*Math.ceil(maxValue/(4*quantum));
 const x=i=>left+i*(right-left)/(xs.length-1), y=v=>base-(base-top)*v/mx;
 const steps=w<390?4:7, stride=Math.ceil((xs.length-1)/steps);
 let svg='<svg width="100%" height="'+h+'" font-size="11" fill="#42596a">';
 for(let i=0;i<=4;i++){
  const v=mx*i/4;
  svg+='<path stroke="#dbe3ea" d="M'+left+' '+y(v)+'H'+right+'"/><text text-anchor="end" x="'+(left-6)+'" y="'+(y(v)+4)+'">'+fmt(v,v>99?0:v<1?3:1)+'</text>';
 }
 for(let i=0;i<xs.length;i++){
  if(i!==xs.length-1&&(i%stride||xs.length-1-i<stride*.6))continue;
  svg+='<text x="'+x(i)+'" y="'+(base+20)+'" text-anchor="middle">'+xs[i]+'</text>';
 }
 svg+='<path d="M'+x(at)+' '+top+'V'+base+'" stroke="#566c7e" stroke-dasharray="4 4"/>';
 series.forEach(([,vs],j)=>{
  svg+='<polyline stroke="'+colors[j]+'" stroke-width="2.4" fill="none" points="'+vs.map((v,i)=>x(i)+','+y(v)).join(" ")+'"/>';
  vs.forEach((v,i)=>{if(i===at||vs.length<=15)svg+='<circle stroke="white" fill="'+colors[j]+'" r="'+(i===at?5:3.5)+'" cx="'+x(i)+'" cy="'+y(v)+'"/>'});
 });
 box.innerHTML='<div class="legend">'+series.map(([name],j)=>'<span><i style="background:'+colors[j]+'"></i>'+name+'</span>').join("")+'</div>'+svg+'<path id="'+id+'mark" stroke="#66717b"/></svg><output></output>';
 const area=box.querySelector('svg');
 area.setAttribute('tabindex','0');area.setAttribute('role','slider');
 area.setAttribute('aria-label',axis);area.setAttribute('aria-valuemin','0');
 area.setAttribute('aria-valuemax',xs.length-1);
 let cur;
 function read(i){
  cur=Math.max(0,Math.min(xs.length-1,i));
  const msg=axis+' '+xs[cur]+' · '+series.map(([name,vs])=>name+' '+fmt(vs[cur])+' '+unit).join(' / ');
  box.querySelector('output').textContent=msg;
  area.setAttribute('aria-valuenow',cur);area.setAttribute('aria-valuetext',msg);
  el(id+'mark').setAttribute('d',cur===at?'':'M'+x(cur)+' '+top+'V'+base);
 }
 area.onpointermove=e=>read(Math.round((e.clientX-area.getBoundingClientRect().left-left)*(xs.length-1)/(right-left)));
 area.onpointerleave=area.onblur=()=>read(at);
 area.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();read(cur+(e.key==='ArrowLeft'?-1:1))}};
 read(at);
}
function drawNode(){
 const a=IO.node(p), [r,l]=a.bytes, w=fmt(a.w);
 const routes=[
  ['远端中转','NIC → host DRAM → GPU，每段 '+w+' GB，DRAM 共 '+fmt(2*a.w)+' GB'],
  ['本地直通','NVMe → PCIe → GPU，每段 '+w+' GB'],
  ['远端直通','远端 SSD → 存储网络 → NIC → GPU，每段 '+w+' GB'],
  ['混合直通','远端 '+fmt(r)+' GB + 本地 '+fmt(l)+' GB → GPU '+w+' GB']
 ];
 const names=['远端读取','本地读取','共享入口'];
 const bottleneck=names.filter((_,i)=>Math.abs(a.duration[i]-a.t)<1e-9).join('、');
 el("results").innerHTML='<b>'+w+' GB · '+p.g+' 张 GPU · 每卡 '+fmt(a.w/p.g)+' GB</b>'+
 (a.table?stack(a.base/a.w):'')+
 metrics([['远端目标',fmt(a.demand*(1-p.hit/100))+' GB/s'],['每 GPU 可得',fmt(a.per)+' GB/s'],['装载下界',fmt(a.t)+' s'],['目标满足率',percent(a.cover)]])+
 '<p class="note">限制环节为'+bottleneck+'。每卡目标 4 GB/s，'+(a.possible?'命中率可行区间为 '+percent(a.low)+' 至 '+percent(a.high):'当前配置无可行命中率')+'。最快装载从 '+percent(a.optimum)+' 开始。</p>'+
 '<h4>同一份权重的装载时间（s）</h4>'+routes.map(([name,path],i)=>bar(name,a.times[i],Math.max(...a.times),'s',colors[i])+'<div class="flow">'+path+'</div>').join("")+
 '<small>远端和本地的在途时间分别为 80 和 40 μs。两路队列独立，共用 GPU 入口。</small>'+
 '<div class="charts"><section><h4>请求大小（KB）与吞吐（GB/s）</h4><div id="requests" class="plot"></div>'+
 '</section><section><h4>命中率（%）与装载时间（s）</h4><div id="hits" class="plot"></div>'+
 '</section></div><small>请求大小逐档翻倍，虚线为当前值。移动指针或聚焦后按左右键读取采样值。1 KB = 1024 B，1 GB = 10⁹ B。</small>';
 const samples=IO.sizes.map(kb=>IO.node({...p,kb}));
 plot('requests',IO.sizes,IO.sizes.indexOf(p.kb),'KB','GB/s',
   [['中转','host'],['本地','local'],['远端','remote']].map(([n,k])=>[n,samples.map(t=>t[k])]));
 const hs=fields.hit[1];
 plot('hits',hs,hs.indexOf(p.hit),'命中率 (%)','s',[['混合直通',hs.map(hit=>IO.node({...p,hit}).t)]]);
}
function timeline(a){
 const total=Math.max(a.last,80);
 const segment=(ms,color)=>'<i style="background:'+color+';width:'+ms/total*100+'%"></i>';
 const row=(label,blocks,end)=>'<div class="row"><span>'+label+'</span><div class="bar">'+blocks+'</div><b>'+fmt(end)+' ms</b></div>';
 return '<h4>同一起点的计算与预取（ms）</h4>'+
   row('计算',segment(80,'#10836c')+segment(a.exposed,'#ba4922'),80)+
   row('预取',segment(a.bulk,'#3164be')+segment(a.last-a.bulk,'#8052aa'),a.last)+
   '<small>绿色是本轮计算，红色是计算结束后的等待。蓝色为公共传输，紫色为最慢 Rank 后续延迟。两行读数分别为计算和预取时长。</small>';
}
function drawCluster(){
 const a=IO.cluster(p), sweep=IO.nodes.map(n=>IO.cluster({...p,n}));
 let grid='<span>台/卡</span>'+IO.gpus.map(g=>'<span>'+g+'</span>').join("");
 for(const n of IO.nodes){
  grid+='<span>'+n+'</span>';
  for(const g of IO.gpus){
   const v=IO.cluster({...p,g,n}).cover;
   const bg=v>=1?'#21815c':v>=.5?'#966205':v>=.2?'#bc4f20':'#b83142';
   grid+='<span class="'+(n===p.n&&g===p.g?'chosen':'')+'" style="background:'+bg+';color:white" title="'+n+' 台 / '+g+' 卡 · '+percent(v)+'">'+(v<1&&v>.995?'&lt;100':Math.round(100*v))+'%</span>';
  }
 }
 el("results").innerHTML='<b>'+p.profile+' · '+a.spec+'</b><small>DDN 档取手册顺序读上限，3FS 档取双端口单向线速。曲线均为估算。</small><b>'+p.n+' 台存储 → '+p.f+' GB/s 网络 → '+p.g+' 张 GPU</b>'+
 stack(a.share)+'<div>最忙节点 '+percent(a.share)+' · 其余节点 '+fmt(100-Number((100*a.share).toFixed(2)))+'%'+'（读取字节占比）</div>'+
 metrics([['存储侧上限',fmt(a.disk)+' GB/s'],['供给上限',fmt(a.rate)+' GB/s'],['总需求',a.demand+' GB/s'],['目标满足率',percent(a.cover)]])+
 '<p class="note">每台剩余读能力 '+fmt(a.c)+' GB/s。'+(a.threshold===null?(p.f<a.demand?'网络上限低于总需求。':'集中流量已耗尽单台读能力。')+'只加存储节点无法达标。':'达到目标至少需要 '+a.threshold+' 台存储。')+'</p>'+
 (p.profile.startsWith('3FS')?'<small>实测参照（不参与计算）　'+(a.peak===100?'240 台，后训练和评估并行，日均读 0.96 TiB/s，峰值 4.67 TiB/s。':'180 台，2024 年报告聚合读 8 TB/s。')+'</small>':'')+
 '<h4>A　节点数与读带宽（GB/s，横轴为等距档位）</h4><div class="plot" id="scale"></div>'+
 '<small>蓝线只计每台 '+a.peak+' GB/s，绿线同时计入写入、偏斜和网络。虚线为当前规模。聚焦曲线后按左右键读取数值。</small>'+
 '<h4>B　存储台数 × GPU 卡数的目标满足率</h4><div class="heat">'+grid+'</div>'+
 '<small>按每张卡 4 GB/s 计算，黑框为当前组合。绿、褐、橙、红四档的下界依次为 100%、50%、20%、0%，显示值取整。</small>'+
 '<div class="charts ranks"><section><h4>C　八个同步 Rank 的完成时间（ms）</h4>'+
 a.finish.map((t,i)=>bar('Rank '+i,t,a.last,'ms',t===a.last?'#bb5122':'#376cc1')).join("")+
 '</section><section>'+timeline(a)+
 '<p class="note">公共传输 '+fmt(a.bulk)+' ms，最慢完成 '+fmt(a.last)+' ms。与 80 ms 计算重叠后，仍需等待 '+fmt(a.exposed)+' ms。</p></section></div>'+
 '<small>每卡突发读取 0.1 GB，叠加各 Rank 的完成延迟。在高级参数中可单独调节 Rank 5。</small>';
 plot('scale',IO.nodes,IO.nodes.indexOf(p.n),'节点数','GB/s',[['总和上限',IO.nodes.map(n=>a.peak*n)],['受限供给',sweep.map(v=>v.rate)]]);
}
let prevWidth=0;
new ResizeObserver(()=>{
 if(prevWidth!==main.clientWidth){prevWidth=main.clientWidth;update()}
 if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+3)+'px';
}).observe(main);
update();
