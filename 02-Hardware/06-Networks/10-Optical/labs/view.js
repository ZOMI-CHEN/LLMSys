'use strict';
const $=id=>document.getElementById(id);
const power=document.body.dataset.lab==='power';
const initial=power?optics.powerDefaults:optics.defaults;
const fields=power?[
 ['focus','查看通路',optics.names],['ports','目标端口数',1,256,1,'个'],
 ['rate','单端口速率',[0.8,1.6,3.2],'Tb/s'],['budget','I/O 预算',0,2048,8,'W'],
 ...optics.names.map(n=>[n.toLowerCase(),n,2,25,0.5,'pJ/bit']),
 ['edge','可布线边长',80,320,10,'mm'],['base','固定功耗',0,1200,25,'W'],['laser','光源电功耗',0,256,8,'W'],['cooling','冷却附加比例',0,30,1,'%']
]:[
 ['phase','目标通信阶段',['A · 原配对','B · 错开一位','C · 错开两位']],
 ['mode','派发方式',['BF16 · 每专家一份','BF16 · 每目的节点一份','FP8 · 每专家一份']],
 ['layout','专家放置',['连续编号','组内交错']],
 ['hot','主编号块内的专家数',4,spec.ffn.top_k,1,'个'],
 ['tokens','每节点每轮 token',[1,16,64,256,512,1024,2048,4096,8192,16384],'个'],
 ['rounds','稳定轮数',[1,2,4,8,16,32,64],'轮'],['setup','一次重构',0,40,1,'ms'],
 ['cut','EPS 单向割带宽',400,1600,100,'Gb/s']
];
const palette=['#295a97','#b95b09','#087e70','#764bb3'];
const keys=power?optics.names:['固定 EPS','固定光路 A','按阶段配对'];
const range=(n,fn)=>Array.from({length:n},(_,i)=>fn(i));
const fmt=(x,n=2)=>Number(x.toFixed(n)).toString();
const num=x=>x!==0 && Math.abs(x)<.01?x.toPrecision(3):fmt(x,3);
const legend=(names,colors=palette)=>'<div class="legend">'+names.map((n,i)=>
  '<span><i class="key" style="background:'+colors[i]+'"></i>'+n+'</span>').join('')+'</div>';
const categorical=v=>Array.isArray(v)&&typeof v[0]==='string';
for(const [id,label,min,max,step] of fields){
  const group=document.createElement('label');
  const el=document.createElement(categorical(min)?'select':'input');
  group.htmlFor=el.id=id;group.textContent=label;
  if(categorical(min))min.forEach((v,i)=>el.add(new Option(v,i)));
  else{
    el.type='range';el.min=Array.isArray(min)?0:min;el.max=Array.isArray(min)?min.length-1:max;
    el.step=step||1;
    const tag=document.createElement('span');tag.className='reading';group.append(tag);
  }
  group.append(el);$('controls').append(group);
}
function read(){
  const p={};
  for(const [id,,min,max,,unit] of fields){
    const el=$(id);
    const mapped=Array.isArray(min)&&!categorical(min);
    p[id]=mapped?min[+el.value]:+el.value;
    if(!categorical(min)){
      const label=p[id]+' '+(mapped?max:unit);
      el.previousElementSibling.textContent=label;el.setAttribute('aria-valuetext',label);
    }
  }
  return p;
}
function reset(){
  for(const [id,,min] of fields)$(id).value=Array.isArray(min)&&!categorical(min)?min.indexOf(initial[id]):initial[id];
  render();
}
function tiles(rows,fn){
  return '<div class="tiles">'+rows.map((r,i)=>'<div class="tile" style="--ink:'+palette[i]+'">'+keys[i]+fn(r,i)+'</div>').join('')+'</div>';
}
// Scalar functions are also used for the keyboard and pointer readout.
function plot(id,xMax,xNow,fn,units,markers=[],step=false){
  const box=$(id), W=box.clientWidth,H=W<500?228:260;
  const a=52,b=W-16,t=14,h=H-34;
  const high=Math.max(...fn(xMax),...markers.filter(m=>m.y).map(m=>m.y))||1;
  const quantum=10**(Math.floor(Math.log10(high))-1);
  const maxY=4*quantum*Math.ceil(high/(4*quantum));
  const X=v=>a+v/xMax*(b-a),Y=v=>h-v/maxY*(h-t);
  const tick=v=>v>0&&v<0.01?v.toExponential(1):v>=100?fmt(v,1):fmt(v,2);
  const line=(x,y,u,v,stroke,dash='')=>'<path d="M'+x+' '+y+' L'+u+' '+v+'" stroke="'+stroke+'" stroke-dasharray="'+dash+'" fill="none"/>';
  const text=(x,y,s,anchor='middle')=>'<text x="'+x+'" y="'+y+'" font-size="12" text-anchor="'+anchor+'" fill="#47616c">'+s+'</text>';
  let html='';
  for(let i=0;i<=4;i++){
    const y=Y(maxY*i/4),x=X(xMax*i/4);
    html+=line(a,y,b,y,'#dce6e8')+text(a-6,y+4,tick(maxY*i/4),'end');
    html+=text(x,h+21,tick(xMax*i/4),i===4?'end':'middle');
  }
  for(const m of markers){
    if(m.y!==undefined)html+=line(a,Y(m.y),b,Y(m.y),'#9a571c','6 3');
    if(m.x!=null&&m.x<=xMax)html+=line(X(m.x),t,X(m.x),h,'#a15518','5 3');
  }
  const samples=step?Array.from(new Set([0,xMax,...step.filter(v=>v<xMax)])).sort((x,y)=>x-y):[0,xMax];
  const vals=samples.map(fn);
  keys.forEach((_,j)=>{
    const d=samples.map((x,i)=>(i?(step?'H'+X(x)+'V':'L'+X(x)+' '):'M'+X(x)+' ')+Y(vals[i][j])).join(' ');
    html+='<path d="'+d+'" fill="none" stroke="'+palette[j]+'" stroke-width="2.3" stroke-dasharray="'+['','7 3','3 2','9 2 3 2'][j]+'"/>';
  });
  html+=line(X(xNow),t,X(xNow),h,'#536571','3 3');
  fn(xNow).forEach((v,i)=>{html+='<circle cx="'+X(xNow)+'" cy="'+Y(v)+'" r="'+(6-i)+'" fill="'+palette[i]+'"/>';});
  box.innerHTML='<svg role="slider" aria-label="沿横轴读数，'+units[0]+'" aria-valuemin="0" aria-valuemax="'+xMax+'" tabindex="0" viewBox="0 0 '+W+' '+H+'">'+html+'<g></g></svg><output class="trace"></output>';
  const svg=box.firstChild;
  let x=xNow;
  function show(val){
    x=Math.max(0,Math.min(xMax,val));
    svg.lastChild.innerHTML=line(X(x),t,X(x),h,'#78949d');
    const message=num(x)+' '+units[0]+' ｜ '+fn(x).map((y,i)=>keys[i]+' '+num(y)).join(' · ')+' '+units[1];
    box.lastChild.textContent=message;
    svg.setAttribute('aria-valuenow',x);svg.setAttribute('aria-valuetext',message);
  }
  svg.onpointermove=e=>show((e.clientX-svg.getBoundingClientRect().left-a)*xMax/(b-a));
  svg.onpointerleave=()=>show(xNow);
  svg.onkeydown=e=>{
    const dir={ArrowRight:1,ArrowLeft:-1,ArrowUp:1,ArrowDown:-1}[e.key];
    if(dir){e.preventDefault();show(x+dir*xMax/100);}
  };
  show(xNow);
}
function powerView(p){
  const rows=optics.power(p),r=rows[p.focus];
  const items=[p.base,r.io,p.laser,r.heat], colors=['#6a798c','#147b71','#2360a2','#b95b09'];
  $('view').innerHTML=`
    <div class="path" style="--offset:${-22.62*p.focus}%"><img src="../images/integration.png" alt="${r.name} 电链路与光引擎"></div>
    <div class="summary">${p.ports} × ${p.rate} Tb/s = ${fmt(r.capacity)} Tb/s，边缘带宽密度 ${fmt(r.density,3)} Tb/s/mm。按 ${r.name} 满配，I/O ${fmt(r.io)} W，预算${r.margin>=0?'剩余':'缺口'} ${fmt(Math.abs(r.margin))} W，合计 ${fmt(r.total)} W。</div>
    <div class="strip">${items.map((v,i)=>'<span style="width:'+v/r.total*100+'%;background:'+colors[i]+'"></span>').join('')}</div>
    ${legend(['固定','I/O','光源','冷却'].map((s,i)=>s+' '+fmt(items[i])+' W'),colors)}
    <small>假设满载收发，按单向容量归一化，四种方案共用固定项。预算只约束 I/O，最多 256 个端口。橙线为电链路，蓝线为光链路。</small>
    ${tiles(rows,v=>'<b>'+fmt(v.io)+' W</b>可开 '+v.maxPorts+' 口<br>'+fmt(v.usable)+' Tb/s')}
    <h4>单向容量（Tb/s）与 I/O 功耗（W）</h4>
    ${legend(keys)}<div id="watts"></div>
    <small>棕色水平线是预算，圆点是目标容量。滑过曲线或聚焦后按方向键读取任一位置。</small>
    <h4>I/O 预算（W）与可开通容量（Tb/s）</h4>
    ${legend(keys)}<div id="portsPlot"></div>
    <small>按完整端口向下取整，圆点为当前预算。曲线封顶后再增加预算也无法增加端口。</small>`;
  plot('watts',256*p.rate,r.capacity,x=>rows.map(a=>x*a.energy),['Tb/s','W'],[{y:p.budget}]);
  plot('portsPlot',2048,p.budget,x=>optics.power({...p,budget:x}).map(a=>a.usable),['W','Tb/s'],[],
    rows.flatMap(a=>range(256,i=>(i+1)*a.energy*p.rate)));
}
function heat(data,x,y,cell){
  const span=(v,style='',cls='')=>'<span class="'+cls+'" style="'+style+'">'+v+'</span>';
  let s=span('')+x.map(v=>span(v)).join('');
  data.forEach((row,i)=>{s+=span(y[i]);row.forEach((v,j)=>{
    const [value,intensity,cls]=cell(v,i,j);
    s+=span(value,'background:rgba('+(intensity<0?'195,85,15,':'0,107,99,')+Math.abs(intensity)+');color:'+(Math.abs(intensity)>.65?'white':'#183d44'),cls);
  });});
  return '<div class="matrix" style="grid-template-columns:repeat('+(x.length+1)+',1fr)">'+s+'</div>';
}
function networkView(p){
  const n=optics.network(p,spec),[base,fixed,dyn]=n.paths;
  const names=range(8,i=>'N'+i),ph='abc'[p.phase],vol=n.gb*1e9;
  const rounds=[1,2,4,8,16,32,64],times=[...new Set([0,1,5,10,20,40,p.setup])].sort((a,b)=>a-b);
  const grid=heat(n.demand,names,names,(v,i,j)=>[v?fmt(v/vol*100,1):'·',v/vol,optics.pair(i,p.phase)===j?'active':'']);
  const speed=heat(times.map(t=>rounds.map(r=>n.gain(r,t))),rounds,times,(v,i,j)=>
    [v<.01?'<0.01':v.toFixed(2),Math.sign(v-1)*Math.min(.95,Math.abs(v-1)*1.7),rounds[j]===p.rounds&&times[i]===p.setup?'here':'']);
  $('view').innerHTML=`
  <small>${spec.name} · EP = 8 · 每节点 ${spec.ffn.routed_experts/8} 个路由专家。固定 EPS 接入全部端口，另两种配置各用一个 200 Gb/s 端口直连、一个接 EPS。</small>
  <h4>N0 的一个 token · 路由专家与所在节点</h4>
  <div class="experts">${n.example.map(({expert,rank})=>'<span style="border-color:'+palette[rank-4]+'">E'+expert+'<br><b>N'+rank+'</b></span>').join('')}</div>
  <small>每块 32 个连续编号。保持编号，切换放置方式可比较同一组专家现在分布在哪些节点。下图仅画直连端口。</small>
  <div class="row">
    <div><h4>初始光路 A</h4><img src="../images/phase-a.png" alt="固定光路 A，N0 至 N3 依次接 N4 至 N7"></div>
    <div><h4>目标光路 ${ph.toUpperCase()}</h4><img src="../images/phase-${ph}.png" alt="目标光路 ${ph}"></div>
  </div>
  <div class="row"><div><h4>派发占比（行发、列收，%）</h4>${grid}</div><div>
    <p>${range(4,i=>'N'+i+' ↔ N'+optics.pair(i,p.phase)).join('　')}</p>
    <p>橙框表示目标配对。固定 A 可直连 ${fmt(100*fixed.match)}%，目标光路可直连 ${fmt(100*dyn.match)}%。每个节点发出 ${num(n.gb)} GB。</p>
    <small>每个 token 选 ${spec.ffn.top_k} 个对侧专家，剩余名额在另外三个编号块间轮转。矩阵为期望字节占比，点号表示无流量。只计派发，忽略同步与计算重叠。</small>
  </div></div>
  ${tiles(n.paths,r=>'<b>'+num(r.ms)+' ms</b>直连 '+fmt(r.direct)+' Gb/s<br>分组 '+fmt(r.packet)+' Gb/s<br>重构 '+r.setup+' ms')}
  <div class="summary">相对 EPS 的加速比为 ${num(base.ms/dyn.ms)}。${n.threshold===null?'改接后带宽未超过 EPS，增加发送量也无法获益。':'每节点发送量超过 '+n.threshold.toFixed(3)+' GB 时快于 EPS。'}${n.both===null?'无法同时快于两条固定基线。':n.both===n.threshold?'超过这一临界点也快于固定光路。':'要同时快于两条固定基线，须超过 '+n.both.toFixed(3)+' GB。'}</div>
  <h4>每节点发送量（GB）与完成时间（ms）</h4>${legend(keys)}<div id="latency"></div>
  <small>固定当前流量比例。圆点为工作点，棕色竖线为与 EPS 的临界点（若存在）。实线与虚线可能重合，聚焦后按方向键可逐点比较。</small>
  <h4>稳定轮数与重构时间（ms）对加速比的影响</h4>
  <small>列为稳定轮数，行为重构时间。绿色快于 EPS，橙色慢于 EPS，深框为当前组合。选择 A 时沿用原光路。</small>
  ${speed}
  <small>每格为固定 EPS 耗时除以按阶段配对耗时，等于同等发送量下的有效吞吐量之比。轮数翻倍时发送量也翻倍。</small>`;
  const far=Math.max(n.gb*1.2,(n.threshold||0)*1.25);
  const step=10**(Math.floor(Math.log10(far))-1);
  const xmax=4*step*Math.ceil(far/(4*step));
  plot('latency',xmax,n.gb,x=>n.paths.map(r=>optics.delay(x,r.bw,r.setup)),['GB','ms'],[{x:n.threshold}]);
}
let width;
function render(){width=$('view').clientWidth;if(!width)return;(power?powerView:networkView)(read());}
$('controls').oninput=render;
$('reset').onclick=reset;
reset();
new ResizeObserver(()=>{
  if(width!==$('view').clientWidth)render();
  if(window.frameElement)window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+6)+'px';
}).observe(document.body);
