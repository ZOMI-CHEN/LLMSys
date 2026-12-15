'use strict';
const mode = new URLSearchParams(location.search).get('mode') || 'hit';
const el = id => document.getElementById(id);
const methods = ['均匀', '运动', '变化点', '混合'];
const metrics = ['事件召回率', '快速召回率', '近静止遗漏率', '时间覆盖率', '中心距离'];
const params = {
  hit: ['短时事件覆盖率分析', ['fps','均匀采样帧率（FPS）',0.1,8,0.1,2], ['d','事件时长（秒）',0.1,2,0.05,1.6]],
  iou: ['时间偏移与 Temporal IoU', ['d','事件时长（秒）',0.1,2,0.05,1.3], ['dt','时间偏移（ms）',0,1000,25,725]],
  budget: ['PushT 固定帧预算实验', ['frames','每条轨迹选取的帧数',pushT.budgets,16], ['metric','曲线指标',metrics,metrics[0]]],
  load: ['多图输入与全注意力计算量', ['count','图像数（张）',0,6,1,2], ['size','每张图的视觉位置', [256,1024,4096],1024]]
};
const [title, ...controls] = params[mode];
document.title = document.querySelector('h3').textContent = title;
for (const [id,name,a,b,step,value] of controls) {
  const label = document.createElement('label');
  label.textContent = name;
  const choice = Array.isArray(a);
  const input = document.createElement(choice ? 'select' : 'input');
  input.id = id;
  if (choice) a.forEach(x => input.add(new Option(x,x,x===b,x===b)));
  else Object.assign(input, {type:'range', min:a, max:b, step, defaultValue:value});
  label.append(input);
  el('controls').append(label);
}
const val = id => Number(el(id).value);
const blue='#297fa4', green='#138374', gold='#b76e24', violet='#8661ac';
const fmt = n => n.toLocaleString('en-US',{maximumFractionDigits:2});
const pct = x => (100*x).toFixed(1)+'%';
const grid = (n,step) => Array.from({length:n+1},(_,i)=>i*step);
const svg = (h,s) => `<svg viewBox="0 0 600 ${h}">${s}</svg>`;
const text = (x,y,s,align='middle') => `<text x="${x}" y="${y}" text-anchor="${align}">${s}</text>`;
const rect = (x,y,w,h,c) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" fill-opacity=".25" stroke="${c}" rx="3"/>`;
function cards(pairs) {
  el('result').innerHTML=pairs.map(([name,v])=>`<div>${name}<strong>${v}</strong></div>`).join('');
}
function chart(ticks, xs, series, at, max, xlabel, ylabel, display, axis=fmt) {
  const x = t => 68+498*(t-ticks[0])/(ticks.at(-1)-ticks[0]);
  const y = v => 209-166*v/max;
  let lines = text(8,23,ylabel,'start')+text(315,259,xlabel);
  for (const v of grid(4,max/4)) {
    lines += `<path d="M68 ${y(v)}H566" stroke="#d3e1e4" stroke-dasharray="5 4"/>`+text(60,y(v)+5,axis(v),'end');
  }
  lines += `<path d="M68 43V209H566" stroke="#59707a" fill="none"/><path d="M${x(at)} 43V209" stroke="#748698" stroke-dasharray="4 4"/>`;
  for (const t of ticks) lines += text(x(t),232,t);
  let dots='';
  series.forEach(([label,c,fn,focus])=>{
    const pts = xs.map(t=>[x(t), y(fn(t))].join(',')).join(' ');
    lines += `<polyline points="${pts}" stroke="${c}" stroke-width="${focus?4:2.5}" opacity="${focus?1:0.8}" fill="none"/>`;
    for (const t of new Set([...ticks,at])) {
      const tip = `${label} · ${xlabel} ${t} · ${display(fn(t))}`;
      dots += `<circle tabindex="0" aria-label="${tip}" cx="${x(t)}" cy="${y(fn(t))}" r="${at===t?5:3.5}" fill="${c}" stroke="white"/>`;
    }
  });
  el('chart').innerHTML=svg(270,lines+dots);
  el('legend').innerHTML=series.map(([label,c])=>`<span><b style="color:${c}">●</b> ${label}</span>`).join('');
  el('readout').textContent='悬停或用 Tab 聚焦数据点查看读数';
  for (const dot of el('chart').querySelectorAll('circle')) {
    dot.onfocus=dot.onmouseenter=()=>{el('readout').textContent=dot.getAttribute('aria-label')};
  }
}
function rates([f,F,s,S,c,n,error]) {
  return [(f+s)/(F+S),f/F,1-s/S,c/n,error/(F+S)];
}
function budget() {
  const b=val('frames'), j=el('metric').selectedIndex, k=pushT.budgets.indexOf(b);
  const rows=pushT.counts.map(row=>row.map(rates));
  el('result').innerHTML='<table><thead><tr><th>策略</th><th>召回</th><th>快速召回</th><th>静止遗漏</th><th>覆盖</th><th>距离/ms</th></tr></thead><tbody>'+
    rows.map((row,i)=>`<tr><td>${methods[i]}</td>${row[k].map((v,m)=>`<td>${m===4?v.toFixed(1):pct(v)}</td>`).join('')}</tr>`).join('')+'</tbody></table>';
  const all=rows.map((row,i)=>[methods[i],[blue,gold,violet,green][i],t=>row[pushT.budgets.indexOf(t)][j]]);
  const time=j===4;
  chart(pushT.budgets,pushT.budgets,all,b,time?3000:1,'每条轨迹的帧预算',metrics[j]+(time?'（ms）':''),time?fmt:pct,time?fmt:v=>Math.round(v*100)+'%');
  el('note').textContent=`206 条仿真轨迹共选 ${fmt(206*b)} 帧。覆盖半径为 200 ms。静止指近静止，距离指事件中心到最近入选帧的平均时间差。曲线连线仅引导读数。`;
}
function theory() {
  const hit=mode==='hit', d=Math.round(val('d')*1000), at=val(hit?'fps':'dt');
  const ds=hit?[100,250,500,1000]:[200,500,1000,2000];
  const fn=(length,t)=>hit?Math.min(1,length*t/1000):Math.max(0,length-t)/(length+t);
  const series=[...ds,d].map((a,i)=>[(i===4?'当前 ':'')+a/1000+' s',[gold,'#6483bb',green,violet,blue][i],t=>fn(a,t),i===4]);
  if (hit) {
    cards([['至少命中一次',pct(fn(d,at))],['每分钟采样帧数',Math.round(60*at)]]);
    el('note').textContent='均匀随机相位，忽略视频边界和检测错误。粗线对应当前时长。';
  } else {
    const overlap=Math.max(0,d-at), scale=0.15;
    el('strip').innerHTML=svg(134,text(7,29,'真实事件','start')+text(7,83,'音频标注','start')+
      rect(122,10,d*scale,28,blue)+rect(122+at*scale,38,overlap*scale,24,gold)+
      rect(122+at*scale,62,d*scale,28,green)+
      '<path stroke="#728b94" d="M122 102H572"/>'+grid(6,0.5).map(t=>text(122+150*t,123,t+'s')).join(''));
    cards([['有效重叠时间',overlap+' ms'],['Temporal IoU',fn(d,at).toFixed(3)]]);
    el('note').textContent='两个等长区间只发生平移。粗线为当前时长，橙色标出共有时间。';
  }
  const xs=hit?[...grid(80,0.1),...ds.concat(d).map(a=>1000/a).filter(v=>v<=8)].sort((a,b)=>a-b):grid(200,5);
  chart(hit?grid(4,2):grid(4,250),xs,series,at,1,hit?'采样帧率（FPS）':'时间偏移（ms）',hit?'事件命中概率':'Temporal IoU',
    hit?pct:v=>v.toFixed(3),hit?v=>Math.round(100*v)+'%':fmt);
}
function load() {
  const n=val('count'), size=val('size'), len=1024+n*size;
  const ratio=len/1024;
  el('strip').innerHTML=svg(67,text(15,21,'文本 1,024','start')+text(585,21,'视觉 '+fmt(n*size),'end')+
    rect(15,32,570/ratio,22,blue)+(n?rect(15+570/ratio,32,570-570/ratio,22,green):''));
  cards([['总位置',fmt(len)],['长度倍率',ratio.toFixed(2)+'×'],['二次项倍率',(ratio**2).toFixed(2)+'×']]);
  const series=[256,1024,4096].map((a,i)=>[a+' 位置/图',[green,blue,gold][i],t=>(1+t*a/1024)**2,a===size]);
  // Plot the selected budget on a linear axis to keep small ratios readable.
  chart(grid(6,1),grid(60,0.1),series.filter(s=>s[3]),n,(1+6*size/1024)**2,'图像数（张）','全注意力二次项（相对纯文本）',v=>fmt(v)+'×');
  el('note').textContent='固定隐藏宽度，忽略边界标记。这里只比较全注意力二次项，不含视觉编码、前馈层和通信。';
}
const draw=mode==='budget'?budget:mode==='load'?load:theory;
el('controls').oninput=draw;
el('controls').onchange=draw;
el('reset').onclick=()=>{
  el('controls').reset();
  for(const select of document.querySelectorAll('select[hidden]')) {
    const range=select.nextElementSibling;
    range.value=select.selectedIndex;
    range.dispatchEvent(new Event('input'));
  }
  draw();
};
draw();

if (window.frameElement) {
  new ResizeObserver(() => {
    window.frameElement.style.height = Math.ceil(document.body.getBoundingClientRect().height + 4) + 'px';
  }).observe(document.body);
}
