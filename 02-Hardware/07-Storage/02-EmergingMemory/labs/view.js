'use strict';
const M=Memory72, G=M.G, $=id=>document.getElementById(id);
const isTier=!!$('tiers'), main=document.querySelector('main');
const initial={...M.defaults,batch:isTier?12:8}, p={...initial};
const fmt=(x,n=2)=>Number.isFinite(x)?x.toFixed(n):'∞', gb=x=>fmt(x/G);
const C=['#316ea5','#bc701e','#23796c','#8855a0','#ae435f','#316768'];
const range=(a,b,step=1)=>Array.from({length:Math.floor((b-a)/step)+1},(_,i)=>a+step*i);
const fields={
  model:['模型',['MoE','Dense'],null,['LLMSys-500B-A40','LLMSys-50B Dense']],
  arch:['存储组织',range(0,5),null,M.arch.map(a=>a[0])],
  context:['上下文',[4,8,16,32,64,128],'K'],batch:['Batch',range(1,128),''],
  eff:['有效带宽比例',range(25,100,5),'%'],target:['每步预算',range(1,30),' ms'],
  hot:['每层驻留专家',range(0,256),' / 256'],bw:['HBF 整页读',[0.192,0.384,0.768,1.024,1.536,2.048,2.56,3.072],' TB/s'],
  latency:['每层首字节延迟',range(0,100,5),' μs'],use:['页内利用率',[1.5625,6.25,12.5,25,50,75,100],'%'],
  window:['可重叠窗口',range(0,20,.5),' ms']
};
const names=isTier?['batch','context','hot','bw','latency','use','window','target']:['model','arch','batch','context','eff','target'];
for (const id of names) {
  const [name,values,unit,opts]=fields[id], label=document.createElement('label');
  label.htmlFor=id;
  label.innerHTML=name+(opts?'<select id="'+id+'">'+opts.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('')+'</select>':
    '<output class="reading" id="v'+id+'" for="'+id+'"></output><input id="'+id+'" type="range" min="0" max="'+(values.length-1)+'">');
  $('controls').append(label);
  $(id).oninput=()=>{p[id]=values[+$(id).value];draw()};
}
$('reset').onclick=()=>{Object.assign(p,initial);draw()};
const bar=(values,scale,colors=C)=>'<div class="bar">'+values.map((v,i)=>
  '<span style="background:'+colors[i]+';width:'+100*v/scale+'%"></span>').join('')+'</div>';
const keys=(labels,colors=C)=>'<div class="keys">'+labels.map((x,i)=>
  '<span><i style="background:'+colors[i]+'"></i>'+x+'</span>').join('')+'</div>';
const path=items=>'<div class="path">'+items.map(([s,c])=>'<span style="border-color:'+C[c]+'">'+s+'</span>').join(' → ')+'</div>';
const width=()=>Math.max(240,$('results').clientWidth);
function chart(title,xs,ys,plot,log=false){
  const w=width(), l=40,r=w-16,t=16,b=190;
  const axis=(a,lo,hi)=>x=>lo+(hi-lo)*(log?Math.log(x/a[0])/Math.log(a.at(-1)/a[0]):(x-a[0])/(a.at(-1)-a[0]));
  const X=axis(xs,l,r),Y=axis(ys,b,t);
  const text=(x,y,v,pos='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+pos+'">'+v+'</text>';
  const line=(x,y,u,v,color='#d5e1e3',dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  const dot=(x,y,c,r)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width="1.4"/>';
  return '<h4>'+title+'</h4><svg role="img" aria-label="'+title+'" viewBox="0 0 '+w+' 220">'+
    xs.map(x=>line(X(x),t,X(x),b)+text(X(x),b+18,x)).join('')+
    ys.map(y=>line(l,Y(y),r,Y(y))+text(l-7,Y(y)+4,y,'end')).join('')+
    plot(X,Y,line,dot,text,l,r,t,b)+'</svg>';
}
function limits(){
  const rows=M.arch.map((a,arch)=>M.system({...p,arch})), w=rows[p.arch];
  const curve=range(1,128).map(batch=>M.system({...p,batch}));
  const max=curve.filter(v=>v.fit).length, good=curve.filter(v=>v.fit&&v.ms<=p.target).length;
  const moe=p.model==='MoE', hi=Math.ceil(Math.max(p.target,...curve.filter(v=>v.fit).map(v=>v.ms))/4)*4;
  const idx=p.arch;
  let s='<div class="summary"><b>'+w.name+' · '+(w.fit?fmt(w.ms,3)+' ms / step':'容量不足')+'</b>　需求 '+gb(w.C)+' / '+gb(w.cap)+' GB<br>扫描范围内，容量允许的最大 Batch 为 '+max+'，同时满足时间预算的最大 Batch 为 '+good+'。</div>';
  s+='<details><summary>模型结构与单步数据通路</summary>'+path(moe?[['DSA × 48',0],['每 4 层共享索引',2],['每层 1 共享 + 16 / 256',3]]:[['3 GDN + 1 GQA',3],['重复 16 次',0],['64 × Dense FFN',2]]);
  s+=moe?'每层预计触及 '+fmt(256*w.coverage,1)+' 个不同的路由专家。':'循环状态每步读写，GQA 读取全部历史位置。';
  s+=path([[idx===5?'SRAM ∥ 3D DRAM':w.name,idx],[idx<3?'PHY + Interposer':idx===4?'Local port':idx===5?'Local + Vertical I/O':'Vertical I/O',1],['Tile buffer',3],['Compute',2]]);
  s+=bar([w.W,w.state,M.reserve],w.C)+keys(['权重 '+gb(w.W),'状态 '+gb(w.state),'预留 8 GB']);
  s+=bar([w.weights,w.read,w.write],w.D)+keys(['权重读 '+gb(w.weights),'状态读 '+gb(w.read),'状态写 '+fmt(w.write/G,5)+' GB']);
  s+='<small>单步 '+gb(w.D)+' GB，预算要求 '+fmt(w.D/G/p.target)+' TB/s。'+(idx===5?'两路分别搬运 '+w.paths.map(x=>gb(x.bytes)).join(' / ')+' GB，取较慢路径。':'八个等分域并行搬运。')+'</small>';
  s+='</details>';
  s+=chart('容量（GB）与有效带宽（TB/s）· 双对数轴',[64,96,160,256,384,512],[2,4,8,16,32,64,128],(X,Y,line,dot,text,l,r,t,b)=>
    rows.map((a,i)=>dot(X(a.cap/G),Y(a.bw),C[i],i===idx?8:5)).join('')+
    (w.C/G<=512?line(X(w.C/G),t,X(w.C/G),b,'#485962','4 3'):''),true);
  s+='<small>大点为所选组织。竖虚线为容量需求，'+(w.C/G>512?'已超出横轴。':'线右侧才有空间。')+'</small>';
  s+='<div class="data"><b>组织</b><b>GB</b><b>TB/s</b><b>ms / 步</b>'+rows.map((a,i)=>'<span><i style="background:'+C[i]+'"></i>'+a.name+'</span><span>'+a.cap/G+'</span><span>'+fmt(a.bw)+'</span><span class="'+(a.fit&&a.ms<=p.target?'ok':'warn')+'">'+(a.fit?fmt(a.ms,3):'放不下')+'</span>').join('')+'</div>';
  s+=chart('Batch 与单步访存时间下界（ms）',[1,32,64,96,128],range(0,hi,hi/4),(X,Y,line,dot,text,l,r,t,b)=>
    '<rect x="'+X(Math.max(1,max))+'" y="'+t+'" width="'+(r-X(Math.max(1,max)))+'" height="'+(b-t)+'" fill="#f7e6de"/>'+
    line(l,Y(p.target),r,Y(p.target),C[4],'5 3')+line(X(p.batch),t,X(p.batch),b,'#59626a','3 2')+
    (max?'<polyline fill="none" stroke="'+C[idx]+'" stroke-width="2.5" points="'+curve.slice(0,max).map((v,i)=>X(i+1)+','+Y(v.ms)).join(' ')+'"/>'+dot(X(max),Y(curve[max-1].ms),C[idx],3):'')+
    (w.fit?dot(X(p.batch),Y(w.ms),C[idx],6):''));
  s+='<small>竖线为当前 Batch，红虚线为预算，浅橙区无法驻留。仅计算数据通路。</small>';
  s+='<h4>单步搬运能耗（J）</h4>'+keys(['阵列','裸片间接口','片内搬运']);
  const sums=rows.map(x=>x.energy.reduce((a,b)=>a+b));
  s+=rows.map((x,i)=>x.fit?x.name+'　'+fmt(sums[i],3)+' J　<small>'+x.energy.map(e=>fmt(e,3)).join(' + ')+' J</small>'+bar(x.energy,Math.max(...sums.filter((v,i)=>rows[i].fit))):'').join('');
  return s+'<small>仅显示能驻留的组织。理想 FP4，含 80B 查找表，不计静态功耗与计算。能耗系数是教学假设。</small>';
}
const heatColors=['#99d8ca','#bfd8ee','#f6dda3','#edb0a2','#dce1e5'];
function status(q){
  if(!q.flash.fit)return 4;
  if(q.flash.ms>p.target)return 3;
  if(!q.all.fit)return 0;
  return q.flash.ms<=q.all.ms+1e-9?1:2;
}
function tiers(){
  const q=M.hybrid(p), f=q.flash;
  const verdict=['扩容且达标','不慢于全 HBM，达标','慢于全 HBM，达标','可驻留但超时','混合方案容量不足'];
  let s='<div class="summary"><b>'+verdict[status(q)]+'</b>　'+(f.fit?fmt(f.ms,3)+' ms / 步':'HBM 缺 '+gb(f.need-M.H)+' GB')+'<br>当前容量最多允许每层保留 '+(q.maxHot<0?'0 个专家，仍然放不下。':q.maxHot+' 个路由专家。')+'</div>';
  const viable=[];
  for(let hot=0;hot<=256;hot++){
    const r=M.hybrid({...p,hot}).flash;
    if(r.fit&&r.ms<=p.target)viable.push(hot);
  }
  const intervals=[];
  for(const h of viable){
    const prev=intervals.at(-1);
    if(prev&&prev[1]===h-1)prev[1]=h;
    else intervals.push([h,h]);
  }
  const span=intervals.map(([a,b])=>a===b?a:a+'–'+b).join('、');
  s+='<h4>每层 256 个路由专家 · 驻留数扫描</h4>'+
    '<p>满足容量和 '+p.target+' ms 预算的驻留数　<b>'+(span||'无可行解')+'</b></p>'+
    '<div class="scan" aria-hidden="true">'+range(0,256).map(h=>
      '<span style="background:'+(h>q.maxHot?heatColors[4]:viable.includes(h)?C[2]:heatColors[3])+'"></span>').join('')+
    '<em style="left:'+100*p.hot/256+'%"></em></div>'+
    '<div class="ticks"><span>0</span><span>64</span><span>128</span><span>192</span><span>256</span></div>'+
    keys(['达标','超时','放不下','当前 '+p.hot],[C[2],heatColors[3],heatColors[4],'#203140']);
  s+='<h4>模型数据放置（GB）</h4>'+keys(['HBM 权重','HBM 状态与预留','host DRAM 权重','HBF 权重']);
  const scale=Math.max(M.H,q.C);
  for(const [i,a] of [q.all,q.host,f].entries()){
    s+='<div>'+a.name+'　HBM '+gb(a.need)+' / 320'+(i?'　外置 '+gb(a.away):'')+'</div>'+
      bar([q.W-a.away,q.state+M.reserve,i===1?q.cold:0,i===2?q.cold:0],scale);
  }
  s+='<small>两种外置层各按 '+gb(M.tier)+' GB 计算。每层 '+p.hot+' / 256 驻留，均匀路由下，预计触及 '+fmt((256-p.hot)*q.coverage,1)+' 个非驻留专家。</small>';
  s+=path([['HBF 整页 '+gb(q.fetch*100/p.use)+' GB',3],['有效 '+gb(q.fetch)+' GB',1],['Tile SRAM',2]]);
  s+='<div class="data"><b>方案</b><b>本地 ms</b><b>暴露 ms</b><b>合计 ms</b>'+[q.all,q.host,f].map(a=>'<span>'+a.name+'</span>'+(a.fit?'<span>'+fmt(a.base,3)+'</span><span>'+fmt(a.exposed,3)+'</span><span class="'+(a.ms<=p.target?'ok':'warn')+'">'+fmt(a.ms,3)+'</span>':'<span>—</span><span>—</span><span class="warn">放不下</span>')).join('')+'</div>';
  s+='<details><summary>请求时间轴与带宽门槛</summary>';
  if(f.fit){
    const timeline=(name,v,c)=>'<div class="line"><span>'+name+'</span>'+bar(v,f.ms,c)+'</div>';
    s+=timeline('本地计算窗',[q.local],C)+timeline('HBF 读取',[q.local-q.hide,f.start,f.transfer],['transparent',C[1],C[3]])+
       timeline('关键路径',[q.local-f.overlap,f.overlap,f.exposed],[C[0],C[2],C[4]]);
    s+='<div style="display:flex;justify-content:space-between;margin-left:80px"><small>0</small><small>'+fmt(f.ms/2,3)+'</small><small>'+fmt(f.ms,3)+' ms</small></div>';
    s+=keys(['本地 '+fmt(q.local),'启动 '+fmt(f.start),'重叠 '+fmt(f.overlap),'传输 '+fmt(f.transfer),'暴露 '+fmt(f.exposed)]);
    s+='<small>将 48 层的服务时间合并展示。窗口限于 HBM 供数期间可同时执行的计算，启动段汇总各层首字节等待。</small>';
  }else s+='<p>减少驻留数、Batch 或上下文长度后再比较时序。</p>';
  const bound=x=>Number.isFinite(x)?fmt(x,3)+' TB/s':'无有限解';
  s+='<p>满足预算所需整页带宽　<b>'+(f.fit?bound(q.goal):'容量不足')+'</b><br>追平全 HBM 所需整页带宽　'+(q.all.fit?bound(q.parity):'全 HBM 容量不足')+'</p>';
  s+='</details>';
  s+='<h4>Batch × 上下文　混合访存时间（ms）</h4><small>行是 Batch，列是上下文长度。选择任意格切换工作点，× 表示放不下。</small>';
  const ctx=fields.context[1], batches=[...new Set([1,4,8,12,16,24,32,64,128,p.batch])].sort((a,b)=>a-b);
  s+='<div class="heat" style="grid-template-columns:32px repeat(6,minmax(0,1fr))"><span>B</span>'+ctx.map(v=>'<span>'+v+'K</span>').join('');
  for(const batch of batches){
    s+='<span>'+batch+'</span>';
    for(const context of ctx){
      const r=M.hybrid({...p,batch,context}), color=status(r);
      const value=r.flash.fit?fmt(r.flash.ms,r.flash.ms>=100?0:1):'×';
      s+='<button data-b="'+batch+'" data-s="'+context+'" aria-label="Batch '+batch+'，'+context+'K，'+verdict[color]+' '+value+'" aria-pressed="'+(batch===p.batch&&context===p.context)+'" style="background:'+heatColors[color]+'">'+value+'</button>';
    }
  }
  return s+'</div>'+keys(verdict,heatColors)+'<small>外置只读专家直接送入片上缓冲。全 HBM 使用相同的 320 GB 容量。判定使用未舍入数值，时间不含通信和排队。</small>';
}
function draw(){
  for(const id of names){
    const [,values,unit,opts]=fields[id];
    $(id).value=values.indexOf(p[id]);
    if(!opts){
      const value=p[id]+unit;
      $('v'+id).textContent=value;
      $(id).setAttribute('aria-valuetext',value);
    }
  }
  const expanded = !!$('results').querySelector('details[open]');
  $('results').innerHTML=isTier?tiers():limits();
  if (expanded) $('results').querySelector('details').open = true;
}
$('results').onclick=e=>{
  const d=e.target.dataset;
  if(!d.b)return;
  p.batch=+d.b;p.context=+d.s;draw();
  document.querySelector('[aria-pressed="true"]').focus({preventScroll:true});
};
draw();
let last=width();
new ResizeObserver(()=>{
  if(width()!==last){last=width();draw()}
  if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+3)+'px';
}).observe(main);
