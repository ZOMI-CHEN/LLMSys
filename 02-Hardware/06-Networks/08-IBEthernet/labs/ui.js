'use strict';
const $=id=>document.getElementById(id),M=Network, transferLab=document.body.dataset.lab==='transfer';
const colors=['#246ab3','#078370','#bc580d','#7c4db4','#53616b'];
const protocols=['Native IB','RoCEv2','UET / RUD'], policies=['ECMP','4 QP','Adaptive','Spray'];
const fmt=(v,d=2)=>v.toFixed(d), size=v=>v<1024?v+' B':v<1048576?v/1024+' KB':v/1048576+' MB';
const seq=(n,start=0,step=1)=>Array.from({length:n},(_,i)=>start+step*i);
const fields=transferLab ? [
 ['size','消息大小',M.messages,M.kv*1024,size],
 ['count','并行网卡数',M.nicCounts,4,String],
 ['rate','单卡单向速率',[400,800],400,v=>v+' Gb/s'],
 ['mtu','Payload MTU',[1024,2048,4096],4096,size],
 ['extra','额外开销 / 包',seq(17,0,4),0,size],
 ['eff','剩余链路效率',seq(41,60),95,v=>v+'%'],
 ['nic','两端合计',seq(41,0,.25),2,v=>v+' μs'],
 ['fabric','固定网络时延',seq(21,0,.25),1,v=>v+' μs'],
 ['protocol','查看报文',protocols,1],
 ['packet','所在位置',['首包','末包'],0]
]:[
 ['h','优先选择热门专家',seq(9),0,v=>v+' / 16'],
 ['stripe','专家放置',['连续分组','按节点轮转'],0],
 ['combine','通信阶段',['Dispatch','Combine'],0],
 ['policy','查看链路',policies,0],
 ['src','观察 token 的源节点',seq(32),1,v=>'N'+v],
 ['delay','跨路径重组时延',seq(21),2,v=>v+' μs'],
 ['seed','随机种子',seq(11,63),68,String]
];
$('controls').innerHTML=fields.map(([k,title,v,,f])=>'<label>'+title+(f?
  '<output class="reading" for="'+k+'"></output><input id="'+k+'" type="range" min="0" max="'+(v.length-1)+'" step="1">':
  '<select id="'+k+'">'+v.map((name,i)=>'<option value="'+i+'">'+name+'</option>').join('')+'</select>')+'</label>').join('');
const svg=(w,h,body)=>'<svg viewBox="0 0 '+w+' '+h+'">'+body+'</svg>';
const label=(x,y,value,anchor='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'">'+value+'</text>';
const line=(x,y,u,v,c='#dae3e9',w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'"/>';
const dot=i=>'<i style="background:'+colors[i]+'"></i>';
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<div><small>'+k+'</small><b>'+v+'</b></div>').join('')+'</div>';
const heading=t=>'<h4>'+t+'</h4>';
let charts=[];
function plot(title,names,rows,ticks,index,xlabel,decimals=2) {
  const w=Math.max(245,$('view').clientWidth),lo=51,hi=w-15;
  const ratio=title.includes('加速比');
  const base=ratio?Math.min(...rows.flat())-.015:0;
  const max=ratio?Math.max(...rows.flat())+.015:title.includes('占比')?100:Math.max(.01,...rows.flat())*1.05;
  const X=i=>lo+(hi-lo)*i/(rows.length-1),Y=v=>185-(v-base)/(max-base)*171;
  let body='';
  for(let i=0;i<=4;i++) {
    const v=base+(max-base)*i/4;
    body+=line(lo,Y(v),hi,Y(v))+label(lo-6,Y(v)+4,fmt(v,max<10?2:max<100?1:0),'end');
  }
  for(let i of [0,Math.floor((rows.length-1)/2),rows.length-1])
    body+=label(X(i),204,ticks[i],i===0?'start':i===rows.length-1?'end':'middle');
  if(ratio) body+=line(lo,Y(1),hi,Y(1),'#728690',1.5);
  body+=line(X(index),9,X(index),185,'#7a8c94',1.5);
  names.forEach((name,j)=>{
    const pts=rows.map((row,i)=>X(i)+','+Y(row[j])).join(' ');
    body+='<polyline points="'+pts+'" fill="none" stroke="'+colors[j]+'" stroke-width="2.2" stroke-dasharray="'+['none','7 3','3 3','10 3 2 3','2 5'][j]+'"/>';
    rows.forEach((row,i)=>body+='<circle cx="'+X(i)+'" cy="'+Y(row[j])+'" r="'+(i===index?4:1.8)+'" fill="'+colors[j]+'"/>');
  });
  const id='chart'+charts.length;
  charts.push(()=>{
    const el=$(id),read=el.nextElementSibling;
    let i=index;
    function show(k) {
      i=Math.max(0,Math.min(k,rows.length-1));
      read.innerHTML='<strong>'+ticks[i]+'</strong>'+names.map((n,j)=>'<b style="color:'+colors[j]+'">'+n+' '+fmt(rows[i][j],decimals)+'</b>').join('');
      el.setAttribute('aria-valuenow',i);el.setAttribute('aria-valuetext',read.textContent);
    }
    el.onpointermove=e=>show(Math.round(((e.clientX-el.getBoundingClientRect().left)*w/el.clientWidth-lo)/(hi-lo)*(rows.length-1)));
    el.onpointerleave=()=>show(index);
    el.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(i+(e.key==='ArrowLeft'?-1:1));}};
    show(i);
  });
  return '<div class="chart">'+heading(title)+'<small>'+xlabel+' · 竖线为当前档位，悬停或用左右键查值</small><div id="'+id+'" role="slider" aria-label="'+title+'" aria-valuemin="0" aria-valuemax="'+(rows.length-1)+'" tabindex="0">'+svg(w,213,body)+'</div><div class="read"></div></div>';
}
function transfer(c) {
  const p=c.protocol,v=M.transfer(c,p),one=!c.packet||v.n===1;
  const data=one?v.firstData:v.tail;
  const fields=M.formats[p].filter(([k])=>k!=='RETH'||one).slice();
  if(c.extra) fields.push(['Extra',c.extra]);
  fields.splice(fields.findIndex(([n])=>['ICRC','FCS'].includes(n)),0,['Payload',data]);
  let out=heading(protocols[p]+' · 第 '+(one?1:v.n)+' / '+v.n+' 包');
  out+='<div class="field">'+fields.map(([n,b])=>'<span class="'+(n==='Payload'?'data':'')+'">'+n+' '+b+' B</span>').join('')+'</div>';
  out+='<small>按发送顺序示意，PRE 与 IFG 合列在末尾。各协议的双色条中，绿色为有效载荷，橙色为开销。</small>';
  const [slow,fast]=[400,800].map(rate=>M.transfer({...c,rate},p));
  const cross=M.crossover(c,p);
  out+=stats([['完成时间',fmt(v.time,3)+' μs'],['有效带宽',fmt(v.bw,3)+' GB/s'],['800 / 400 加速比',fmt(slow.time/fast.time,3)+' ×']]);
  const parts=[v.fixed,v.payload,v.overhead],labels=['固定处理与传播','载荷串行化','封装与间隔'];
  const delta=M.transfer(c,1).overhead-M.transfer(c,0).overhead;
  const duration=t=>fmt(t,t<.1?5:3)+' μs';
  out+=heading(protocols[p]+' · 完成时间构成');
  out+='<div class="bar" aria-hidden="true">'+parts.map((t,i)=>'<i style="background:'+colors[i]+';width:'+100*t/v.time+'%"></i>').join('')+'</div>';
  out+=parts.map((t,i)=>'<div class="line"><span>'+dot(i)+labels[i]+'</span><b>'+duration(t)+' · '+fmt(100*t/v.time)+'%</b></div>').join('');
  out+='<p>同一消息，400 Gb/s 需 '+duration(slow.time)+'，800 Gb/s 需 '+duration(fast.time)+'。固定成本每增加 1 μs，两者都多用 1 μs。</p>';
  out+='<p>当前速率下，仅将 IB 封装换成 RoCEv2，多用 '+duration(delta)+'，占同条件 RoCEv2 总时间的 '+fmt(100*delta/M.transfer(c,1).time,3)+'%。</p>';
  out+='<small>首个串行化时间不低于固定时间的采样点为 '+(cross?size(cross):'量程外')+'。满包渐近上限 '+fmt(v.limit)+' GB/s。</small>';
  for(let i=0;i<3;i++){
    const a=M.transfer(c,i);
    out+='<div class="line"><b>'+dot(i)+protocols[i]+'</b><small>'+a.wire.toLocaleString('en-US')+' B · Payload '+fmt(a.share*100)+'%</small></div><div class="bar"><i style="width:'+a.share*100+'%"></i></div>';
  }
  const rack=M.injection(c,p);
  const batch=t=>t>=1000?fmt(t/1000,3)+' ms':duration(t);
  out+=heading('超节点注入 · '+rack.blocks+' 块 × '+size(c.size));
  out+='<small>以下按整块分配，每张发送网卡配一个独立接收端口。单卡逐块发送，卡间并行。上方报文与下方消息大小曲线均以单卡为准。</small>';
  out+='<section id="injection">'+stats([['标称注入带宽',fmt(rack.peak,0)+' GB/s'],['整批有效带宽',fmt(rack.bw)+' GB/s'],['整批完成时间',batch(rack.time)]])+'</section>';
  out+='<p>首轮使用 '+rack.active+' / '+c.count+' 张网卡，共 '+rack.rounds+' 轮，末轮有 '+rack.last+' 张网卡发送。若数据只在一张 GPU 上，需另计跨卡分发的成本。</p>';
  out+=plot('整批有效带宽（GB/s）',['400 Gb/s','800 Gb/s'],
    M.nicCounts.map(count=>[400,800].map(rate=>M.injection({...c,count,rate},p).bw)),
    M.nicCounts.map(String),M.nicCounts.indexOf(c.count),'并行网卡数 · 离散档位 · '+protocols[p]);
  out+=heading('单卡传输 · 消息大小扫描');
  const runs=M.messages.map(size=>protocols.map((_,i)=>M.transfer({...c,size},i)));
  const at=M.messages.indexOf(c.size),ticks=M.messages.map(size);
  out+=plot('完成时间（μs）',protocols,runs.map(row=>row.map(a=>a.time)),ticks,at,'消息大小 · 离散档位',4);
  out+=plot('有效带宽（GB/s）',protocols,runs.map(row=>row.map(a=>a.bw)),ticks,at,'消息大小 · 离散档位',3);
  out+=plot('固定时延占比（%）',['400 Gb/s','800 Gb/s'],M.messages.map(size=>[400,800].map(rate=>100*(c.nic+c.fabric)/M.transfer({...c,rate,size},p).time)),ticks,at,'消息大小 · '+protocols[p]);
  return out;
}
function heat(values,cols,rows,xname,yname,unit,max,blue=false) {
  const step=cols===32?9:34,dy=cols===32?9:23,width=cols*step+51,height=rows*dy+47;
  let b='';
  for(let x=0;x<cols;x++)if(cols!==32||x%8===0)b+=label(38+(x+.5)*step,16,xname+x);
  for(let y=0;y<rows;y++){
    if(rows!==32||y%8===0)b+=label(34,27+(y+.5)*dy,yname+y,'end');
    for(let x=0;x<cols;x++) {
      const v=values[y*cols+x],a=blue?v/max:Math.sqrt(v/max);
      const fill=blue?'#006d79':'#dc660d';
      b+='<rect x="'+(38+x*step)+'" y="'+(23+y*dy)+'" width="'+(step-1)+'" height="'+(dy-1)+'" fill="'+fill+'" fill-opacity="'+(.035+.965*a)+'"><title>'+yname+y+' / '+xname+x+' · '+fmt(v,blue?1:0)+unit+'</title></rect>';
      if(blue) b+='<text x="'+(38+(x+.5)*step)+'" y="'+(27+(y+.5)*dy)+'" text-anchor="middle" style="font-size:10px;fill:'+(a>.68?'white':'#0a2832')+';pointer-events:none">'+fmt(v,1)+'</text>';
    }
  }
  return svg(width,height,b+label(width/2,height-5,'0 – '+fmt(max,0)+' '+unit+' · 深色值高'));
}
function experts(c,m) {
  const chosen=m.routes[c.src*M.tokens],dst=chosen.map(e=>M.placement(e,c.stripe));
  let b=label(38,18,'Token')+label(153,18,'Expert')+label(263,18,'Node');
  const unique=[...new Set(dst)].sort((a,b)=>a-b);
  const y=i=>38+18*i;
  const pos=n=>y((unique.indexOf(n)+.5)*16/unique.length-.5);
  chosen.forEach((e,i)=>{
    const color=e<8?'#d26c18':'#518abb';
    b+=line(58,173,125,y(i),color,1.5)+line(181,y(i),235,pos(dst[i]),color,1.5);
    b+='<rect x="125" y="'+(y(i)-8)+'" width="56" height="16" fill="'+(e<8?'#ffdda9':'#e4f0fb')+'"/>'+label(153,y(i)+4,'E'+e);
  });
  unique.forEach(n=>b+=label(260,pos(n)+4,'N'+n));
  return svg(296,327,b+label(29,170,'N'+c.src)+label(29,188,'T0'));
}
let cache='',results;
function routing(c) {
  const key=[c.seed,c.combine,c.stripe,c.delay].join(',');
  if(key!==cache){results=M.sweep(c);cache=key;}
  const m=results[c.h],s=m.stats[c.policy],l=s.loads;
  const rx=l.slice(32,64),tx=l.slice(0,32),hot=rx.indexOf(Math.max(...rx));
  const most=tx.indexOf(Math.max(...tx));
  const mb=Array.from(m.matrix,v=>v/1024);
  const cells=start=>seq(32).map(i=>100*s.util[start+i]);
  let out='<div class="pair"><div>'+heading('首个 token 的 Top-16')+experts(c,m)+'</div><div>'+heading((c.combine?'Combine':'Dispatch')+' · 行发列收')+heat(mb,32,32,'N','N','KB',Math.max(...mb))+'</div></div>';
  out+='<p class="note">橙线连接 E0–E7 中被选中的专家。左图始终沿 Dispatch 方向，右图统计全部 1,024 个 token。最忙发送端 N'+most+'，最忙接收端 N'+hot+'，接收 '+Math.max(...rx).toLocaleString('en-US')+' B。矩阵色阶按本轮最大值缩放。</p>';
  out+=heading(policies[c.policy]+' · 32 个节点，8 台 Leaf，4 台 Spine');
  out+=stats([['阶段完成',fmt(s.total)+' μs'],['流 P99',fmt(s.p99)+' μs'],['聚合有效带宽',fmt(s.bw)+' GB/s']]);
  out+='<div class="pair"><div>'+heading('Leaf → Spine')+heat(cells(64),4,8,'S','L','%',100,true)+'</div><div>'+heading('Spine → Leaf')+heat(cells(96),4,8,'S','L','%',100,true)+'</div></div>';
  out+='<p>行列交点对应一条有向链路。按阶段完成时间折算的利用率上限为 100%。接入下界 '+fmt(s.access)+' μs，交换层下界 '+fmt(s.fabric)+' μs。'+(s.access>=s.fabric?'即使完全平衡交换层，也要等最忙的接入口。':'交换层更忙，换路有机会缩短等待。')+'</p>';
  out+=heading('同一矩阵下的 '+s.fct.length+' 条节点对流');
  m.stats.forEach((a,i)=>out+='<div class="line pick"><b>'+dot(i)+policies[i]+'</b><small>完成 '+fmt(a.total)+' μs　P99 '+fmt(a.p99)+' μs　交换层下界 '+fmt(a.fabric)+' μs</small></div>');
  const ticks=seq(9).map(v=>'h = '+v);
  out+=plot('阶段完成时间（μs）',[...policies,'接入下界'],results.map(r=>[...r.stats.map(a=>a.total),r.stats[0].access]),ticks,c.h,'每个 token 优先选入的热门专家数上限');
  out+=plot('节点对流 P99（μs）',policies,results.map(r=>r.stats.map(a=>a.p99)),ticks,c.h,'热门专家数上限 · 各档独立取最近秩');
  out+=plot('相对 ECMP 的加速比（倍）',policies,results.map(r=>r.stats.map(a=>r.stats[0].total/a.total)),ticks,c.h,'热门专家数上限 · 1 倍为持平',3);
  return out;
}
let width=0;
function render(){
  const c={};
  for(const [k,,v,,f] of fields){
    const i=+$(k).value;c[k]=f?v[i]:i;
    if(f) {$(k).previousElementSibling.value=f(c[k]);$(k).setAttribute('aria-valuetext',f(c[k]));}
  }
  charts=[];width=$('view').clientWidth;
  const units = transferLab ? '1 KB = 1,024 B，1 MB = 1,024 KB，1 GB/s = 10⁹ B/s。' : '流量矩阵按 1 KB = 1,024 B 换算。';
  $('view').innerHTML='<small>'+units+'</small>'+(transferLab?transfer(c):routing(c));
  charts.forEach(init=>init());
}
function reset(){for(const [k,,v,d,f] of fields) $(k).value=f?v.indexOf(d):d;render();}
$('controls').oninput=render;$('reset').onclick=reset;reset();
new ResizeObserver(()=>{
  if(width!==$('view').clientWidth) render();
  if(window.frameElement) window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+4)+'px';
}).observe(document.body);
