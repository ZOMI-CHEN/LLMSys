'use strict';
const main=document.querySelector('main'), cap=main.id==='capacity';
let closed=false,defaults,fields;
const $=s=>document.querySelector(s), panel=$('#controls'), result=$('#results');
const C=['#077e77','#446abd','#d08220','#9456a1','#bd5331','#8395a8'];
const fmt=(v,k=2)=>Number(v.toFixed(k)).toLocaleString('en-US',{maximumFractionDigits:k});
const gb=v=>fmt(v/KV.GB,3)+' GB';
const chips=list=>'<div class="chips">'+list.map(([a,b])=>'<div>'+a+'<strong>'+b+'</strong></div>').join('')+'</div>';
const legend=names=>'<div class="legend">'+names.map((s,i)=>'<span><i style="background:'+C[i]+'"></i>'+s+'</span>').join('')+'</div>';
const range=(start,end,step=1)=>Array.from({length:(end-start)/step+1},(_,i)=>start+i*step);
function setup(){
  defaults=cap?{...KV.cap,n:64,hbm:128,batch:64,target:20,resident:25,hit:75}:closed?KV.perf:Work.defaults;
  if(!cap)for(const id of ['open','closed'])$('#'+id).setAttribute('aria-pressed',String((id==='closed')===closed));
  fields=cap?[
  ['batch','活跃 Decode Batch',range(1,128)],['target','目标 TPOT',range(5,50),' ms'],
  ['model','层结构',Object.keys(KV.models),'',Object.values(KV.models).map(m=>m.name)],
  ['length','基础长度',KV.lengths,'K'],['tail','追加 token',range(0,63)],['n','保留会话总数',range(1,128)],
  ['share','共同前缀',range(0,100,1),'%'],['block','块大小',[4,8,16,32,64,128,256],' token'],
  ['hbm','HBM 预算',[16,32,64,96,128,192,256],' GB'],['host','host 预算',[32,64,128,256,512],' GB'],
  ['ssd','本地 SSD 预算',[0,128,256,512,1024],' GB'],['mirror','远端额外副本',[0,1],'',['无','完整镜像']],
  ['resident','主记录驻留比例',range(5,100,5),'%'],['hit','Top-k 记录命中率',range(0,100,5),'%'],
  ['buffer','host 暂存',[0,64,256,512,1024],' MB']
]:closed?[
  ['length','命中前缀',[8,16,32,64,128],'K'],['base','32K 重算',range(100,800,25),' ms'],
  ['fixed','共享池固定开销',range(0,100,5),' ms'],['bw','共享池总带宽',KV.rates,' GB/s'],
  ['n','闭环客户端',KV.clients],['lanes','Prefill 并行槽',[1,2,4,8,16]],
  ['think','平均思考时间',range(0,1000,50),' ms'],['slo','TTFT 上限',range(100,2000,50),' ms'],
  ['tpot','固定 TPOT',range(4,16),' ms']
]:[
  ['mode','集群前缀恢复',[0,1,2,3],'',Work.modes],
  ['ratio','压缩倍数',[1,1.5,2,3,4,6,8],'×'],['unpack','解码与重排',range(0,24),' ms'],
  ['shareIO','并行时加载占比',range(0,100,5),'%'],
  ['load','输入请求/s/GPU',Work.loads],['limit','Batch 上限',Work.batches],
  ['hbw','单卡有效 HBM',[500,750,1000,1500,2000,3000],' GB/s'],
  ['net','每单元共享链路',[16,32,48,64,96,128,192,256],' GB/s'],
  ['target','TPOT 上限',range(5,40),' ms'],['first','TTFT 上限',range(100,2000,50),' ms']
];
panel.innerHTML=fields.map(([key,label,values,unit,names])=>'<label>'+label+
  (names?'<select id="'+key+'">'+names.map((n,i)=>'<option value="'+i+'">'+n+'</option>').join('')+'</select>':
   '<span class="reading"></span><input type="range" id="'+key+'" min="0" max="'+(values.length-1)+'">')+'</label>').join('');
  reset();
}
function reset(){
  for(const [k,,vs] of fields) $('#'+k).value=vs.indexOf(defaults[k]);
  render();
}
function render(){
  const p={};
  for(const [k,,vs,u=''] of fields){
    const el=$('#'+k); p[k]=vs[el.value];
    if(el.type==='range'){
      el.previousElementSibling.textContent=p[k]+u;
      el.setAttribute('aria-valuetext',p[k]+u);
    }
  }
  if(cap) $('#hit').disabled=p.model==='dense'||p.resident===100||(p.length*1024+p.tail<=2048);
  if(cap) capacity(p); else if(closed)restore(p); else openLoop(p);
}
function plots(ids){
  return '<div class="plots">'+ids.map(([id,t])=>'<section><h4>'+t+'</h4><figure id="'+id+'"></figure></section>').join('')+'</div>';
}
// Quantitative axes except for the explicitly labelled context-length steps.
function plot(id,xs,series,focus,unit,xlabel,mode='linear',boundary=null) {
  const target=$('#'+id), W=Math.max(252,target.clientWidth), left=46,right=W-16,base=195,top=24;
  const log=mode==='log', area=mode==='area', category=mode==='steps';
  const tx=x=>id==='delay'?Math.log2(x):category?xs.indexOf(x):x;
  const X=x=>left+(right-left)*(tx(x)-tx(xs[0]))/(tx(xs.at(-1))-tx(xs[0]));
  const values=series.flatMap(s=>s[1]);
  const max=area?Math.max(...xs.map((_,i)=>series.reduce((a,s)=>a+s[1][i],0))):Math.max(...values);
  const low=log?Math.floor(Math.log10(Math.min(...values))):0, high=log?Math.max(low+1,Math.ceil(Math.log10(max))):Math.max(0.01,max*1.05);
  const Y=y=>base-(base-top)*((log?Math.log10(y):y)-low)/(high-low);
  const text=(x,y,s,a='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+s+'</text>';
  const line=(x,y,a,b,c='#dbe4eb')=>'<path d="M'+x+' '+y+' L'+a+' '+b+'" stroke="'+c+'"/>';
  let g='<svg viewBox="0 0 '+W+' 242" role="group" aria-label="'+xlabel+' / '+unit+'">';
  const steps=log?high-low:4;
  for(let i=0;i<=steps;i++){
    const v=log?10**(low+i):high*i/steps,y=Y(v);
    g+=line(left,y,right,y)+text(left-6,y+4,v>=1000?fmt(v/1000,1)+'k':fmt(v,v<5?2:1),'end');
  }
  g+=text((left+right)/2,235,xlabel)+text(left-5,9,unit,'end');
  let last=-100;
  xs.forEach((x,i)=>{
    if(id==='delay'&&!Number.isInteger(Math.log2(x)))return;
    if(['sessions','tiers','batchSize','perToken','sharePlot'].includes(id)){if(i!==0&&x%(W<400?32:16)!==0)return}
    if(i===xs.length-1||(X(x)-last>30&&right-X(x)>27)){
      g+=text(X(x),214,x); last=X(x);
    }
  });
  let prev=xs.map(()=>0);
  series.forEach(([label,ys],j)=>{
    const points=v=>v.map((y,i)=>X(xs[i])+','+Y(y));
    if(area){
      const sum=ys.map((v,i)=>prev[i]+v);
      g+='<polygon points="'+points(sum).concat(points(prev).reverse()).join(' ')+'" fill="'+C[j]+'" opacity=".8"/>';
      prev=sum;
    }else{
      g+='<polyline points="'+points(ys).join(' ')+'" fill="none" stroke="'+C[j]+'" stroke-width="2"/>';
      if(xs.length<20)g+=ys.map((v,i)=>'<circle cx="'+X(xs[i])+'" cy="'+Y(v)+'" r="2.7" fill="'+C[j]+'"/>').join('');
    }
  });
  if(boundary>=xs[0]&&boundary<=xs.at(-1))g+='<g stroke-dasharray="4 4">'+line(X(boundary),top,X(boundary),base,'#182942')+'</g>';
  g+=line(X(focus),top,X(focus),base,'#728aa3');
  const read=i=>fmt(xs[i],2)+' → '+series.map(([n,v])=>n+' '+fmt(v[i],3)).join(' · ')+' '+unit;
  xs.forEach((x,i)=>{
    const a=i?(X(x)+X(xs[i-1]))/2:left,b=i===xs.length-1?right:(X(x)+X(xs[i+1]))/2;
    g+='<rect x="'+a+'" y="'+top+'" width="'+(b-a)+'" height="'+(base-top)+'" fill="transparent" tabindex="0" aria-label="'+read(i)+'"/>';
  });
  target.innerHTML=g+'</svg>'+legend(series.map(s=>s[0]))+'<output>'+read(xs.indexOf(focus))+'</output>';
  target.querySelectorAll('rect').forEach((el,i)=>el.onpointerenter=el.onfocus=()=>target.querySelector('output').textContent=read(i));
}
function capacity(p){
  const a=KV.capacity(p), m=KV.models[p.model], dense=p.model==='dense', s=p.length*1024+p.tail;
  const count=dense?64:48, indexed=i=>p.model==='full'||(dense?i%4!==0:i%4===1);
  const seg=[a.unique,a.holes,a.replica,a.buffer], names=['唯一状态','页内空洞','远端副本','暂存'];
  const stack=v=>'<div class="track">'+v.map((x,i)=>'<i style="width:'+100*x/Math.max(a.logical,a.cluster)+'%;background:'+C[i]+'"></i>').join('')+'</div>';
  const current=Object.keys(KV.models).map(model=>KV.capacity({...p,model}));
  const parts=[m.main*s,m.index*s,m.state,m.conv];
  const act=KV.capacity({...p,n:p.batch});
  const resident=act.allocated>p.hbm*KV.GB?
    '该 Batch 需 '+gb(act.allocated)+'，超过 HBM 预算。分层图只表示可保存的状态，当前配置无法让整个 Batch 驻留。':
    '分层图优先放置活跃 Batch，暂停会话按 HBM、host、SSD、共享池顺序放置。';
  result.innerHTML='<h4>'+m.name+' · '+s+' token / 会话</h4><div class="layers">'+
    range(1,count).map(i=>'<i style="background:'+C[indexed(i)?0:1]+'"></i>').join('')+'</div>'+
    legend(dense?['48 GDN · 196.5 MB / 会话','16 GQA · 64 KB / token']:['DSA + 独立索引','仅复用位置的 DSA'])+
    '<p>每层一格。主历史 '+m.main/1024+' KB / token，索引 '+m.index/1024+' KB / token。可共享 '+a.common+' 个完整块。</p>'+
    '<div id="traffic"></div><div id="residency"></div><h4>全部保留会话 · 原始布局，含暂停请求</h4>'+
    chips([['Dense 逻辑量',gb(current[0].logical)],['MoE 逻辑量',gb(current[1].logical)],['当前集群占用',gb(a.cluster)],['HBM 全活跃上限',isFinite(a.activeLimit)?a.activeLimit+' 条':'仅共享块']])+
    '<h4>一条会话的状态构成</h4><div class="track">'+parts.map((x,i)=>'<i style="width:'+100*x/(a.logical/p.n)+'%;background:'+C[i]+'"></i>').join('')+'</div>'+
    legend(['主历史','索引键','递归矩阵','卷积'].map((n,i)=>n+' '+fmt(parts[i]/KV.MB,3)+' MB'))+
    '<h4>逻辑需求与物理分配 · 同一标尺</h4>逻辑 '+gb(a.logical)+'，其中共享可省 '+gb(a.saved)+
    stack([a.unique,0,0,0,a.saved])+'物理 '+gb(a.cluster)+stack(seg)+
    legend(names.map((n,i)=>n+' '+fmt(seg[i]/KV.MB,2)+' MB').concat('共享节省'))+
    plots([['lengths','历史长度与逻辑量'],['sessions','并发与 HBM 预算'],['tiers','从活跃会话到暂停会话']])+
    '<p>'+resident+'按字节近似，忽略层间边界处的整块约束，镜像与暂存计入对应层。</p>';
  traffic(p,s,act);
  showResidency(p,s);
  const keys=['dense','moe','full'];
  plot('lengths',KV.lengths,keys.map(model=>[KV.models[model].name,KV.lengths.map(length=>KV.capacity({...p,length,model}).logical/KV.GB)]),p.length,'GB','基础长度（K，等距档位）','steps');
  const ns=range(1,128), rows=ns.map(n=>KV.capacity({...p,n}));
  plot('sessions',ns,[['逻辑',rows.map(r=>r.logical/KV.GB)],['分配',rows.map(r=>r.allocated/KV.GB)],['预算',ns.map(()=>p.hbm)]],p.n,'GB','并发会话数');
  plot('tiers',ns,['device','host','disk','pool'].map((key,i)=>[['HBM','host','SSD','共享池'][i],rows.map(r=>r[key]/KV.GB)]),p.n,'GB','保留会话数','area');
}
function restore(p){
  const v=KV.cost(p), rows=KV.sweep(p), row=rows.find(r=>r.n===p.n), current=row.results[4];
  const paths=['输入 token → Prefill → HBM','本地块表 → HBM','host DRAM → DMA → HBM',
    'NVMe → 控制器 → 设备入口 → HBM','共享池 → 存储控制器 → 网络 → 设备入口 → HBM'];
  result.innerHTML='<p>500B-A40 · 隔离回填路径，固定 TPOT。此处的客户端数不代表 Decode Batch。</p><div class="flow"><span>共享池 · '+gb(v.bytes)+'</span>→<span>排队均值 '+fmt(current.meanWait)+' ms</span>→<span>传输 '+fmt(v.restore-p.fixed)+' ms</span>→<b>HBM</b></div>'+
    chips([['无排队临界带宽',isFinite(v.threshold)?fmt(v.threshold)+' GB/s':'无解'],['回填 / 重算（ms）',fmt(v.restore)+' / '+fmt(v.pre)],['共享池 P99',fmt(current.p99)+' ms'],['达标请求',current.good+' / 2048']])+
    '<h4>'+p.n+' 个客户端 · TTFT 与达标速率</h4><table><tr><th>路径</th><th>P50 ms</th><th>P99 ms</th><th>达标数</th><th>请求/s¹</th></tr>'+
    row.results.map((r,i)=>'<tr><td><button type="button" class="route">'+KV.routes[i]+'</button></td><td>'+fmt(r.p50)+'</td><td>'+fmt(r.p99)+'</td><td>'+r.good+'</td><td>'+fmt(r.goodput)+'</td></tr>').join('')+'</table>'+
    '<output id="routeInfo"></output><small>¹ Goodput 只计 TTFT 达标且 TPOT ≤ 10 ms 的完成请求。每个路径独立运行。</small>'+
    plots([['delay','无排队耗时 · 双对数轴'],['p50','P50 TTFT · 对数纵轴'],['p99','P99 TTFT · 对数纵轴']])+
    '<h4>Goodput 差值（共享池 − 重算，达标请求/s）</h4><p>纵轴为客户端数，横轴为共享池 GB/s，均按档位排列。绿色表示增加，橙色表示减少，深色竖线标出每行首个 P50 优于重算的档位。</p><div class="heat"></div><output id="cell"></output>';
  const buttons=result.querySelectorAll('.route');
  function routeInfo(i){
    const r=row.results[i];
    buttons.forEach((button,j)=>button.setAttribute('aria-pressed',String(i===j)));
    $('#routeInfo').textContent=paths[i]+' · 平均排队 '+fmt(r.meanWait)+' ms · 总完成 '+fmt(r.throughput)+' 请求/s';
  }
  buttons.forEach((button,i)=>button.onclick=()=>routeInfo(i));
  routeInfo(4);
  const xs=Array.from(new Set([...KV.rates,...range(0,60).map(i=>2**(1+i/10))])).sort((a,b)=>a-b);
  plot('delay',xs,[['共享池',xs.map(bw=>KV.cost({...p,bw}).restore)],['重算',xs.map(()=>v.pre)]],p.bw,'ms','带宽（GB/s），虚线为临界值','log',v.threshold);
  for(const q of ['p50','p99']) plot(q,KV.clients,KV.routes.map((n,i)=>[n,rows.map(r=>r.results[i][q])]),p.n,'ms','闭环客户端数','log');
  const heat=$('.heat'),max=Math.max(1,...rows.flatMap(r=>r.cells.map(c=>Math.abs(c.delta))));
  for(const r of rows.slice().reverse()){
    const label=document.createElement('span');label.textContent=r.n;heat.append(label);
    r.cells.forEach((c,i)=>{
      const b=document.createElement('button'),bw=KV.rates[i];
      b.style.background='rgba('+(c.delta<0?'221,130,63':'47,166,135')+','+(.07+.69*Math.sqrt(Math.abs(c.delta)/max))+')';
      if(i===r.cells.findIndex(v=>v.faster))b.classList.add('cross');
      b.textContent=fmt(c.delta,1);
      const base=r.results[0].goodput;
      const pct=base>0?fmt(100*c.delta/base,1)+'%':'基线为零';
      const message=r.n+' 客户端 · '+bw+' GB/s · 增减 '+fmt(c.delta,3)+' 请求/s（'+pct+'） · P50 '+(c.faster?'低于':'不低于')+'重算';
      b.setAttribute('aria-label',message);
      b.onfocus=b.onpointerenter=()=>$('#cell').textContent=message;
      b.onclick=()=>{$('#bw').value=i;$('#n').value=KV.clients.indexOf(r.n);render();$('.selected').focus({preventScroll:true})};
      heat.append(b);
      if(r.n===p.n&&bw===p.bw){b.classList.add('selected');b.onfocus()}
    });
  }
  for(const x of ['',...KV.rates]){const t=document.createElement('span');t.textContent=x;heat.append(t)}
}
panel.oninput=e=>{
  if(cap && +$('#batch').value>+$('#n').value){
    if(e.target.id==='batch')$('#n').value=$('#batch').value;
    else $('#batch').value=$('#n').value;
  }
  render();
};
if(!cap){
  $('#closed').onclick=()=>{closed=true;setup()};
  $('#open').onclick=()=>{closed=false;setup()};
}
$('#reset').onclick=reset;
let width=0;
new ResizeObserver(()=>{
  if(width!==main.clientWidth){width=main.clientWidth;render()}
  if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+3)+'px';
}).observe(main);
setup();
function traffic(p,s,act){
  const calc=(b,model=p.model,t=s)=>Work.batch(model,b,t,p.target);
  const d=calc(p.batch), total=d.weights+d.read+d.write;
  const fractions=[d.weights,d.history,d.read-d.history,d.write].map(v=>100*v/total);
  const bs=range(1,128), ticks=[1,4,8,16,32,64,128];
  $('#traffic').innerHTML='<h4>活跃 Decode Batch · '+p.batch+' 条</h4>'+
    chips([['Dense 逻辑状态',gb(calc(p.batch,'dense').state)],['MoE 逻辑状态',gb(calc(p.batch,'moe').state)],
      ['选定模型每轮状态读',gb(d.read)],['状态读带宽需求',fmt(d.rate)+' GB/s']])+
    '<p>活跃分配 '+gb(act.allocated)+'，扣除共享整块，含尾洞。'+(act.allocated>p.hbm*KV.GB?'超出 HBM 预算，下方按需求计算。':'可驻留。')+'</p>'+
    '<h4>理想 HBM 读写构成 · 每轮 '+gb(total)+'</h4><div class="track">'+fractions.map((x,i)=>'<i style="width:'+x+'%;background:'+C[i]+'"></i>').join('')+'</div>'+
    legend(['权重读','历史读（含索引）','递归与卷积读','状态写'].map((n,i)=>n+' '+fmt(fractions[i],3)+'%'))+
    '<p>每轮读权重 '+gb(d.weights)+'，状态写入 '+gb(d.write)+'。'+(p.model==='dense'?'权重按批内一次读取。':'均匀独立路由下，每层预计触及 '+fmt(d.experts,1)+' 个路由专家。')+'</p>'+
    plots([['batchSize','Batch 与活跃逻辑状态'],['perToken','每输出 token 读量 · 对数纵轴'],['sharePlot','带宽占比 · 读写合计 100%']])+
    '<h4>活跃逻辑容量（GB） · 纵轴为上下文长度，横轴为 Batch</h4><div class="matrix"></div><output id="matrixValue"></output>';
  plot('batchSize',bs,['dense','moe','full'].map(m=>[KV.models[m].name,bs.map(b=>calc(b,m).state/KV.GB)]),p.batch,'GB','Decode Batch');
  plot('perToken',bs,[['权重','weights'],['历史','history'],['状态合计','read']].slice(0,p.model==='dense'?3:2).map(([n,k])=>[n,bs.map(b=>calc(b)[k]/b/KV.GB)]),p.batch,'GB','Decode Batch','log');
  plot('sharePlot',bs,['权重读','历史读','固定状态读','状态写'].map((n,i)=>[n,bs.map(b=>{
    const r=calc(b);return 100*[r.weights,r.history,r.read-r.history,r.write][i]/(r.weights+r.read+r.write);
  })]),p.batch,'%','Decode Batch','area');
  const grid=$('.matrix');
  for(const len of KV.lengths.slice().reverse()){
    const label=document.createElement('span');label.textContent=len+'K';grid.append(label);
    for(const b of ticks){
      const value=calc(b,p.model,len*1024+p.tail).state/KV.GB;
      const btn=document.createElement('button');
      btn.style.background='rgba(20,136,125,'+(.06+.68*Math.min(1,Math.log2(1+value)/12))+')';
      btn.textContent=fmt(value,value<10?2:value<100?1:0);
      const msg=len+'K + '+p.tail+' · B='+b+' · '+fmt(value,4)+' GB';
      btn.setAttribute('aria-label',msg);
      btn.onfocus=btn.onpointerenter=()=>$('#matrixValue').textContent=msg;
      btn.onclick=()=>{
        $('#batch').value=b-1;$('#length').value=KV.lengths.indexOf(len);
        $('#n').value=Math.max(b-1,+$('#n').value);render();$('.matrix .chosen').focus({preventScroll:true});
      };
      if(len===p.length&&b===p.batch){btn.className='chosen';btn.onfocus()}
      grid.append(btn);
    }
  }
  for(const b of ['',...ticks]){const t=document.createElement('span');t.textContent=b;grid.append(t)}
}
function openLoop(p) {
  const rows=Work.sweep(p), systems=Work.configs, bs=Work.batches, loads=Work.loads;
  const selected=rows.map(a=>a[loads.indexOf(p.load)]);
  const table=(headers,keys)=>'<table><thead><tr><th>系统</th>'+headers.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+
    selected.map((r,i)=>'<tr><td>'+systems[i].name+'</td>'+keys.map(k=>'<td>'+fmt(r[k])+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
  result.innerHTML='<p>7B GQA 教学负载 · 7K 命中 + 1K 新输入 · 128 个输出。每个系统按相同的每卡到达率独立运行。</p>'+
    '<div class="flow"><span>单卡 · HBM</span><span>4 卡 · host → TP4</span><span>64 单元 × (1P + 3D) · TP4</span></div>'+
    '<h4>开环工作点 · Batch 为各组实际每轮参与的序列数</h4>'+
    table(['到达/s','上限','平均 B','最大 B','单元达标/640'],['offered','limit','mean','maxB','good'])+
    '<h4>达标吞吐 · 含 Prefill 卡</h4>'+
    table(['GPU','达标请求/s','请求/s/卡','token/s/卡'],['gpus','gp','per','tokens'])+
    '<h4>时延分位数（ms）</h4>'+table(['P99 TTFT','P99 TPOT'],['p99','tail'])+
    '<div id="routes"></div>'+
    '<p>下两图固定 8K 历史，单独扫描执行组的 Decode 服务能力，不含排队和 Prefill。竖线是所选 Batch 上限。节点与集群的 TP4 组使用相同内核。</p>'+
    plots([['speed','Batch 与输出吞吐'],['latency','Batch 与 TPOT']])+
    '<p>以下曲线让请求按固定速率到达，按轮加入和退出 Batch。横轴包含所有计算卡。过载点包含积压请求及排空时间。</p>'+
    plots([['ttft','输入负载与 P99 TTFT · 对数纵轴'],['good','输入负载与 Goodput/GPU'],['useful','有效输出 token/s/GPU']]);
  showRoutes(p);
  for(const id of ['speed','latency']){
    const series=[1,4].map(tp=>[tp===1?'单卡执行组':'TP4 执行组',bs.map(b=>{
      const ms=Work.step(tp,b,p);return id==='speed'?1000*b/ms:ms;
    })]);
    if(id==='latency')series.push(['TPOT 目标',bs.map(()=>p.target)]);
    plot(id,bs,series,p.limit,id==='speed'?'token/s':'ms','活跃 Decode Batch','steps');
  }
  for(const [id,k,unit] of [['ttft','p99','ms'],['good','per','请求/s'],['useful','tokens','token/s']]){
    plot(id,loads,systems.map((c,i)=>[c.name,rows[i].map(r=>r[k])]),p.load,unit,'输入请求/s/GPU',id==='ttft'?'log':'linear');
  }
}

function showResidency(p,s){
  const dense=p.model==='dense', rows=Work.residency(p.model,p.batch,s,p.resident,p.hit);
  const r=rows[2], names=['BF16 全驻留','8 bit 全驻留',dense?'分段读取':'Top-k 按需'];
  const time=r.h2d/48e6;
  const description=dense?'GQA 每轮读取全部历史，未驻留记录分段流入。':
    '索引常驻。Top-k 选中 '+r.selected+' 条，至少保留一轮所选的槽数。命中率独立设定，全部驻留时按 100% 计。';
  $('#residency').innerHTML='<h4>活跃状态的驻留与搬运 · 独立对照</h4>'+
    '<p>只改变主记录，按独立序列计，不扣共享、不计页内空洞。8 bit 按理想载荷计算。'+description+'</p>'+
    '<div class="scroll"><table><thead><tr><th>主记录</th><th>HBM<br>GB</th><th>host<br>GB</th><th>每轮 H2D<br>MB</th><th>每轮 D2H<br>MB</th></tr></thead><tbody>'+
    rows.map((v,i)=>'<tr><td>'+names[i]+'</td>'+['hbm','host','h2d','d2h'].map((k,j)=>'<td>'+fmt(v[k]/(j<2?KV.GB:KV.MB),3)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'+
    '<p>第三行每层每序列驻留 '+r.slots+' / '+s+' 条主记录，host 另保留完整主历史。'+
    '以 48 GB/s 读回缺失记录需 '+fmt(time,3)+' ms，目标为 '+p.target+' ms。'+
    (time>p.target?'仅回读就超过了单轮预算。':'尚需计入计算、写回和链路竞争。')+
    (r.hbm>p.hbm*KV.GB?' 该工作集也超出 HBM 预算。':'')+'</p>'+
    plots([['footprint','主记录驻留比例与 HBM 用量'],['misses',dense?'驻留比例与每轮传入量':'命中率与每轮传入量']]);
  const ratios=range(5,100,5);
  plot('footprint',ratios,rows.map((_,i)=>[names[i],ratios.map(x=>Work.residency(p.model,p.batch,s,x,p.hit)[i].hbm/KV.GB)]),p.resident,'GB','驻留比例（%）');
  const xs=dense?ratios:range(0,100,5);
  plot('misses',xs,[[names[2],xs.map(x=>Work.residency(p.model,p.batch,s,dense?x:p.resident,dense?p.hit:x)[2].h2d/KV.MB)]],
    dense?p.resident:p.hit,'MB',dense?'驻留比例（%）':'Top-k 命中率（%）');
}
function showRoutes(p){
  const rows=Work.compare(p);
  $('#routes').innerHTML='<h4>集群 · 相同到达序列下的四种恢复路径</h4>'+
    '<p>当前曲线采用「'+Work.modes[p.mode]+'」。每次只改变 7K 前缀的恢复方式。后续仍预填充 1K，向 Decode 交接 1 GB。前缀列仅计读取字节。</p>'+
    '<div class="scroll"><table><thead><tr><th>恢复方式</th><th>前缀<br>MB</th><th>P99 TTFT<br>ms</th><th>P99 TPOT<br>ms</th><th>达标请求/s<br>全系统</th></tr></thead><tbody>'+
    rows.map((r,i)=>'<tr><td><button class="route" aria-pressed="'+(i===p.mode)+'">'+Work.modes[i]+'</button></td>'+
      [r.bytes/KV.MB,r.p99,r.tail,r.gp].map(x=>'<td>'+fmt(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>'+
    '<p>并行路径不排队时，加载需 '+fmt(rows[3].transfer)+' ms，重算需 '+fmt(rows[3].replay)+' ms，等待两者就绪共需 '+fmt(rows[3].critical)+' ms。压缩和并行参数分别作用于对应行。点击行名可切换曲线。</p>';
  document.querySelectorAll('#routes button').forEach((btn,i)=>btn.onclick=()=>{
    $('#mode').value=i;render();$('#routes [aria-pressed=true]').focus({preventScroll:true});
  });
}
