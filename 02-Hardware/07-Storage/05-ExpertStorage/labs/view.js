'use strict';
const $=id=>document.getElementById(id), first=!!$('residency');
document.querySelector('h3').textContent=document.title=first?'集群权重分发与扩容':'专家部署与每步等待';
const colors=['#147a70','#3c68b3','#b46124','#8055a1','#007085'];
const fmt=(x,n=2)=>x.toFixed(n);
const sets={full:'节点全量',ep:'跨节点 EP',hot:'热点复制',off:'分层调入'};
const loaders={shared:'共享 + host',cache:'本地命中',gds:'远端 GDS',plain:'普通 P2P',p2p:'拓扑 P2P'};
const common={
 dtype:['权重格式','FP8',{BF16:'BF16',FP8:'FP8',INT4:'INT4'}],
 hbm:['单卡容量 GB',180,{80:'H100 · 80',141:'H200 · 141',180:'B200 · 180'}],
 storage:['存储池 GB/s',800,[100,200,400,800,1600,3200,6400,12800]],
 dpu:['存储入口 GB/s / 节点',40,[10,20,40,60,80]]
};
const batches=[1,4,8,16,32,64,128];
const fields=first?{
 model:['模型','moe',{dense:'50B Dense',moe:'500B-A40'}],cards:['初始 GPU 数',1024,sizes],
 growth:['新增节点 %',25,[12.5,25,50,100,200]],...common,
 core:['核心层净带宽 GB/s',25600,[400,800,1600,3200,6400,12800,25600,51200,102400,163840,327680]],
 busy:['节点计算网占用 %',0,[0,10,25,50,75,90,95]],
 out:['Scale-Out GB/s / 节点',160,[20,40,80,160,240,320]],
 up:['Scale-Up GB/s / 节点',400,[100,200,400,800,1600]],
 local:['本地源 GB/s / 节点',24,[8,16,24,48,96,192]],
 copy:['host → GPU GB/s / 节点',64,[16,32,64,128,256]]
}:{
 mode:['路由','zipf',{zipf:'Zipf · 指数 1',uniform:'独立均匀'}],
 nodes:['节点数',2,[2,4,8]],batch:['全组 token 数',32,batches],
 policy:['部署热力图','hot',sets],hot:['复制前几个专家',16,[8,16,32,64,128]],
 keep:['每层常驻数 · 分层',128,[0,32,64,96,128,160,192,224,256]],
 source:['分层数据源','DDR',{DDR:'host DDR',SSD:'本地 NVMe',HBF:'HBF · 假设',remote:'远端存储 · 直达'}],
 link:['本地调入 GB/s / 节点',48,[8,16,24,48,96,192,384,768]],
 ...common,out:['Scale-Out GB/s / 卡',32,[4,8,16,32,40]],
 up:['Scale-Up GB/s / 卡',200,[50,100,200,400,800]],
 us:['每次专家调用 μs',4,[1,2,4,8,16]],
 base:['固定基线 ms',20,[10,15,20,30,40]],goal:['TPOT 上限 ms',50,[25,40,50,75,100,200,500]]
};
let p={};
function controls(){
  $('controls').innerHTML=Object.entries(fields).map(([key,[label,init,v]])=>{
    p[key]=init;
    return '<label id="label-'+key+'">'+label+(Array.isArray(v)?
      '<span class="reading" id="v-'+key+'"></span><input id="'+key+'" type="range">':
      '<select id="'+key+'">'+Object.entries(v).map(([k,l])=>'<option value="'+k+'">'+l+'</option>').join('')+'</select>')+'</label>';
  }).join('');
  for(const [id,[,init,v,type]] of Object.entries(fields)){
    const el=$(id);
    if(Array.isArray(v)){
      el.min=type?1:0;el.max=type?v[1]:v.length-1;
      el.value=type?init:v.indexOf(init);
    }else el.value=init;
    el.oninput=()=>{
      p[id]=type?+el.value:Array.isArray(v)?v[+el.value]:typeof init==='number'?+el.value:el.value;
      if(id==='source' && p.source!=='remote'){p.link={DDR:48,SSD:8,HBF:384}[p.source];document.getElementById('link').value=fields.link[2].indexOf(p.link);}
      refresh();
    };
  }
  refresh();
}
const key=labels=>'<div class="key">'+labels.map((s,i)=>'<span style="--c:'+colors[i]+'">'+s+'</span>').join('')+'</div>';
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('')+'</div>';
function chart(xs,series,names,focus,unit,linear=false){
  const W=$('results').clientWidth,H=190,L=49,R=W-22,T=15,B=157;
  // Times span orders of magnitude, so use a common logarithmic axis.
  const lo=Math.log10(Math.max(.001,Math.min(...series.flat())))-.05;
  const hi=Math.log10(Math.max(.001,...series.flat()))+.05;
  const ymax=Math.max(1,...series.flat())*1.04;
  const y=v=>B-(linear?v/ymax:(Math.log10(v)-lo)/(hi-lo))*(B-T), x=i=>L+(R-L)*i/(xs.length-1);
  let s=(linear?'':'<small>纵轴采用对数刻度</small>')+key(names)+'<svg viewBox="0 0 '+W+' '+H+'">';
  for(let i=0;i<5;i++){
    const v=linear?ymax*i/4:10**(lo+(hi-lo)*i/4);
    s+='<path d="M'+L+' '+y(v)+'H'+R+'" stroke="#dbe5e6"/><text x="'+(L-5)+'" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toPrecision(3))+'</text>';
  }
  const every=Math.ceil(xs.length*35/(R-L));
  xs.forEach((v,i)=>{
    if(v===focus)s+='<path d="M'+x(i)+' '+T+'V'+B+'" stroke="#486771" stroke-dasharray="4 3"/>';
    if(i===xs.length-1 || (i%every===0 && i<=xs.length-1-every))
      s+='<text text-anchor="middle" x="'+x(i)+'" y="178">'+v+'</text>';
  });
  series.forEach((ys,j)=>{
    s+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2" points="'+ys.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';
  });
  const hint=i=>xs[i]+' → '+series.map((ys,j)=>names[j]+' '+fmt(ys[i])+' '+unit).join(' · ');
  xs.forEach((v,i)=>series.forEach((ys,j)=>{
    s+='<circle tabindex="0" aria-label="'+hint(i)+'" cx="'+x(i)+'" cy="'+y(ys[i])+'" r="'+(v===focus?4:3)+'" fill="'+colors[j]+'"/>';
  }));
  return s+'</svg><output>'+hint(xs.indexOf(focus))+'</output>';
}
const val=x=>x===0?'0':x<.01?x.toExponential(1):fmt(x);
function matrix(results,labels){
 const cell=(v,t)=>(first?val(v):v>=.01?fmt(v,3):val(v))+'<br><small>'+val(t)+'</small>';
 return '<div class="metrics"><b>方案</b><b>Storage</b><b>Scale-Out</b><b>Scale-Up</b><b>本地</b><b>合计时间</b>'+
 results.map((a,i)=>[labels[i],cell(a.sf,a.ts),cell(a.so,a.to),cell(a.su,a.tu),
 first?cell(a.k*((a.io?p.local*a.io:0)+a.dma*p.copy),a.io+a.dma):cell(a.local,a.tl),
 a.ok?val(a.t):'超容'].map(x=>'<span>'+x+'</span>').join('')).join('')+'</div>';
}
function coreView(w){
 const first=coreTraffic(w,true),last=coreTraffic(w,false);
 const strip=(s,z)=>'<div class="wave"><b>'+s+'</b>'+z.rounds.map(r=>
   '<span class="'+(r.cross?'core':'inside')+'">'+(r.cross||r.local)+'</span>').join('')+'</div>';
 return '<h4>16,384 卡 · 跨域复制先后顺序</h4>'+
   '<img src="../images/core-path.png" alt="八个计算域及其核心交换层" style="width:100%">'+
   '<small>每格是一轮发送的份数。蓝色穿过核心层，浅蓝色留在域内。两个方案各传 2,047 份，每份 '+fmt(w)+' GB。</small>'+
   strip('先跨域',first)+strip('后跨域',last)+
   stats([['先跨域 · 核心层',fmt(first.gb)+' GB'],['后跨域 · 核心层',fmt(last.gb)+' GB']])+
   '<small>按每次跨域传输计一次。上表已将这些字节计入 Scale-Out，不能再累加。两种顺序都用 11 轮。每轮同时受节点出口和跨域总带宽约束。</small>';
}
function loading(){
 $('map1k').hidden=p.cards===16384;
 const rows=methods.map(m=>distribution(p,m)), more=methods.map(m=>distribution(p,m,true));
 const a=rows[4],names=Object.values(loaders);
 let html=stats([['单份权重',fmt(a.w)+' GB'],['每卡分片',fmt(a.w/4)+' GB'],['节点数',p.cards/8+' → '+(p.cards/8+more[4].k)],['P2P 轮数',a.rounds+' → '+more[4].rounds]]);
 html+='<p>每节点 8 卡分成两组 TP4。P2P 首次由一组从存储读取，跨节点按对应 rank 传输，最后每节点经 NVSwitch 复制一份。扩容在各域内就近复用在线组，两种 P2P 此时同速。</p>';
 if(!a.ok)return html+'<p class="bad">超出单卡净容量 '+(p.hbm-10)+' GB。固定 TP4 无法部署，请改格式、模型或卡型。</p>';
 html+='<small>上行为集群合计 GB，下行为各段秒数。本地列累加源读取与 host 拷贝，流水重叠后总时间单列。本地命中假设已预置，远端 GDS 使用端到端带宽。</small>';
 for(const [title,results] of [['首次加载',rows],['本次扩容',more]])html+='<h4>'+title+'</h4>'+matrix(results,names);
 const net=p.out*(1-p.busy/100);
 html+='<h4>首次部署 · 核心层多等了多久</h4>'+stats([
  ['节点剩余 GB/s',fmt(net,1)],['普通 P2P 额外等待',fmt(rows[3].extra)+' s'],
  ['拓扑 P2P 额外等待',fmt(a.extra)+' s']]);
 html+='<small>每 256 个节点构成一域。普通 P2P 先填满源域，拓扑 P2P 先向其他域送种子。核心层净带宽已扣除背景流量，节点占用仅折减跨机发送速率。关键路径按轮取较慢一段。</small>';
 for(const exp of [false,true]){
   const lines=exp?['shared','cache','gds','p2p']:['shared','plain','p2p'];
   const series=lines.map(m=>sizes.map(cards=>distribution({...p,cards},m,exp).t));
   const labels=lines.map(m=>exp&&m==='p2p'?'域内 P2P':loaders[m]);
   html+='<h4>'+(exp?'扩容':'部署就绪')+'时间 s · 横轴为初始 GPU 数（倍增）</h4>'+chart(sizes,series,labels,p.cards,'s');
 }
 if(p.cards===16384)html+=coreView(a.w);
 else html+='<small>把初始 GPU 数拖到 16,384，可以展开核心层接线及逐轮转发量。</small>';
 return html+'<small>共享读取与 GDS 的存储流量相同。曲线重合时可聚焦任一圆点读取对应值。每卡预留 10 GB。带宽为独立假设，不随卡型改变。</small>';
}
const tones=['#f0f4f7','#2456a2','#009779','#d88b34'];
function online(){
 const seq=routes(p.mode,128);
 const scans=batches.map(b=>{
   const trace=seq.map(row=>row.slice(0,b));
   return policies.map(m=>expert(p,m,trace));
 });
 const rows=scans[batches.indexOf(p.batch)], names=Object.values(sets);
 const a=rows[policies.indexOf(p.policy)];
 let html=stats([['专家净空间 / 卡',fmt(a.capacity)+' GB'],['最满卡',fmt(a.peak)+' GB'],['本卡调用占比',fmt(100*a.self/(48*16*p.batch),1)+'%'],['跨节点占比',fmt(100*a.away/(48*16*p.batch),1)+'%']]);
 html+='<h4>'+sets[p.policy]+' · 每行一张卡，每 8 行一个节点</h4><canvas id="trace" width="256" height="'+a.map.length+'" aria-label="专家部署矩阵"></canvas><div class="axis"><span>E0</span><span>E64</span><span>E128</span><span>E192</span><span>E255</span></div>'+
 '<div class="key">'+['无','主分片','额外副本','下层'].map((s,i)=>'<span style="--c:'+tones[i]+'">'+s+'</span>').join('')+'</div>';
 html+='<label>查看专家 <input id="probe" type="range" min="0" max="255" value="37"></label><output id="owner"></output>';
 html+='<h4>每步流量 GB 与服务时间 ms</h4><small>上行为 48 层合计载荷，下行为瓶颈时间。本地只计调入。总时间另含基线与最忙卡计算。各行复用相同的 64 步路由。</small>'+matrix(rows,names);
 html+='<h4>专家常驻量、净空间占用率与计算时间</h4>'+rows.map((r,i)=>'<div class="cap"><b>'+names[i]+'</b><span>'+fmt(r.stored,1)+' GB · '+fmt(r.util,1)+'% · 计算 '+fmt(r.compute)+' ms</span><div><i style="width:'+Math.min(r.util,100)+'%;background:'+colors[i]+'"></i></div></div>').join('');
 html+='<small>每卡预留 10 GB。每节点另有一套非路由参数，平分给 8 卡。占用率按全组专家净空间计算，超容按最满卡判定。</small>';
 const allowed=policies.map((v,i)=>i).filter(i=>rows[i].ok);
 if(allowed.length)html+='<h4>TPOT ms · 横轴为全组 token 数（离散档位）</h4>'+chart(batches,allowed.map(i=>scans.map(r=>r[i].t)),allowed.map(i=>names[i]),p.batch,'ms');
 else html+='<p class="bad">全部方案超容，请降低常驻数或精度。</p>';
 html+='<h4>Batch 与专家工作集 · 横轴为全组 token 数</h4>'+
   stats([['平均每层专家数',fmt(a.active)],['48 层工作集',fmt(a.workingGB)+' GB'],['分层调入',fmt(rows[3].sf+rows[3].local)+' GB']])+
   chart(batches,[scans.map(r=>r[0].workingGB),scans.map(r=>r[3].sf+r[3].local)],['逻辑工作集','分层方案调入'],p.batch,'GB',true);
 html+='<small>工作集按每层不同专家去重，不重复计算副本。分层调入走'+(p.source==='remote'?'存储网络':'本地通路')+'。跨机和机内激活往返另见上表。</small>';
 if(allowed.length){
   html+='<h4>最忙卡调用数 / 全组每卡平均调用数 · 横轴为 token 数</h4>'+
    chart(batches,allowed.map(i=>scans.map(r=>r[i].skew)),allowed.map(i=>names[i]),p.batch,'倍',true);
   html+='<h4>达标输出 Goodput · '+p.goal+' ms · 横轴为 token 数</h4>'+
    chart(batches,allowed.map(i=>scans.map(r=>r[i].goodput)),allowed.map(i=>names[i]),p.batch,'token/s',true);
   html+=stats(allowed.map(i=>[names[i]+' · '+rows[i].passed+'/64 步',fmt(rows[i].goodput,1)+' token/s']));
   html+='<small>按每一步的输出间隔判定达标。超时步骤也占用时间。这里只计算 Decode 达标 token，不含排队与首 token 等待。</small>';
 }
 const remote=p.source==='remote', rates=remote?fields.dpu[2]:fields.link[2];
 html+='<h4>分层调入可行域 · '+p.source+' · 目标 '+p.goal+' ms</h4><small>按平均 TPOT 判定。行是每节点有效 GB/s，列是 token 数。格内为 TPOT 毫秒，绿为达标，橙为超时，框内为当前点。</small><div class="grid" style="grid-template-columns:1.2fr repeat(7,1fr)"><b>GB/s</b>'+batches.map(b=>'<b>'+b+'</b>').join('');
 for(const rate of rates){
   html+='<b>'+rate+'</b>';
   scans.forEach((r,i)=>{
     const q=r[3], cur=remote?p.dpu:p.link;
     const t=remote?expert({...p,dpu:rate},'off',seq.map(row=>row.slice(0,batches[i]))).t:q.t+q.tl*(cur/rate-1);
     html+='<span style="background:'+(q.ok?t<=p.goal?'#c4e8d9':'#fae2cb':'#eee')+';'+(p.batch===batches[i]&&rate===cur?'outline:2px solid #203d61':'')+'">'+(q.ok?Number(t.toPrecision(3)):'超容')+'</span>';
   });
 }
 $('results').innerHTML=html+'</div><small>静态部署，不跨步保留缺失专家。发送与返回各计一次。计算、派发、调入与返回串行估算，不含建副本时间。</small>';
 $('trace').style.height=(p.nodes*56)+'px';
 const g=$('trace').getContext('2d');
 a.map.forEach((row,r)=>row.forEach((v,c)=>{g.fillStyle=tones[v];g.fillRect(c,r,1,1);}));
 const probe=()=>{
   const e=+$('probe').value;
   $('owner').textContent='E'+e+'  ·  '+a.map.map((row,i)=>row[e]?'GPU '+i+' '+['','主','副本','下层'][row[e]]:'').filter(Boolean).join('，');
 };
 $('probe').oninput=probe;probe();
 $('trace').onpointermove=e=>{$('probe').value=Math.floor(e.offsetX*256/$('trace').clientWidth);probe();};
}
function refresh(){
 for(const id of Object.keys(fields))if($('v-'+id))$('v-'+id).textContent=p[id];
 if(first){$('results').innerHTML=loading();return;}
 $('label-link').hidden=p.source==='remote';
 $('label-storage').hidden=$('label-dpu').hidden=p.source!=='remote';
 online();
}
for(const type of ['focusin','mouseover'])$('results').addEventListener(type,e=>{
  if(e.target.matches('circle'))e.target.closest('svg').nextElementSibling.textContent=e.target.getAttribute('aria-label');
});
$('reset').onclick=controls;
controls();
let width=$('results').clientWidth;
new ResizeObserver(()=>{
  if(width!==$('results').clientWidth){width=$('results').clientWidth;refresh();}
  if(window.frameElement)window.frameElement.style.height=Math.ceil(document.querySelector('main').getBoundingClientRect().height+3)+'px';
}).observe(document.querySelector('main'));
