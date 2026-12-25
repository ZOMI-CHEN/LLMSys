'use strict';
const $=id=>document.getElementById(id), second=!!$('traffic'), initial=second?mix:base;
const colors=['#2365a0','#12786b','#b14f17','#7752a1'];
const seq=(n,step,start=0)=>Array.from({length:n},(_,i)=>i*step+start);
const fields=second?[
  ['work','通信阶段',traffic],['fab','观察拓扑',fabrics],['r','两种 Clos 的下行∶上行',[1,2,4],' ∶ 1'],
  ['inj','每个 NIC 的发送限速',seq(20,5,5),'%'],['skew','集中到槽位 0 的比例',seq(21,5),'%'],
  ['rotate','轮转至下一槽位的字节',seq(21,5),'%'],['local','域内每卡剩余单向带宽',[10,20,30,45,60,90,120,150,200,300,450],' GB/s'],
  ['len','每请求上下文',[1024,2048,4096,8192,16384,32768,65536,131072],' token'],['burst','每对节点同时到达',[1,2,3,4,5,6,7,8,12,16],' 个请求']
]:[
  ['n','计算端点数',sizes,''],['k','交换机 Radix',[32,64,128],' 口'],['rate','交换网端口线速',[400,800],' Gb/s'],
  ['t','观察拓扑',topology],['r','Leaf 下行∶上行',[1,2,4],' ∶ 1'],['dim','近邻网络维数',[2,3],' 维'],
  ['chipRate','芯片近邻口线速',[100,200,400,800],' Gb/s'],
  ['group','Dragonfly 每组路由器',[4,8,16,32],' 台'],
  ['groupRate','路由器端口线速',[100,200,400,800],' Gb/s'],
  ['eff','载荷效率',seq(11,5,50),'%']
];
const num=(v,d=2)=>v.toLocaleString('en-US',{maximumFractionDigits:d});
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<span>'+k+'<b>'+v+'</b></span>').join('')+'</div>';
const fit=s=>s>0&&s<1?num(s,3):s>=1e6?num(s/1e6,1)+'M':s>=1000?num(s/1000,s<1e5?1:0)+'k':num(s,1);
const span=(s,c)=>'<span style="color:'+c+'">'+s+'</span>';
function chart(title,x,lines,focus,log=false){
  // Equal spacing denotes discrete settings. Null samples are infeasible.
  const W=330,H=166,x0=42,y0=14,w=273,h=121;
  const X=i=>x0+w*i/Math.max(1,x.length-1);
  const data=lines.flatMap(l=>l[1]).filter(Number.isFinite);
  const peak=Math.max(.001,...data);
  const lo=log?Math.floor(Math.log2(Math.min(...data))):0;
  const hi=log?Math.max(lo+1,Math.ceil(Math.log2(peak))):peak;
  const Y=v=>y0+h-((log?Math.log2(v):v)-lo)/(hi-lo)*h;
  const txt=(a,b,t,align='middle')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+align+'">'+t+'</text>';
  let svg='',legend='';
  for(let i of [0,0.5,1]){
    const mark=log?2**Math.round(lo+(hi-lo)*i):peak*i,y=Y(mark);
    svg+='<path stroke="#d8e3e7" d="M42 '+y+'h273"/>'+txt(38,y+4,fit(mark),'end');
  }
  const tick=Math.ceil((x.length-1)/4);
  x.forEach((v,i)=>{
    if(v===focus) svg+='<path stroke="#869eaa" stroke-dasharray="4 3" d="M'+X(i)+' 10v129"/>';
    if(i===x.length-1 || (i%tick===0 && x.length-1-i>=tick*.7))svg+=txt(X(i),154,fit(v));
  });
  const desc=i=>num(x[i])+' → '+lines.map(([l,v])=>l+' '+(v[i]==null?'超限':num(v[i],4))).join(' · ');
  lines.forEach(([l,v],k)=>{
    const col=colors[k];
    legend+=span('● '+l,col);
    let path='',dots='';
    v.forEach((y,i)=>{
      if(y==null)return;
      path+=(i && v[i-1]!=null?'L':'M')+X(i)+' '+Y(y);
      dots+='<circle tabindex="0" aria-label="'+desc(i)+'" cx="'+X(i)+'" cy="'+Y(y)+'" r="'+(x[i]===focus?4.6:2.6)+'" fill="'+col+'"/>';
    });
    svg+='<path fill="none" stroke="'+col+'" stroke-width="2" d="'+path+'"/>'+dots;
  });
  return '<figure><figcaption>'+title+'</figcaption><div class="leg">'+legend+'</div><svg viewBox="0 0 '+W+' '+H+'">'+svg+'</svg><output>'+desc(Math.max(0,x.indexOf(focus)))+'</output></figure>';
}
function networkView(p,v){
  const {tier,leaf,spine,core,ls,sc,u,d,shape,a,p:hosts,g}=v;
  let title,imageName,summary,detail='';
  if(tier<=3){
    title=tier+' 层 · '+num(leaf)+' Leaf'+(spine?' / '+num(spine)+' Spine':'')+
      (core?' / '+num(core)+' Core · '+v.pods+' Pod':'');
    imageName='tier-'+tier;
    summary='端点接入 '+num(p.n)+' 条，Leaf–Spine '+num(ls)+' 条，Spine–Core '+num(sc)+' 条。';
    const down=tier===1?p.n:d,up=tier===1?0:u;
    const line=Array.from({length:p.k},(_,i)=>'<i style="background:'+
      (i<down?colors[1]:i<down+up?colors[0]:'#d6dfe5')+'"></i>').join('');
    detail='<h4>首台 Leaf 的端口预算</h4><div class="ports">'+line+'</div>'+
      '<small>'+span('■ 下行预算 '+down,colors[1])+'　'+span('■ 上行 '+up,colors[0])+
      '　□ 预留 '+(p.k-down-up)+'。末台实际接入 '+((p.n-1)%down+1)+' 个端点。</small>'+
      '<p>本层级最多 '+num(v.max)+' 个端点。全网两端各用独立光模块需 '+num(v.links*2)+' 只，含 NIC 端。'+
      (tier===1?'':('满配 Leaf 外发占比不超过 '+num(100/p.r)+'% 时总上行够用，全外发时每端点可分 '+num(v.remote)+' GB/s。'))+'</p>';
  }else if(tier<=5){
    const wrap=tier===5;
    title=p.dim+'D '+topology[tier]+' · '+shape.join(' × ');
    imageName='neighbors-'+p.dim+'-'+Number(wrap)+'-'+(shape[0]>4?'wide':'small');
    summary='每维的链路总数为 '+shape.map(s=>num(wrap?p.n:p.n-p.n/s)).join(' / ')+
      '。沿最长维度平分，截断 '+num(v.cut)+' 条链路。';
    detail='<p>每颗芯片最多使用 '+v.radix+' 个近邻口。'+(wrap?'首尾相接，所有近邻口均占用。':
      '边界留下 '+num(p.n*v.radix-v.ports)+' 个端口。')+'不另计外部交换机或重构器件。</p>';
  }else{
    title='Dragonfly · '+g+' 组 × '+a+' 台路由器 × '+hosts+' 个端点';
    imageName='groups-'+(g===2?2:g<=8?4:8);
    summary='接入 '+num(p.n)+' 条，组内 '+num(v.local)+' 条，组间 '+num(v.global)+' 条。';
    detail='<p>每台路由器 '+v.radix+' 口，端点 '+hosts+'，组内 '+(a-1)+'，全局最多 '+v.h+
      '。当前每台最多接 '+Math.ceil((g-1)/a)+' 条全局线，每对组之间一条。只增加组数时也会增加每组的全局线。</p>';
  }
  return '<h4>'+title+'</h4><img src="../images/'+imageName+'.png" alt="'+title+' 的局部接线">'+
    '<small>结构示意，省略重复单元。'+summary+'</small>'+detail+
    stats([[v.kind,num(v.devices)],['物理链路',num(v.links)],['占用端口',num(v.ports)],
      ['平均跳 / 直径',num(v.avgLinks)+' / '+v.diameter],['单向二分',num(v.cutTb,3)+' Tb/s']])+
    '<p class="note">每条链路单向 '+v.speed+' Gb/s。二分切面有 '+num(v.cut)+
    ' 条链路，按 '+p.eff+'% 载荷效率，共 '+num(v.cutTb*125*p.eff/100)+' GB/s。平摊到发送侧每端点 '+num(v.cutTb*250*p.eff/100/p.n,4)+' GB/s。该值是切面预算，未计注入限制、流量偏斜或选路冲突。</p>';
}
function scalePage(p){
  const focus=physical(p);
  const ts=[p.t<=3?p.t:0,4,5,6];
  const names=['Clos','Star','Leaf-Spine','Fat-Tree','Mesh','Torus','Dragonfly'];
  const family=ts.map(t=>({name:names[t],t,points:sizes.map(n=>physical({...p,n,t}))}));
  const row=(title,fn)=>'<tr><td>'+title+'</td>'+family.map(({t,points})=>{
    const v=points[sizes.indexOf(p.n)];
    return '<td class="'+(t===p.t?'chosen':'')+'">'+(v.ok?fn(v):'—')+'</td>';
  }).join('')+'</tr>';
  let out=focus.ok?networkView(p,focus):'<p class="warn">规模超限或不满足形状约束。'+focus.reason+'。</p>';
  out+='<h4>'+num(p.n)+' 个端点 · 按物理链路计跳</h4><table class="compare"><tr><th>指标</th>'+
    family.map(f=>'<th>'+f.name+'</th>').join('')+'</tr>'+
    row('设备',v=>v.kind)+row('台 / 颗',v=>num(v.devices))+row('连线',v=>num(v.links))+
    row('端口 / 端点',v=>num(v.portsPer,3))+row('平均跳',v=>num(v.avgLinks))+
    row('直径',v=>v.diameter)+row('割边数',v=>num(v.cut))+row('Tb/s',v=>num(v.cutTb,3))+'</table>'+
    '<small>— 表示当前配置不可建。Clos 列默认自动选层，可切换到指定层级。交换机和路由器统计设备侧端口，直连网络统计芯片近邻口，均含已接的空载链路。不同设备不能按数量直接折算价格。</small>';
  function curves(title,key){
    const log=key!=='portsPer';
    return chart(title+(log?' · 对数轴':''),sizes,
      family.map(f=>[f.name,f.points.map(v=>v.ok?v[key]:null)]),p.n,log);
  }
  out+='<p>横轴按端点数档位等距排列。前五图纵轴取对数，相同高度差表示相同倍数。虚线标出所选规模，触摸或聚焦数据点可读数。</p>'+
    '<div class="grid">'+curves('交换机、芯片或路由器数量','devices')+curves('独立物理链路数','links')+
    curves('平均最短距离 · 跳','avgLinks')+curves('端点间直径 · 跳','diameter')+
    curves('单向二分线速 · Tb/s','cutTb')+curves('每端点占用的设备端口数','portsPer')+'</div>';
  if(focus.ok&&p.t<=3&&focus.tier>1){
    const ratios=[1,2,3,4,5,6,7];
    out+=chart('满配 Leaf 全外发 · 超额订阅倍数 → 每端点 GB/s',ratios,
      [['线速均分',ratios.map(r=>focus.wire/r)],['载荷均分',ratios.map(r=>focus.payload/r)]],p.r);
  }
  return out+'<small>跳数包括端点接入线。单向二分按平分端点的最小割计算。Mesh 和 Torus 各维均取偶数，Dragonfly 只取偶数个完整组。构图、分配规则和复算方法见参数说明。</small>';
}
function cell(f,label){
  const bg=f===0?'#edf2f5':f>.99999?'#b95318':'hsl(177 60% '+(89-58*f)+'%)';
  return '<i title="'+label+'" aria-label="'+label+'" style="background:'+bg+'"></i>';
}
function trafficPage(p){
  const q=simulate(p), ex=q.example;
  const sample=(key,v)=>fabrics.map((_,fab)=>simulate({...p,[key]:v,fab}));
  const compare=sample('inj',p.inj);
  const hotName=(key,u=q.u)=>{
    const [,name,idx]=key.match(/([a-z]+)([0-9]+)/);
    const leaf=u?'L'+Math.floor(idx/u):'', spine=u?'S'+idx%u:'';
    return {up:leaf+' → '+spine,down:spine+' → '+leaf,rx:'NIC '+idx+' 接收',tx:'NIC '+idx+' 发送',
      send:'G'+idx+' 域内转出',recv:'G'+idx+' 域内转入'}[name];
  };
  const code=p.fab+(q.u===0||q.u===2?'':'-'+q.u);
  const plan=p.work===0?'各节点持有四个分片，同槽位组成四个 DP 环。':p.work===1?
    'EP = 16，每个 G 放置 16 个路由专家，只统计跨节点 Dispatch。':
    'Prefill 0、1 → Decode 2、3，每个请求的状态均分四份。';
  let html='<p>'+plan+'</p><img src="../images/map-'+code+'.png" alt="16 个端点到 Leaf 和 Spine 的物理映射">'+
    '<small>G 为 GPU 与本地 NIC 对，颜色区分槽位。L 为 Leaf，S 为 Spine。'+(p.fab===2?'四个 Rail 互不直连。':'每个 Leaf 接入 '+q.u+' 台 Spine。')+'</small>'+
    '<p class="note">'+ex.path.join(' → ')+'<br>从 G'+ex.i+' 到 G'+ex.j+' 共 '+num(ex.b/Mi,3)+' MB'+
    (ex.split>1?'，图示一路承担 1/'+ex.split+'。':'。')+'</p>'+
    stats([['跨节点总量',num(q.volume/Mi)+' MB'],['跨槽位',num(q.cross/q.volume*100)+'%'],['经过 Spine',num(q.upper/q.volume*100)+'%'],['聚合有效带宽',num(q.bw)+' GB/s']]);
  if(p.work>=2){
    const parts=Object.entries(stateParts(p.work,p.len)), bytes=kvBytes(p.work,p.len);
    html+='<h4>每请求交接状态 · '+num(bytes/Mi,3)+' MB</h4><div class="stack">'+
      parts.map(([,v],i)=>'<span style="width:'+100*v/bytes+'%;background:'+colors[i]+'"></span>').join('')+
      '</div><div class="leg">'+parts.map(([k,v],i)=>span(k+' '+num(v/Mi,3)+' MB',colors[i])).join('')+'</div>';
  }
  const max=Math.max(...q.D.flat());
  const grid=q.D.map((row,i)=>row.map((v,j)=>cell(v/max,'G'+i+' → G'+j+' · '+num(v/Mi,4)+' MB')).join('')).join('');
  const keys={tx:'NIC 发送',rx:'NIC 接收',up:'Leaf 上行',down:'Leaf 下行',send:'域内转出',recv:'域内转入'};
  const heat=Object.entries(q.edges).map(([k,edges])=>{
    if(!edges.length||(!q.relay&&['send','recv'].includes(k)))return '';
    const t=['send','recv'].includes(k)?q.relay:q.wan;
    return '<div class="row">'+keys[k]+'<div class="cells">'+edges.map(({bytes,cap},i)=>{
      const f=bytes/cap/t;
      const name=['up','down'].includes(k)?'L'+Math.floor(i/q.u)+' / S'+i%q.u:'G'+i;
      return cell(f,k+i+' · '+name+' · '+num(bytes/Mi,4)+' MB · '+num(f*100)+'%');
    }).join('')+'</div></div>';
  }).join('');
  html+='<div class="grid"><div><h4>流量矩阵 · MB</h4><div class="cells">'+grid+'</div><small>行发列收，均按 G0–15 排列。橙色为最大值 '+num(max/Mi)+' MB。</small></div>'+
    '<div><h4>有向链路 · 阶段内利用率</h4>'+heat+'<small>按 GPU 或 Leaf 优先、Spine 次序排列。灰色为空，青色渐深，橙色为 100%。</small>'+
    '<p>跨节点 '+num(q.wan*1000,3)+' ms（'+hotName(q.hot)+' 等）<br>域内转发 '+num(q.relay*1000,3)+' ms'+(q.hotLocal?'（'+hotName(q.hotLocal)+' 等）':'')+'</p>'+
    '<small>完全重叠的容量下界 '+num(q.bound*1000,3)+' ms。下表采用两段串行。</small></div></div>'+
    '<output id="inspect">移动到色块查看数据量和方向。</output>'+
    '<h4>固定流量，改变接线</h4><table><tr><th>拓扑</th><th>交换机</th><th>连线</th><th>交换端口</th><th>ms</th><th>GB/s</th></tr>'+
    compare.map((o,i)=>'<tr class="'+(i===p.fab?'selected':'')+'"><td>'+fabrics[i]+'</td><td>'+o.switches+'</td><td>'+o.links+'</td><td>'+o.ports+'</td><td>'+num(o.time*1000,3)+'</td><td>'+num(o.bw)+'</td></tr>').join('')+'</table>'+
    '<h4>各接法中最忙的路径段</h4>'+compare.map((o,i)=>{
      const key=o.hot.match(/([a-z]+)([0-9]+)/);
      const edge=o.edges[key[1]][Number(key[2])];
      return '<p>'+span(fabrics[i],colors[i])+'　'+hotName(o.hot,o.u)+' · '+num(edge.bytes/Mi,3)+' MB / '+
        num(edge.cap/GBps,3)+' GB/s'+(o.relay?'，另计 '+hotName(o.hotLocal,o.u)+' '+num(o.relay*1000,3)+' ms':'')+'</p>';
    }).join('')+
    '<small>每种接法各列一条达到阶段上限的有向链路。矩阵与热力图对应上方选中的接法。</small>'+
    '<p>每端口 400 Gb/s，载荷 45 GB/s，发送上限 '+num(45*p.inj/100)+' GB/s。当前拓扑在发送限速达到 '+num(q.knee)+'% 后，继续提高限速已无法缩短跨节点阶段。</p>';
  const sweep=(key,values,title,metric)=>{
    const rows=values.map(v=>sample(key,v));
    return chart(title,values,fabrics.map((f,i)=>[f,rows.map(row=>metric(row[i]))]),p[key]);
  };
  const inj=seq(20,5,5),ms=o=>1000*o.time;
  html+='<div class="grid">'+sweep('inj',inj,'发送上限 % → 聚合 GB/s',o=>o.bw)+sweep('inj',inj,'发送上限 % → 耗时 ms',ms)+'</div>';
  if(p.work===1){
    const local=fields.find(([k])=>k==='local')[2];
    html+='<div class="grid">'+sweep('skew',seq(21,5),'集中比例 % → 耗时 ms',ms)+
      sweep('local',local,'域内剩余 GB/s → 耗时 ms',ms)+'</div>';
    const saved=compare[1].time-compare[2].wan;
    html+='<p class="note">'+(saved>0?'要让 Rail-Only 快于 Rail-Optimized，每卡域内剩余带宽须高于 '+
      num(compare[2].relay*p.local/saved)+' GB/s。':'当前两者的跨节点阶段一样长，Rail-Only 还要承担域内转发。')+'</p>';
  }
  if(p.work>=2){
    const a=service(p,q.time);
    html+=sweep('burst',[1,2,3,4,5,6,7,8,12,16],'每对节点突发请求数 → 整批网络时间 ms',ms)+
      '<p class="note">两对节点每 100 ms 同步到达，预填充 40 ms，首步解码 10 ms，网络逐轮服务。首轮首 token 在 '+num(a.finish[0]*1000)+' ms，末轮在 '+num(a.finish.at(-1)*1000)+' ms。'+
      (a.stable?'80 ms 内完成 '+a.good+' / '+2*p.burst+' 个请求，达标吞吐 '+a.good/a.period+' 请求/s。':'网络时间超过周期，队列持续增长，仅示首批，无稳态读数。')+'</p>';
  }
  return html+'<small>各档等距，竖虚线为当前值。曲线采用连续流均分和阶段串行估算，重合时读取下方数值。仅计跨节点通信及其必要转发。</small>';
}
function render(){
  const p={};
  for(const [key,,values,unit] of fields){
    const el=$(key),i=Number(el.value);
    p[key]=unit===undefined?i:values[i];
    if(unit!==undefined){
      const v=num(values[i])+unit;
      el.previousElementSibling.textContent=v;el.setAttribute('aria-valuetext',v);
    }
  }
  if(second)for(const k of ['len','burst','rotate','skew','local'])
    $(k).parentElement.hidden=k==='skew'?p.work!==1:k==='local'?p.work===0:p.work<2;
  $('view').innerHTML=second?trafficPage(p):scalePage(p);
  for(const fig of document.querySelectorAll('figure')){
    const output=fig.querySelector('output'),old=output.textContent;
    for(const dot of fig.querySelectorAll('circle')){
      dot.onfocus=dot.onpointerdown=dot.onmouseenter=()=>output.textContent=dot.getAttribute('aria-label');
      dot.onblur=dot.onmouseleave=()=>output.textContent=old;
    }
  }
  for(const c of document.querySelectorAll('.cells i'))c.onpointerdown=c.onpointerenter=()=>$('inspect').textContent=c.title;
}
$('controls').innerHTML=fields.map(([key,name,values,unit])=>'<label>'+name+(unit===undefined?
  '<select id="'+key+'">'+values.map((v,i)=>'<option value="'+i+'">'+v+'</option>').join('')+'</select>':
  '<output class="reading" for="'+key+'"></output><input type="range" id="'+key+'" min="0" max="'+(values.length-1)+'" step="1">')+'</label>').join('');
function reset(){
  for(const [key,,values,unit] of fields)$(key).value=unit===undefined?initial[key]:values.indexOf(initial[key]);
  render();
}
$('controls').oninput=render;$('reset').onclick=reset;reset();
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+5)+'px';
}).observe(document.body);
