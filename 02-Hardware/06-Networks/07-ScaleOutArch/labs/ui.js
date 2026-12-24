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
  ['n','NIC 端点数',sizes,''],['k','交换机 Radix',[32,64,128],' 口'],['rate','单向端口速率',[400,800],' Gb/s'],
  ['t','交换层级',topology],['r','Leaf 下行∶上行',[1,2,4],' ∶ 1'],['eff','载荷效率',seq(11,5,50),'%']
];
const num=(v,d=2)=>v.toLocaleString('en-US',{maximumFractionDigits:d});
const stats=items=>'<div class="stats">'+items.map(([k,v])=>'<span>'+k+'<b>'+v+'</b></span>').join('')+'</div>';
const fit=(s)=>s>=1000?num(s/1000,1)+'k':num(s,1);
const span=(s,c)=>'<span style="color:'+c+'">'+s+'</span>';
function chart(title,x,lines,focus){
  // Equal spacing denotes discrete settings. Null samples are infeasible.
  const W=330,H=166,x0=42,y0=14,w=273,h=121;
  const X=i=>x0+w*i/Math.max(1,x.length-1);
  const peak=Math.max(1,...lines.flatMap(l=>l[1]).filter(Number.isFinite)),Y=v=>y0+h-v/peak*h;
  const txt=(a,b,t,align='middle')=>'<text x="'+a+'" y="'+b+'" text-anchor="'+align+'">'+t+'</text>';
  let svg='',legend='';
  for(let i of [0,0.5,1]){
    const y=Y(peak*i);
    svg+='<path stroke="#d8e3e7" d="M42 '+y+'h273"/>'+txt(38,y+4,fit(peak*i),'end');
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
function scalePage(p){
  const a=build(p);
  if(!a.ok)return '<p class="warn">端点数超限。当前 '+a.tier+' 层最多接入 '+num(a.max)+' 个端点。请减小规模或增加 Radix、层级。</p>';
  const {tier,u,d,leaf,spine,core,ls,sc,used,links}=a;
  const down=tier===1?p.n:d,up=tier===1?0:u;
  const line=Array.from({length:p.k},(_,i)=>'<i style="background:'+(i<down?colors[1]:i<down+up?colors[0]:'#d6dfe5')+'"></i>').join('');
  const xx=sizes.filter(n=>build({...p,n}).ok);
  const ys=xx.map(n=>build({...p,n}));
  const curve=(key,l)=>[l,ys.map(o=>o[key])];
  let out='<h4>'+tier+' 层 · '+num(leaf)+' Leaf'+(spine?' / '+num(spine)+' Spine':'')+(core?' / '+num(core)+' Core · '+a.pods+' Pod':'')+'</h4>'+
    '<img src="../images/tier-'+tier+'.png" alt="当前层级的缩略接线示例"><small>示意仅展示层级与扇出，实际数量见读数。'+
    '端点接入 '+num(p.n)+' 条，Leaf–Spine '+num(ls)+' 条，Spine–Core '+num(sc)+' 条。</small>'+
    '<h4>一台 Leaf 的端口分配</h4><div class="ports">'+line+'</div>'+
    '<small>'+span('■ 下行 '+down,colors[1])+'　'+span('■ 上行 '+up,colors[0])+'　□ 预留 '+(p.k-down-up)+'。最后一台实接 '+((p.n-1)%down+1)+' 个端点。</small>'+
    stats([['本层级容量',num(a.max)],['交换机',num(a.switches)],['占用交换端口',num(used)],['物理链路',num(links)],['全光模块¹',num(2*links)]])+
    '<small>¹ 假设每条链路两端各一只独立光模块，包含 NIC 端。双端口封装、铜缆另计。</small>';
  out+='<p class="note">'+(tier===1?'全部流量留在这台交换机。':('满配 Leaf 外发比例不超过 '+num(100/p.r)+'% 时，上行足以承接各端口满速载荷。全外发时每端点可分 '+num(a.remote)+' GB/s。'))+
    '端口线速 '+a.wire+' GB/s，假设有效 '+num(a.payload)+' GB/s。</p>'+
    '<div class="grid">'+chart('端点数 → 设备与连线数量',xx,[curve('switches','交换机'),curve('links','链路')],p.n)+
    chart('端点数 → 最短路交换机数',xx,[curve('avg','均值'),curve('worst','最大值')],p.n)+'</div>';
  if(tier>1){
    const ratios=[1,2,3,4,5,6,7];
    out+=chart('满配 Leaf 全外发 · 超额订阅倍数 → 每端点 GB/s',ratios,
      [['线速均分',ratios.map(r=>a.wire/r)],['载荷均分',ratios.map(r=>a.payload/r)]],p.r);
  }
  return out+'<small>横轴档位等距，竖虚线为当前值。前两图仅绘可行规模。末图独立扫描满配 Leaf，按比例整分端口并留空余口。载荷为估算值。</small>';
}
function cell(f,label){
  const bg=f===0?'#edf2f5':f>.99999?'#b95318':'hsl(177 60% '+(89-58*f)+'%)';
  return '<i title="'+label+'" aria-label="'+label+'" style="background:'+bg+'"></i>';
}
function trafficPage(p){
  const q=simulate(p), ex=q.example;
  const sample=(key,v)=>fabrics.map((_,fab)=>simulate({...p,[key]:v,fab}));
  const compare=sample('inj',p.inj);
  const code=p.fab+(q.u===0||q.u===2?'':'-'+q.u);
  const plan=p.work===0?'各节点持有四个分片，同槽位组成四个 DP 环。':p.work===1?
    'EP = 16，每个 G 放置 16 个路由专家，只统计跨节点 Dispatch。':
    'Prefill 0、1 → Decode 2、3，每个请求的状态均分四份。';
  let html='<p>'+plan+'</p><img src="../images/map-'+code+'.png" alt="16 个端点到 Leaf 和 Spine 的物理映射">'+
    '<small>G 为 GPU 与本地 NIC 对，颜色区分槽位。L 为 Leaf，S 为 Spine。'+(p.fab===2?'四个 Rail 互不直连。':'每个 Leaf 接入 '+q.u+' 台 Spine。')+'</small>'+
    '<p class="note">'+ex.path.join(' → ')+'<br>从 G'+ex.i+' 到 G'+ex.j+' 共 '+num(ex.b/Mi,3)+' MB'+
    (ex.split>1?'，图示一路承担 1/'+ex.split+'。':'。')+'</p>'+
    stats([['跨节点总量',num(q.volume/Mi)+' MB'],['跨槽位',num(q.cross/q.volume*100)+'%'],['经过 Spine',num(q.upper/q.volume*100)+'%'],['聚合有效带宽',num(q.bw)+' GB/s']]);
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
    '<p>跨节点 '+num(q.wan*1000,3)+' ms（'+q.hot+' 等）<br>域内转发 '+num(q.relay*1000,3)+' ms'+(q.hotLocal?'（'+q.hotLocal+' 等）':'')+'</p>'+
    '<small>完全重叠的容量下界 '+num(q.bound*1000,3)+' ms。下表采用两段串行。</small></div></div>'+
    '<output id="inspect">移动到色块查看数据量和方向。</output>'+
    '<h4>固定流量，改变接线</h4><table><tr><th>拓扑</th><th>交换机</th><th>连线</th><th>交换端口</th><th>ms</th><th>GB/s</th></tr>'+
    compare.map((o,i)=>'<tr class="'+(i===p.fab?'selected':'')+'"><td>'+fabrics[i]+'</td><td>'+o.switches+'</td><td>'+o.links+'</td><td>'+o.ports+'</td><td>'+num(o.time*1000,3)+'</td><td>'+num(o.bw)+'</td></tr>').join('')+'</table>'+
    '<p>每端口 400 Gb/s，载荷 45 GB/s，发送上限 '+num(45*p.inj/100)+' GB/s。当前拓扑在发送限速达到 '+num(q.knee)+'% 后，继续提高限速已无法缩短跨节点阶段。</p>';
  const sweep=(key,values,title,metric)=>{
    const rows=values.map(v=>sample(key,v));
    return chart(title,values,fabrics.map((f,i)=>[f,rows.map(row=>metric(row[i]))]),p[key]);
  };
  const inj=seq(20,5,5),ms=o=>1000*o.time;
  html+='<div class="grid">'+sweep('inj',inj,'发送上限 % → 聚合 GB/s',o=>o.bw)+sweep('inj',inj,'发送上限 % → 耗时 ms',ms)+'</div>';
  if(p.work===1)html+=sweep('skew',seq(21,5),'集中比例 % → 耗时 ms',ms);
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
      dot.onfocus=dot.onmouseenter=()=>output.textContent=dot.getAttribute('aria-label');
      dot.onblur=dot.onmouseleave=()=>output.textContent=old;
    }
  }
  for(const c of document.querySelectorAll('.cells i'))c.onpointerenter=()=>$('inspect').textContent=c.title;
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
