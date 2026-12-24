'use strict';
const ep=location.search.includes('moe'), S=Scale, get=id=>document.getElementById(id);
const defaults=ep?S.moe:S.remote;
const palette=['#2068a6','#15826a','#9460ae','#ca641d'];
const fmt=(v,n=2)=>v==null?'过载':v.toFixed(n);
const units=(v,u)=>v==null?'过载':fmt(v)+' '+u;
const fields=ep?[
 ['mode','扩展方式',{strong:'强扩展 · 全组 1,024 tokens',weak:'弱扩展 · 每卡 128 tokens'}],
 ['budget','双平面 SerDes 预算',{expand:'扩容 · 各接一条全速链路',fixed:'固定 · 各用一半带宽'}],
 ['kind','交换拓扑',S.names.reduce((m,x,i)=>({...m,[i]:x}),{})],
 ['ep','EP 规模',S.sizes,'XPU'],
 ['hotspot','强制选择专家 0',[0,.25,.5,.75,1],'%',100],
 ['interval','平均到达间隔',[500,1000,1500,2000,2500,3000,4000,8000],'µs'],
 ['meta','每分支元数据',[0,8,16,32,64],'B'],
 ['rate','基准端口线速',[50,100,200],'GB/s']
]:[
 ['s','每笔事务',[64,128,256,512,1024,2048,4096],'B'],
 ['q','每包最多合并',[1,2,4,8,16],'笔'],
 ['h','每包等效开销',[0,16,32,64],'B'],
 ['n','在途请求上限',[1,2,4,8,16,24,32,40,44,45,48,49,52,64,80,96,128,192,256,512],'笔'],
 ['base','单跳固定往返',[100,200,300,400,500,600,800,1000],'ns'],
 ['hops','单程交换芯片',[1,2,3],'颗'],
 ['noc','NoC 可用带宽',[10,15,20,25,40,50],'GB/s'],
 ['hbm','HBM 可用带宽',[10,15,20,25,40,50],'GB/s']
];
get('title').textContent=document.title=ep?'专家并行与超节点拓扑':'远端读的窗口与链路效率';
get('controls').innerHTML=fields.map(([id,title,values])=>`<label>${title}${Array.isArray(values)?
  `<span class="reading" id="v${id}"></span><input type="range" min="0" max="${values.length-1}" id="${id}">`:
  `<select id="${id}">${Object.entries(values).map(([v,t])=>`<option value="${v}">${t}</option>`).join('')}</select>`}</label>`).join('');
const stats=rows=>'<div class="stats">'+rows.map(([n,v])=>`<div>${n}<b>${v}</b></div>`).join('')+'</div>';
const key=labels=>'<div class="key">'+labels.map((l,i)=>`<b style="--c:${palette[i]}">${l}</b>`).join('')+'</div>';
const track=(a,b)=>`<div class="row"><span>${a}</span><strong>${b}</strong></div>`;
function bar(parts) {
  return '<div class="track">'+parts.map(([v,c])=>`<span style="width:${100*v}%;background:${c}"></span>`).join('')+'</div>';
}
// The x coordinates are discrete scan points. Interrupted series mark unstable queues.
function chart(title,x,rows,at,unit,labels,xt,limit=0,shared=false) {
  const max=Math.max(limit,...rows.flat().filter(Number.isFinite),1);
  const X=i=>51+i*254/(x.length-1),Y=v=>157-139*v/max;
  let str=`<figure><figcaption>${title}（${unit}）</figcaption><svg viewBox="0 0 324 207" role="group" aria-label="${title}">`;
  for(let i=0;i<=4;i++){
    const v=i*max/4;
    str+=`<path stroke="#d5e0e7" d="M48 ${Y(v)}H308"/><text x="44" y="${Y(v)+4}" text-anchor="end">${v>9999?(v/1000).toFixed(1)+'k':fmt(v,max>100?0:1)}</text>`;
  }
  str+=`<path stroke="#688994" stroke-dasharray="4 3" d="M${X(at)} 9V157"/>`;
  x.forEach((v,i)=>{str+=`<text x="${X(i)}" y="176" text-anchor="middle">${v}</text>`;});
  rows.forEach((row,j)=>{
    const outer=shared && j===0;
    let path='',dots='';
    row.forEach((v,i)=>{
      if(v===null)return;
      path+=(i&&row[i-1]!==null?'L':'M')+X(i)+' '+Y(v);
      const desc=`${labels[j]} · ${x[i]} · ${units(v,unit)}`;
      dots+=`<circle cx="${X(i)}" cy="${Y(v)}" r="${(at===i?4.6:3)+(outer?2:0)}" fill="${palette[j]}" tabindex="0" stroke="white" aria-label="${desc}"><title>${desc}</title></circle>`;
    });
    str+=`<path d="${path}" fill="none" stroke="${palette[j]}" stroke-width="${outer?5:2}" ${j===2?'stroke-dasharray="5 3"':''}/>${dots}`;
  });
  return str+`<text x="178" y="199" text-anchor="middle">${xt}</text></svg><output>${labels.map((l,i)=>l+' '+fmt(rows[i][at],2)).join(' · ')}</output></figure>`;
}
function micro(p) {
  const a=S.read(p,true),end=a.events.at(-1).end;
  const packets=[64,32,16,0].map(h=>{
    const b=S.read({...p,h});
    return track(`开销 ${h} B · 线上 ${b.wire} B`,fmt(100*b.eta,1)+'%')+
      bar([[1-b.eta,'#c79041'],...Array.from({length:a.q},()=>[b.eta/a.q,'#378973'])]);
  }).join('');
  const events=a.events.slice(0,6),last=events.at(-1).end;
  const timeline=events.map(({issue,start,end},i)=>track('包 '+(i+1),`${fmt(issue,1)} → ${fmt(start,1)} → ${fmt(end,1)} ns`)+
    bar([[issue/last,'transparent'],[a.delay/last,'#aec9df'],[(start-issue-a.delay)/last,'#c7b2da'],[a.step/last,'#278669']])).join('');
  const sizes=fields[0][2],ns=[1,4,16,32,64,128,256,512];
  if(!ns.includes(p.n))ns.push(p.n);
  ns.sort((a,b)=>a-b);
  const hs=[16,32,64,0],labels=hs.map(h=>h+' B');
  return `<small>单向 200 Gb/s，每多经过一颗交换芯片，固定往返增加 200 ns。每包只装完整事务，实际合并数受 4 KB 和标签数限制。</small>`+
    stats([['实际合并',a.q+' 笔 / 包'],['连续读上界',units(a.bw,'GB/s')],['限制因素',a.bound],['饱和窗口（当前分组）',a.min+' 个']])+
    `<div class="grid"><div><h4>一个响应包 · ${a.payload} B 载荷</h4><small>橙色为总开销，绿色每格为一笔事务。</small>${packets}</div>
    <div><h4>4 KB 读 · 前 ${events.length} / ${a.events.length} 包</h4><small>发起 → 服务 → 完成。蓝色为固定延迟，紫色为排队，绿色为服务。横轴 0 至 ${fmt(last,1)} ns。</small>${timeline}</div></div>
    <p>单次 4 KB 读在 <b>${fmt(end)} ns</b> 完成。一个满包占用 ${a.q} 个标签，空载往返 ${fmt(a.rtt)} ns。当前可容纳 ${a.slots} 个满包，窗口上界 ${fmt(a.window)} GB/s，通路上界 ${fmt(a.cap)} GB/s。</p>`+
    key(labels)+'<div class="grid">'+
    chart('载荷与通路上界',sizes,hs.map(h=>sizes.map(s=>S.read({...p,h,s}).cap)),sizes.indexOf(p.s),'GB/s',labels,'事务大小（B）',25)+
    chart('窗口与连续读上界',ns,hs.map(h=>ns.map(n=>S.read({...p,h,n}).bw)),ns.indexOf(p.n),'GB/s',labels,'在途请求上限（笔）',25)+
    '</div><small>横轴按档位排列。竖线标记当前档位，图下给出各开销的对照读数。左图只看通路，右图还计入窗口。选择 0 B 可隔离打包开销。</small>';
}
let currentRoute;
function macro(p) {
  const d=S.run(p),idx=S.sizes.indexOf(p.ep),v=d[p.kind][idx],f=v.f, r=v.first;
  currentRoute=r;
  const scale=Math.max(v.example.port,v.example.trunk);
  const demand=track('最忙端口 · '+r.peak+' 份',units(v.example.port,'µs'))+
    bar([[v.example.port/scale,palette[0]]])+
    (f.up?track('最忙叶上行 · '+r.leaf+' 份',units(v.example.trunk,'µs'))+
       bar([[v.example.trunk/scale,palette[3]]]):'');
  const topology=f.up?`${f.leaves} 个 Leaf，每个下接 4 卡、上接 ${f.up} 个 Spine。每个 Spine 有 ${f.leaves} 个端口。`:
      `${f.planes} 个平面，每平面一颗 ${p.ep} 端口交换芯片，每卡各接一个 ${f.portRate} GB/s 端口。`;
  const peak=Math.max(...r.total);
  const chips=Array.from(r.total,(value,i)=>`<i title="XPU ${i} · ${value} 个分支" style="background:rgba(13,109,92,${.12+.88*value/peak})"></i>`).join('');
  const plots=[['通信服务时间','comm','µs'],['有效载荷利用率','util','%'],['吞吐扩展效率','efficiency','%'],['含排队的通信 P99','tail','µs']];
  return `<small>${model.name} · ${model.E} 个路由专家 · Top-${model.K} · BF16。每个点使用 ${S.bank} 轮路由，四种拓扑复用同一批输入。</small>`+
    stats([['每卡路由专家',model.E/p.ep+' 个'],['每卡 tokens',v.T/p.ep],['每卡发送载荷合计',units(v.vol,'MB')],['单层吞吐',fmt(v.throughput/1e6,3)+' M tok/s']])+
    `<div class="grid"><div><h4>专家放置与互联</h4><small>每格一颗 XPU，编号逐行递增。深绿表示首轮收到的分支多，含本地，最忙卡 ${peak} 个。</small>
    <div class="experts" style="grid-template-columns:repeat(${Math.min(p.ep,16)},1fr)">${chips}</div>
    <h4>首轮的资源占用</h4>${demand}
    <small>按较长的服务时间归一化，端口和上行可流水工作。最远路径再加 ${f.latency} µs。${f.up?'叶上行统计双向中较忙的一向。':'每卡使用 '+f.planes+' 条独立链路。'}</small></div>
    <div><h4>首轮 Dispatch 分支矩阵</h4><canvas id="matrix" width="${p.ep}" height="${p.ep}" aria-label="行是源，列是目的"></canvas>
    <small>行是源，列是目的。橙色对角线留在本卡，蓝色越深分支越多。Combine 按转置回传。</small></div></div>
    <p><b>${S.names[p.kind]}</b> · ${topology}共 ${f.ports} 个交换端口，交换容量之和 ${f.capacity} GB/s，单向二分 ${f.cut} GB/s。</p>
    <small>每卡注入 ${f.inject} GB/s，链路有效系数 0.8。${f.up?`首轮每个 Leaf 的上行合计达到 ${fmt(v.example.need)} GB/s 时，最忙上行与最忙端口的服务时间相同。当前为 ${f.up*f.portRate} GB/s。`:'单层交换没有 Leaf 上行。'}</small>
    <h4>单层服务时间 · ${fmt(v.layer)} µs</h4>`+
    bar([[v.comm/2/v.layer,palette[0]],[v.compute/v.layer,palette[1]],[v.comm/2/v.layer,palette[2]]])+
    track('Dispatch '+fmt(v.comm/2),'Expert '+fmt(v.compute)+' · Combine '+fmt(v.comm/2))+
    `<small>通信合计 ${fmt(v.comm)} µs，最忙卡的路由分支数平均为均值的 ${fmt(v.load)} 倍。当前最忙资源的平均负载率 ${fmt(100*v.rho,1)}%。通信 P99 为 ${units(v.tail,'µs')}。到达间隔只改变排队。负载率达到 100% 时省去该点，过载时没有稳态 P99。</small>`+
    `<p><b>${p.budget==='fixed'?'固定总带宽':'增加链路'}</b> · 单层每卡 ${p.rate} GB/s，双平面每卡 2 × ${d[1][idx].f.portRate} GB/s。EP ${p.ep} 通信时间分别为 ${fmt(d[0][idx].comm)} 和 ${fmt(d[1][idx].comm)} µs。${p.budget==='fixed'?'模型假设均匀分流、启动时间相同，单层与双平面的曲线重合，蓝色外圈和绿色圆点表示同一读数。':'双平面的端点注入带宽也增加了一倍。'}</p>`+
    key(S.names)+'<div class="grid">'+plots.map(([title,k,u])=>chart(title,S.sizes,d.map(row=>row.map(v=>v[k])),idx,u,S.names,'EP 规模',u==='%'?100:0,p.budget==='fixed')).join('')+
    '</div><small>竖线为当前 EP，虚线为两层 1∶1。点上悬停或按 Tab 读数。P99 统计预热后 2,048 个微批的两次网络等待及传输，排除计算与计算排队。随机种子 6606。</small>';
}
function update(){
  const p={};
  for(const [id,,values,u,scale] of fields) {
    const el=get(id);
    p[id]=values instanceof Array?values[+el.value]:id==='kind'?+el.value:el.value;
    if(u)el.setAttribute('aria-valuetext',get('v'+id).textContent=p[id]*(scale||1)+' '+u);
  }
  get('results').innerHTML=ep?macro(p):micro(p);
  if(ep) {
    const r=currentRoute;
    const ctx=get('matrix').getContext('2d'),max=Math.max(...r.matrix);
    r.matrix.forEach((n,i)=>{
      const x=i%p.ep,y=Math.floor(i/p.ep);
      ctx.fillStyle=x===y?'#d59846':`rgba(14,91,151,${.05+.95*n/max})`;
      ctx.fillRect(x,y,1,1);
    });
  }
  for(const c of document.querySelectorAll('circle')) {
    const out=c.closest('figure').querySelector('output'),base=out.textContent;
    c.onfocus=c.onmouseenter=()=>out.textContent=c.getAttribute('aria-label');
    c.onblur=c.onmouseleave=()=>out.textContent=base;
  }
}
function reset(){
  fields.forEach(([id,,values])=>get(id).value=Array.isArray(values)?values.indexOf(defaults[id]):defaults[id]);
  update();
}
get('controls').oninput=update;get('reset').onclick=reset;reset();
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+5)+'px';
}).observe(document.body);
