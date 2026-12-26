const $ = s=>document.querySelector(s), seq=n=>Array.from({length:n},(_,i)=>i)
const cfg=DATA.config, fabric=location.search==='?fabric'||document.querySelector('main').dataset.fabric==='true'
const scaling=!fabric && !new URLSearchParams(location.search).has('link')
let eight=scaling && !new URLSearchParams(location.search).has('scale')
const colors=['#245ca2','#16816b','#bc5d14','#8053b7','#b23459','#536875']
const f=(v,d=2)=>Number(v.toFixed(d)).toLocaleString('en-US',{maximumFractionDigits:d})
const pow=(n,k=0)=>seq(n).map(i=>2**(i+k)), size=v=>v<1024?v+' B':v<1048576?v/1024+' KB':f(v/1048576)+' MB'
const sizes=pow(21,6), delays=[.5,1,2,4], rates=pow(4,6), wins=pow(11), outs=pow(15), payloads=[64,256,1024,4096]
const topo=['Ring','Mesh','Torus','Switch','Full Mesh','Leaf-Spine'], modes=['prefill','decode','uniform','hot','image','video']
const names=['50B · Prefill','50B · Decode','500B · 均匀 EP','500B · 热点 EP','DiT · 单帧','DiT · 视频']
const state={}, out=$('#out'), controls=$('#controls')
let tab=0, sent=3, freed=0, returned=0
const stats=arr=>'<div class="stats">'+arr.map(([s,v])=>'<div>'+s+'<b>'+v+'</b></div>').join('')+'</div>'
const key=arr=>'<div class="key">'+arr.map((s,i)=>'<span><i style="background:'+colors[i]+'"></i> '+s+'</span>').join('')+'</div>'
const path=arr=>'<div class="path">'+arr.map(s=>'<span>'+s+'</span>').join('')+'</div>'
const tabs=arr=>'<nav>'+arr.map((s,i)=>'<button data-tab="'+i+'" aria-pressed="'+(i===tab)+'">'+s+'</button>').join('')+'</nav>'
function fields(){
  controls.replaceChildren()
  const ep=['uniform','hot'].includes(state.mode)
  const list=eight?[
    ['bw','每卡单向带宽',rates,' GB/s'],
    ['amount','每张源卡发送量',[3,6,12,24,48].map(n=>n*1048576),size]
  ]:scaling?[
    ['network','方案 A',Object.keys(DATA.architecture),Object.keys(DATA.architecture)],
    ['compare','方案 B',Object.keys(DATA.architecture),Object.keys(DATA.architecture)],
    ['budget','带宽预算',['inj','edge'],['每卡单向 256 GB/s','每链路单向 64 GB/s']],
    ['p','芯片规模',DATA.architecture.Ring.map(x=>x.p),' 卡']
  ]:fabric?[
    ['mode','模型与负载',modes,names],['network','物理拓扑',topo,topo.map(s=>s==='Switch'?'Switch · 理想单级':s)],
    ['budget','比较条件',['inj','edge'],['端点固定 256 GB/s','单链路固定 64 GB/s']],
    ['p','并行规模',pow(state.network==='Full Mesh'?(ep?2:3):(ep?5:6),ep?3:2),' 卡']
  ]:[
    ['raw','单向线速',rates,' GB/s'],['size','写入消息',sizes,size],['header','请求头 / 响应头', [8,16,32,64,128],' B'],
    ['latency','固定开销',delays,' μs'],['rtt','Credit RTT',delays,' μs'],['window','信用窗口',wins,' KB'],
    ['payload','单次读载荷',payloads,' B'],['count','请求并发上限',outs,' 条'],['slots','控制器读槽',outs,' 个'],['service','目标服务上限',pow(5,5),' GB/s']
  ]
  for (const [id,label,values,format] of list) {
    const sel=Array.isArray(format), field=document.createElement('label')
    const el=document.createElement(sel?'select':'input'), reading=document.createElement('strong')
    field.append(label,reading,el); controls.append(field)
    el.id=id; el.setAttribute('aria-label',label)
    if(sel) format.forEach((s,i)=>el.add(new Option(s,i)))
    else Object.assign(el,{type:'range',min:0,max:values.length-1,step:1})
    el.value=values.includes(state[id])?values.indexOf(state[id]):state[id]>values.at(-1)?values.length-1:0
    function update(){
      state[id]=values[+el.value]
      if(!sel){
        reading.textContent=typeof format==='function'?format(state[id]):state[id]+format
        el.setAttribute('aria-valuetext',reading.textContent)
      }
    }
    update()
    el.oninput=()=>{
      const previous=state[id]
      update()
      if(sel){
        if(id==='mode')tab=0
        if(scaling && state.network===state.compare){
          const other=id==='network'?'compare':'network'
          state[other]=previous
        }
        fields(); $('#'+id).focus()
      }
      render()
    }
  }
}
function chart(xs,series,index,xLabel,yLabel,format=String){
  const w=Math.max(260,out.clientWidth), h=236, x0=w<420?60:73
  const x=i=>x0+(w-x0-31)*i/(xs.length-1)
  const top=Math.max(.01,...series.flatMap(s=>s[1]))*1.06
  const y=v=>189-156*v/top
  const txt=(u,v,s,a='middle')=>'<text x="'+u+'" y="'+v+'" text-anchor="'+a+'">'+s+'</text>'
  const seg=(a,b,c,d,color)=>'<path d="M'+a+' '+b+' L'+c+' '+d+'" stroke="'+color+'"/>'
  let svg=txt(1,15,yLabel,'start')+txt(w/2,233,xLabel)
  for(let i=0;i<=4;i++){
    const val=top*i/4
    svg+=txt(x0-8,y(val)+4,f(val,top<1?3:top<20?1:0),'end')+seg(x0,y(val),w-31,y(val),'#dce6e8')
  }
  const stride=Math.ceil((xs.length-1)/(w<420?3:6))
  xs.forEach((v,i)=>{if(i===xs.length-1||(!(i%stride)&&xs.length-1-i>=stride*.7))svg+=txt(x(i),209,format(v))})
  svg+=seg(x(index),25,x(index),191,'#546d82')
  series.forEach(([,ys],j)=>{
    svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="2.2" points="'+ys.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
    ys.forEach((v,i)=>svg+='<circle r="'+(index===i?4.6:2.6)+'" stroke="white" fill="'+colors[j]+'" cx="'+x(i)+'" cy="'+y(v)+'"/>')
  })
  const read=i=>format(xs[i])+' ｜ '+series.filter(s=>i<s[1].length).map(([s,v])=>s+' '+f(v[i])).join(' · ')
  xs.forEach((v,i)=>svg+='<rect fill="transparent" tabindex="0" data-point="'+i+'" aria-label="'+read(i)+'" x="'+(x(i)-(x(1)-x(0))/2)+'" y="22" width="'+(x(1)-x(0))+'" height="170"/>')
  return key(series.map(s=>s[0]))+'<svg style="overflow:hidden" viewBox="0 0 '+w+' '+h+'" font-size="12">'+svg+'</svg><output>'+read(index)+'</output>'
}
function ledger(){
  const free=8-sent+returned, occupied=sent-freed, pending=freed-returned
  return '<h4>逐拍观察 · 独立的 8 槽接收队列</h4><div class="slots">'+seq(8).map(i=>'<i style="background:'+colors[i<occupied?0:i<occupied+pending?2:1]+'"></i>').join('')+'</div>'+
    key(['占用或预留 '+occupied,'可发 '+free,'返程中 '+pending])+
    '<nav>'+['发 1 个 Flit','释放 1 槽','返还 1 Credit'].map((s,i)=>'<button data-step="'+i+'" '+([free,occupied,pending][i]?'':'disabled')+'>'+s+'</button>').join('')+'</nav>'
}
function controller(){
  const a=state,r=link(a), t=['请求方向','响应方向','目标服务','信用窗口','并发数','读槽']
  const [xs,id,group,param,unit,xlabel,ylabel,metric]=[
    [sizes,'size',delays,'latency',' μs','消息大小 · 倍增','写带宽 (GB/s)','write'],
    [wins,'window',rates,'raw',' GB/s','窗口 (KB) · 倍增','稳态利用率 (%)','util'],
    [outs,'count',payloads,'payload',' B','并发读数 · 倍增','读带宽 (GB/s)','read']
  ][tab]
  const series=group.map(v=>[v+unit,xs.map(x=>link({...a,[id]:x,[param]:v})[metric]*(tab===1?100:1))])
  return path(['TX · '+a.raw+' GB/s','Credit · '+a.window+' KB','RX · '+a.service+' GB/s'])+
    stats([['消息写带宽',f(r.write)+' GB/s'],['稳态读带宽',f(r.read)+' GB/s'],['写等待',f(r.stalls)+' μs'],['读限制',t[r.limits.indexOf(r.read)]]])+
    tabs(['消息大小','信用窗口','并发读取'])+chart(xs,series,xs.indexOf(a[id]),xlabel,ylabel,tab===0?size:String)+
    '<p>竖线为当前档位。256 B 满包写入时，净上限 <strong>'+f(link({...a,size:256}).base)+' GB/s</strong>，连续满速需 '+f(link({...a,size:256}).knee)+' KB。当前消息按 '+Math.min(a.size,256)+' B 分包，稳态利用率 '+f(100*r.util)+'%。</p>'+
    '<p>在当前信用和服务上限下，读请求与控制器槽位各需至少 <strong>'+f(r.need)+'</strong> 个。请求、响应、服务、信用、并发、读槽的上限依次为 '+r.limits.map(v=>f(v)).join(' / ')+' GB/s。</p>'+
    ledger()
}
function nodeLabel(k,p,network){
  if(k<p)return k
  if(network==='Switch')return 'SW'
  return k<p+p/2?'L'+(k-p):'S'+(k-p-p/2)
}
function fabricView(){
  const {p,mode,budget,network}=state, data=DATA.cases[mode+p], n=data.nets[network], r=n[budget]
  const ep=['uniform','hot'].includes(mode), dit=['image','video'].includes(mode)
  const g=DATA.topology[network+p], xs=pow(ep?5:6,ep?3:2)
  const m=cfg.tokens[mode], layers=ep?cfg.moeLayers:dit?cfg.dit.layers:cfg.denseLayers
  const lookup=(s,j)=>DATA.cases[mode+j].nets[s]?.[budget]
  const eff=(s,j)=>100*lookup(s,xs[0]).t*xs[0]/(lookup(s,j).t*j)
  const title=ep?'Dispatch':dit?'KV 环传':'两次归约'
  const metrics=[['分段时延 (μs)',x=>x.t],['强扩展效率 (%)',null],['切面容量 (GB/s)',x=>x.cut],
                 ['跨切面吞吐 (GB/s)',x=>x.cross],['计算占比 (%)',x=>100*x.comp/x.t]]
  if(ep) metrics.push(['Dispatch (μs)',x=>x.first],['Combine (μs)',x=>x.last],['Batch Completion P99 (μs)',x=>x.p99])
  else if(dit) metrics.push(['30 步估时 (s)',x=>x.t*layers*cfg.video.steps/1e6])
  else if(mode==='decode') metrics.push(['TPOT 分量 (ms)',x=>x.t*layers/1000])
  metrics.push(['通信总耗时 (μs)',x=>x.first+x.last],['未重叠通信 (μs)',x=>x.first+x.last-x.hidden])
  const [axis,fn]=metrics[tab]
  const series=topo.map(s=>[s,xs.filter(j=>lookup(s,j)).map(j=>fn?fn(lookup(s,j)):eff(s,j))])
  const peak=Math.max(...xs.map(j=>lookup(network,j)?.t||0))
  const stack=xs.filter(j=>lookup(network,j)).map(j=>{
    const a=lookup(network,j), exposed=a.first+a.last-a.hidden
    const wait=Math.min(a.excess,exposed)
    const chunks=[a.comp-a.hidden,a.hidden,exposed-wait,wait,a.sync]
    return '<div class="bar"><span>'+(j===p?'▸ ':'')+j+'</span><div tabindex="0" aria-label="'+chunks.map(v=>f(v)).join(' / ')+'" title="'+chunks.map(v=>f(v)).join(' / ')+'">'+chunks.map((v,i)=>'<i style="background:'+colors[i]+';width:'+100*v/peak+'%"></i>').join('')+'</div><b>'+f(a.t,1)+'</b></div>'
  }).join('')
  const i=n.loads.indexOf(Math.max(...n.loads)), edge=g.edges[i], node=k=>nodeLabel(k,p,network)
  const switches=network==='Switch'?'理想单级交换需 '+p+' 个逻辑端口，单向总输入 '+f(p*r.b/1000,3)+' TB/s':
    network==='Leaf-Spine'?p/2+' 颗四口 Leaf 和 2 颗 '+p/2+' 口 Spine，同 Leaf 走 2 跳，跨 Leaf 走 4 跳，源 Rank 奇偶决定 Spine 编号':'无独立交换芯片'
  const peakLoad=Math.max(...data.counts), degree=[...new Set(g.degree)].sort((a,b)=>a-b).join(' / ')
  const shard=ep?'Dispatch → '+cfg.experts/p+' experts + shared':dit?data.counts[0]+' tokens / rank':'FFN '+cfg.width/p+' / rank'
  const detail=ep?'DSA → Top-'+cfg.k:dit?'MHA · K、V 各 '+cfg.hkv+' 维':'3 GDN + 1 Gated GQA'
  const levels=ep?'分片色深对应含本地的专家调用数，峰值 '+f(peakLoad)+'。':'每格为一个等宽分片。'
  const rows=ep?'Combine':dit?'KV ring':'AllReduce'
  return path([layers+' 层 · '+f(m)+' tokens',detail,shard,rows])+
    '<div class="shards">'+data.counts.map((v,j)=>'<i title="Rank '+j+' · '+v+'" style="background:rgba(40,101,161,'+(.16+.84*v/peakLoad)+')"></i>').join('')+'</div>'+
    '<p>'+levels+' 单卡权重 '+f(data.weight)+' GB，另留 16 GB。'+(!dit&&!ep?'大规模 TP 采用矩阵理想均分。固定逻辑单环 AllReduce，曲线不代表各拓扑的最优性能。':'')+'</p>'+
    stats([['分段时延',f(r.t)+' μs'],[title,f(r.first)+' μs'],[ep?'Combine':'被掩盖通信',f(ep?r.last:r.hidden)+' μs'],['相对 '+xs[0]+' 卡',f(eff(network,p))+'%']])+
    '<h4>'+title+' · 逻辑流量与物理路径</h4><div class="pair"><div><b>行发列收 · 矩阵与各列接收量</b><canvas id="matrix" aria-label="源至目标流量热图"></canvas></div><div><b>'+network+' · 有向链路负载</b><canvas id="graph" aria-label="物理网络利用率"></canvas></div></div>'+
    '<output id="hover">移动指针或轻触矩阵查看单元格。节点编号从 0 开始，网格按行排列。</output>'+
    '<p>矩阵深蓝为大流量，绿色柱为各列总量，均按图内峰值归一化。拓扑节点越深，'+(ep?'专家调用越多':'分片越大')+'。连线取双向中较忙的一侧，线宽按图内最大字节数归一化，蓝到红表示传输期利用率从 0 到 100%。最忙方向 <strong>'+node(edge[0])+' → '+node(edge[1])+'</strong>，'+f(n.loads[i]/2**20)+' MB，利用率 '+f(n.loads[i]/(10*r.b*r.serial))+'%。</p>'+
    '<p>每卡 '+degree+' 个端口，单向每口 '+f(r.b)+' GB/s，'+g.edges.length/2+' 条双工链路，'+switches+'。指定均分切面 '+f(r.cut)+' GB/s，跨切面吞吐 '+f(r.cross)+' GB/s。</p>'+
    (network==='Switch'?'<p>单级无阻塞交换给出理想吞吐上界。实际须核算 Radix、SerDes、封装和功耗，可能需要多芯片、多平面或多级交换。</p>':'')+
    '<h4>固定工作量 · '+network+' 时延分解 (μs)</h4>'+key(['独立计算','计算与通信重叠','暴露通信','额外链路等待','同步'])+stack+
    '<p>所选规模的计算共 '+f(r.comp)+' μs，通信共 '+f(r.first+r.last)+' μs，重叠 '+f(r.hidden)+' μs，同步 '+r.sync+' μs。'+
    (ep?'首批用于分解。100 批同步完成时间均值 '+f(r.mean)+' μs，Batch Completion P99 为 '+f(r.p99)+' μs，统计单位是同步批次，不代表线上单个请求的尾延迟。':'')+'</p>'+
    '<h4>相同负载下的拓扑对照</h4>'+tabs(metrics.map(a=>a[0]))+chart(xs,series,xs.indexOf(p),'芯片数 · 倍增',axis)+
    '<p>竖线为当前规模。Full Mesh 仅比较到 16 卡。'+(ep?'切面与链路图只统计 Dispatch。':'')+'效率以各自曲线的首点为基准。'+
    (dit?'若通信超过可重叠的 '+f(4*cfg.h*data.counts[0]**2*data.rounds/(cfg.hw.tflops*1e6))+' μs，就会延长执行时间。':
     '当前拓扑最短分段时延出现在 '+xs.find(j=>lookup(network,j)?.t===Math.min(...xs.map(k=>lookup(network,k)?.t??Infinity)))+' 卡。')+'</p>'
}
function maps(){
  const {p,mode,network,budget}=state, data=DATA.cases[mode+p], g=DATA.topology[network+p]
  const n=data.nets[network], r=n[budget], matrix=seq(p).map(()=>seq(p).fill(0)), totals=seq(p).fill(0)
  for(const [i,j,v] of data.flows){matrix[i][j]=v;totals[j]+=v}
  function context(id){
    const el=$('#'+id); el.width=960;el.height=960
    const ctx=el.getContext('2d');ctx.scale(3,3);ctx.font='13px system-ui';ctx.textAlign='center'
    return ctx
  }
  const a=context('matrix'), b=context('graph'), step=224/p
  const vmax=Math.max(...matrix.map(row=>Math.max(...row)))
  for(let i=0;i<p;i++){
    for(let j=0;j<p;j++){
      a.fillStyle=matrix[i][j]?'rgba(44,85,174,'+(.15+.85*matrix[i][j]/vmax)+')':'#e7eef2'
      a.fillRect(28+j*step,26+i*step,step*.96,step*.96)
    }
    a.fillStyle='#167967'
    a.fillRect(28+i*step,302-41*totals[i]/Math.max(...totals),step*.94,41*totals[i]/Math.max(...totals))
    if(i%Math.max(1,p/8)===0){
      a.fillStyle='#284159';a.fillText(i,28+(i+.5)*step,19);a.fillText(i,13,30+(i+.5)*step)
    }
  }
  a.fillStyle='#314956';a.fillText('RX',13,299)
  const el=$('#matrix')
  el.onpointermove=el.onpointerdown=e=>{
    const k=320/el.clientWidth, i=Math.floor((k*e.offsetY-26)/step),j=Math.floor((k*e.offsetX-28)/step)
    if(i>=0&&j>=0&&i<p&&j<p)$('#hover').textContent='Rank '+i+' → '+j+' · '+f(matrix[i][j])+' B，Rank '+j+' 共接收 '+f(totals[j]/1048576)+' MB。'
  }
  const grid=['Mesh','Torus'].includes(network), cols=g.cols, rows=p/cols
  const points=seq(p).map(i=>grid?[40+240*(i%cols)/(cols-1),42+236*Math.floor(i/cols)/(rows-1)]:
      [160+136*Math.sin(2*Math.PI*i/p),160-136*Math.cos(2*Math.PI*i/p)])
  if(network==='Switch')points.push([160,160])
  if(network==='Leaf-Spine'){
    // Two endpoint rows flank their leaves. Every leaf connects to both spines.
    const row=(k,count,y)=>[10+300*((k%count)+.5)/count,k<count?y:320-y]
    for(let i=0;i<p;i++)points[i]=row(i,p/2,24)
    for(let i=0;i<p/2;i++)points.push(row(i,p/4,82))
    points.push([94,160],[226,160])
  }
  const max=Math.max(...n.loads), edges=new Map()
  g.edges.forEach(([i,j],k)=>{
    const key=Math.min(i,j)*1000+Math.max(i,j)
    if(!edges.has(key)||n.loads[k]>n.loads[edges.get(key)])edges.set(key,k)
  })
  for(const k of [...edges.values()].sort((i,j)=>n.loads[i]-n.loads[j])){
    const [i,j]=g.edges[k], [x,y]=points[i], [u,v]=points[j], load=n.loads[k]
    const util=load/(1000*r.b*r.serial)
    b.strokeStyle=load?'rgb('+Math.round(42+175*util)+','+Math.round(128-62*util)+','+Math.round(180-126*util)+')':'#dce6ef'
    b.lineWidth=(.7+4*load/max)*(p>32?.58:1)
    b.beginPath();b.moveTo(x,y)
    if(grid&&Math.abs(x-u)>121&&cols>2)b.bezierCurveTo(x,y-31,u,v-31,u,v)
    else if(grid&&Math.abs(y-v)>119&&rows>2)b.bezierCurveTo(x-31,y,u-31,v,u,v)
    else b.lineTo(u,v)
    b.stroke()
  }
  points.forEach(([x,y],i)=>{
    const spine=i>=p+p/2, sw=i>=p
    const radius=spine||network==='Switch'&&sw?15:sw?Math.min(14,500/p):Math.min(12,255/p)
    b.beginPath();b.arc(x,y,radius,0,2*Math.PI);b.fillStyle=sw?'#7252a5':'hsl(210 55% '+(80-48*data.counts[i]/Math.max(...data.counts))+'%)'
    b.fill();b.strokeStyle='white';b.lineWidth=1;b.stroke()
    if(p<=16||radius>=14){b.fillStyle=sw||data.counts[i]/Math.max(...data.counts)>.55?'white':'#152e44';b.fillText(nodeLabel(i,p,network),x,y+4)}
  })
}
function render(){
  if(eight)out.innerHTML=eightView(state,tab)
  else if(scaling)scaleView(state, out)
  else out.innerHTML=fabric?fabricView():controller()
  if(fabric)maps()
  out.querySelectorAll('[data-point]').forEach(e=>e.onpointerdown=e.onmouseenter=e.onfocus=()=>e.closest('svg').nextElementSibling.textContent=e.getAttribute('aria-label'))
}
out.onclick=e=>{
  const {step,tab:t}=e.target.dataset
  if(step!=null){
    if(step==='0')sent++
    if(step==='1')freed++
    if(step==='2')returned++
  }else if(t!=null)tab=Number(t)
  else return
  render()
  $('[data-'+(step!=null?'step="'+step:'tab="'+t)+'"]').focus({preventScroll:true})
}
function reset(){
  tab=0;sent=3;freed=returned=0
  if(scaling){
    $('#eight').setAttribute('aria-pressed',String(eight))
    $('#scale').setAttribute('aria-pressed',String(!eight))
    $('#note').textContent=eight?'GPU 0–3 向 GPU 4–7 发送数据。先保持带宽和发送量不变，切换分发方式，观察哪种网络最先遇到瓶颈。':'拖动卡数，观察两种布线。橙线跨越最窄均分切面，带宽只计从蓝色端点到绿色端点的方向。'
  }
  Object.assign(state,eight?{bw:256,amount:12*1048576}:scaling?{network:'Ring',compare:'Switch',budget:'inj',p:8}:fabric?{mode:'uniform',p:8,budget:'inj',network:'Switch'}:cfg.linkDefault)
  fields();render()
}
$('#title').textContent=scaling?'拓扑与超节点扩展':fabric?'模型分片与网络扩展':'链路窗口与远端读取'
if(scaling){
  $('#stages').hidden=false
  $('#eight').onclick=()=>{if(!eight){eight=true;reset()}}
  $('#scale').onclick=()=>{if(eight){eight=false;reset()}}
}else $('#note').textContent=fabric?'固定总工作量，按最短路转发。假设中间节点具备硬件转发能力，未计端点显式中转成本，不能据此推断 GPU P2P 性能。':'全双工，物理效率 97%。消息曲线模拟批量写，读曲线模拟稳态响应。'
$('#reset').onclick=reset
reset()
let width=out.clientWidth
new ResizeObserver(()=>{
  if(width!==out.clientWidth){width=out.clientWidth;render()}
  try{if(frameElement)frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+4)+'px'}catch{}
}).observe(document.body)
