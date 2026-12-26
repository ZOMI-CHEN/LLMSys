const entry=location.search.slice(1)||'io', $=x=>document.querySelector(x)
const mode=entry==='hot'?'traffic':entry==='eyes'?'signal':entry
const presetsByModel={dense:{kind:1,p:0,n:5},moe:{kind:0,p:1,n:2,hot:2,layout:0}}
let pair=[1,0]
const state={},colors=['#215cc2','#bf5108','#008269','#933eaa']
const options={
 io:[['count','单向 Lane 数',seq(32,i=>i+1),15],['grade','单 Lane 原始速率','56 Gb/s|112 Gb/s|224 Gb/s',1],['energy','每 bit 能耗 / pJ',[1,1.41,2,3.15,4,5,6,8,10],5],['eff','总效率 / %',[70,80,85,90,95,100],3],['edge','可用边缘 / mm',[2,3,4,5,6,8,10],3],['area','面积预算 / mm²',[1,2,3,4,5,6,8],3],['power','功耗预算 / W',[4,6,8,10,12,16,20,32],3],['reach','铜通路长度 / m',[.1,.25,.5,1,1.5,2,2.5,3],3]],
 signal:[['pam','调制','NRZ|PAM4',1],['tau','信道 τ / UI',[.25,.45,.65,.85,1.05],2],['snr','SNR / dB',[8,12,16,20,24,28,32],3],['jitter','抖动 / UI',[0,.02,.04,.08,.12],2],...['FFE','CTLE','DFE','Retimer'].map((t,i)=>[i===3?'relay':t.toLowerCase(),t,'关闭|开启',+(i!==3)])],
 rate:[['lanes','Lane 数',[1,4,8,16],2],['baud','符号率 / GBd',[25,32,53.125,56,64,106.25,112],2],['pam','调制','NRZ|PAM4',1],['eff','效率 / %',[70,80,90,92.1875,100*16/17,98,100],4]],
 traffic:[['kind','工作负载','MoE EP|Dense TP|KV Cache|固定消息',1],['p','并行度',[4,8,16],0],['n','Token 数',[64,128,256,512,1024,4096],5],['hot','热点 Token / %',[0,25,50,75,100],2],['layout','专家放置','连续|轮转',0],['metric','曲线指标','通信时间|全组链路能耗',0],['path','物理路径','板内直连|Scale-Out · PCIe 5 x16|Scale-Out · PCIe 6 x16|机柜内 Scale-Up',1],['lanes','互联 Lane 数',[4,8,16],1],['rate','每路净速率（Gb/s）',[50,100,200],1],['fixed','每段延迟 / μs',[0,.1,.5,1,2,5],2],['span','距离倍数',[.5,1,2,4],1],['energy','每段 pJ/bit',[1,2,3,5,8,10,15],3],['weak','首段非 PCIe 链路','正常|宽度减半|速率减半',0],['extra','额外网络交换机',[0,1,2],0],['compute','计算时间 / μs',[0,5,20,100,500],2],['freq','请求频率 / Hz',[10,100,500,1000,2000],3],['size','消息 / KB',[64,1024,4096,16384],2]]
}
options.signal.push(['sample','采样相位 / UI',seq(18,i=>(i+6)/24),12])
$('h3').textContent={io:'AI 芯片 I/O 带宽与功耗预算',signal:'波形、眼图与错误判决',rate:'单向链路带宽',traffic:'大模型通信与端到端物理路径'}[mode]
document.title=$('h3').textContent
$('main').dataset.mode=mode
if(mode==='traffic'){
 $('#result').innerHTML=`
   <div id="routing"></div>
   <section>
     <div class="heading"><h4>物理层 · 瓶颈端口与 Lane</h4></div>
     <div class="parameters" id="linkParams"></div>
     <div id="distribution"></div>
   </section>
   <section>
     <h4>通信与计算时间线</h4>
     <div class="parameters" id="timingParams"></div>
     <div id="timeline"></div>
   </section>
   <section><div id="chartMode"></div><div id="curve"></div></section>`
}
function parameterGroup(key){
 if(mode==='traffic'){
  if(key==='metric')return $('#chartMode')
  if(['path','lanes','rate','fixed','span','energy','weak','extra'].includes(key))return $('#linkParams')
  if(['compute','freq'].includes(key))return $('#timingParams')
 }
 return $('#controls')
}
const resetters=[],setIndex={}
$('#reset').onclick=()=>{pair=[1,0];resetters.forEach(reset=>reset());render()}
const metrics=items=>'<div class="metrics">'+items.map(([t,v])=>`<div><span>${t}</span><strong>${v}</strong></div>`).join('')+'</div>'
for(const [key,title,values,index] of options[mode]){
 const l=document.createElement('label'),cat=typeof values==='string'
 l.id='c'+key;l.innerHTML=title+(cat?'<select>'+values.split('|').map(x=>'<option>'+x+'</option>').join('')+'</select>':`<strong></strong><input type=range min=0 max=${values.length-1}>`)
 parameterGroup(key).append(l)
 const el=l.querySelector('input,select')
 setIndex[key]=i=>{if(cat)el.selectedIndex=i;else el.value=i;sync()}
 const initial=entry==='hot'?(presetsByModel.moe[key]??index):index
 resetters.push(()=>setIndex[key](initial))
 function sync(){
  state[key]=cat?el.selectedIndex:values[el.value]
  if(!cat)el.setAttribute('aria-valuetext',l.querySelector('strong').textContent=String(+state[key].toFixed(4)))
 }
 resetters.at(-1)();el.oninput=()=>{sync();render()}
}
if(mode==='traffic'){
 $('#clayout').after($('#csize'))
 const presetsBox=document.createElement('div')
 presetsBox.className='actions'
 presetsBox.innerHTML='<button id="dense">四卡归约 72 MB</button><button id="moe">八卡 MoE 热点</button>'
 $('#controls').before(presetsBox)
 function loadModel(values){
  for(const [key,i] of Object.entries(values))setIndex[key](i)
  render()
 }
 $('#dense').onclick=()=>loadModel(presetsByModel.dense)
 $('#moe').onclick=()=>loadModel(presetsByModel.moe)
}
const flow=arr=>'<div class="flow">'+arr.filter(Boolean).map(t=>'<span>'+t+'</span>').join(' → ')+'</div>'
function canvas(el,h){
 const w=el.clientWidth
 el.width=w*2;el.height=h*2
 const g=el.getContext('2d');g.scale(2,2);g.font='12px system-ui'
 return {g,w,h}
}
function plot(xs,series,label,log=false){
 const {g,w,h}=canvas($('#plot'),205),L=46,R=w-22
 const max=Math.max(...series.flatMap(s=>s[1]))||1
 const x=i=>L+(R-L)*i/(xs.length-1), y=v=>172-151*(log?(Math.log10(Math.max(v,1e-5))+5)/5:v/max)
 for(let i=0;i<=5;i++){
  g.fillStyle='#dee6ed';g.fillRect(L,21+i*30.2,R-L,1)
  g.fillStyle='#284055';g.fillText(log?'1e-'+i:Number((max*(1-i/5)).toPrecision(3)),0,25+i*30.2,44)
 }
 g.textAlign='center'
 xs.forEach((v,i)=>(xs.length<20||i===0||(i+1)%(w>530?4:8)===0)&&g.fillText(v,x(i),192))
 $('#legend').innerHTML=series.map(([name,ys],k)=>{
  g.strokeStyle=g.fillStyle=colors[k];g.lineWidth=2;g.beginPath()
  ys.forEach((v,i)=>{g.lineTo(x(i),y(v));g.fillRect(x(i)-3,y(v)-3,6,6)})
  g.stroke();return `<b style="color:${colors[k]}">${name}</b>`
 }).join('')
 const el=$('#plot')
 let pos=0
 function show(i){pos=Math.max(0,Math.min(xs.length-1,i));$('#plot + output').textContent=xs[pos]+' '+label+' · '+series.map(([s,v])=>s+' '+Number(v[pos].toPrecision(4))).join(' / ')}
 el.onpointermove=e=>show(Math.round((e.offsetX-L)/(R-L)*(xs.length-1)))
 el.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(pos+(e.key==='ArrowRight'?1:-1))}}
 show(Math.max(0,xs.indexOf(mode==='io'?state.count:log?state.snr:state.kind===3?state.size:state.n)))
}
const heading=(name,description)=>`<div class="heading"><h4>${name}</h4><p>${description}</p></div>`
const chart='<div id="legend"></div><canvas tabindex="0" aria-label="左右键读取曲线" id="plot"></canvas><output></output>'
const fmt=(v,d=3)=>Number(v.toFixed(d))
function showIO(s){
 const z=budget(s),q=z.q
 const reasons=['边缘','面积','功耗'].filter((_,i)=>s.count>z.limits[i])
 if(z.margin<0)reasons.push('信道')
 const cells=seq(32,i=>`<i class="${i>=s.count?'':i>=z.max?'over':'used'}"></i>`).join('')
 const ratios=[['芯片边缘',z.length,s.edge,'mm'],['接收区面积',z.usedArea,s.area,'mm²'],['动态功耗',z.watts,s.power,'W'],['插入损耗',z.loss,q.limit,'dB']]
 $('#result').innerHTML=`
  ${heading('接收侧 · 单向 I/O 分配','绿为预算内，红为超限，灰为未选。下沿最多展示 32 路。')}
  <div class="die">
   <div>Memory I/O</div><div class="cores">${'<i></i>'.repeat(24)}</div><div>Memory I/O</div>
   <b>AI Compute Die · NoC</b><div class="pads">${cells}</div>
  </div>
  <div class="verdict ${reasons.length?'fail':''}"><b>${reasons.length?reasons.join('、')+'超限':'通过预算初筛'}</b> · 计划 ${s.count} 路 · 当前上限 ${z.max} 路 · 单路 ${q.pitch} mm / ${q.area} mm²</div>
  <div class="gauges">${ratios.map(([name,v,cap,unit])=>`<div>${name} <b>${fmt(v)} / ${cap} ${unit}</b><div><i class="${v>cap?'over':''}" style="width:${Math.min(100,v/cap*100)}%"></i></div></div>`).join('')}</div>
  ${metrics([['计划原始带宽',fmt(z.raw)+' GB/s'],['预算内净带宽',fmt(z.accepted)+' GB/s'],['边缘带宽密度',fmt(z.density)+' GB/s/mm'],['计划动态功耗',fmt(z.watts)+' W']])}
  <p>112G 参考点取 Guo 等的接收机面积和测试信道，3.15 pJ/bit 不含 DSP。其余面积、节距、损耗斜率与预算为假设。上限按整路向下取整。</p>
  <section>${heading('同一组预算能交付多少带宽？','横轴为计划 Lane 数，纵轴为预算内净带宽（GB/s）。')+chart}</section>`
 const xs=seq(32,i=>i+1)
 plot(xs,profiles.map((r,grade)=>[r.rate+'G',xs.map(count=>budget({...s,grade,count}).accepted)]),'Lane')
}
function receiverPath(s){
 // Each segment uses the same settings. The feedback is subtracted before slicing.
 const stage=(x,label,out)=>`<g transform="translate(${x},0)">
  <path d="M8 23H686" stroke="#6d879b" stroke-width="2"/>
  ${[[0,94,'TX FFE',s.ffe],[111,112,label,1],[240,85,'CTLE',s.ctle],[408,132,'归一化 · 判决',1],[579,123,out,1]].map(([left,w,t,on])=>`
    <g class="${on?'active':'off'}"><rect x="${left}" y="6" width="${w}" height="34" rx="6"/><text x="${left+w/2}" y="28">${t}</text></g>`).join('')}
  <circle cx="366" cy="23" r="15" fill="#fff5da" stroke="#d99837"/><text x="366" y="28">Σ</text>
  <g class="${s.dfe?'feedback':'off'}">
   <path d="M559 23V62H366V40" fill="none" stroke-width="2"/><path d="M362 46L366 39L370 46Z"/>
   <rect x="393" y="48" width="146" height="27" rx="5"/>
   <text x="466" y="67">DFE · 历史判决</text><text x="353" y="53">−</text>
  </g></g>`
 return `<svg class="chain" role="img" aria-label="${s.relay?'两段再生':'直连'}，灰色模块旁路" viewBox="0 0 710 ${s.relay?172:79}">
  ${stage(4,s.relay?'信道 A':'物理信道',s.relay?'Retimer 再发':'RX 输出')}
  ${s.relay?`<path d="M646 40V84H47V99" stroke="#2868aa" stroke-width="2" fill="none"/><g transform="translate(0,93)">${stage(4,'信道 B','RX 输出')}</g>`:''}</svg>`
}

function drawEye(el,i,z,s){
 const k=i>>1,eye=i%2,{g,w,h}=canvas(el,eye?165:74),a=z.eyes[k],n=eye?48:384
 const x=t=>28+(w-47)*t/(eye?2:16),y=v=>10+(h-30)*(.5-v/4)
 const ticks=eye?[0,.5,1,1.5,2]:[0,4,8,12,16]
 const line=(x1,y1,x2,y2,color,dash=[])=>{
  g.strokeStyle=color;g.setLineDash(dash);g.beginPath();g.moveTo(x1,y1);g.lineTo(x2,y2);g.stroke()
 }
 g.fillStyle='#f4f8fb';g.fillRect(0,0,w,h)
 g.fillStyle='#334d63';g.textAlign='right';g.font='11px system-ui'
 for(const v of eye?[-2,-1,0,1,2]:[-2,0,2]){
  line(x(0),y(v),w-19,y(v),'#d8e1e9');g.fillText(v,22,y(v)+4)
 }
 g.textAlign='center'
 for(const t of ticks)g.fillText(t===ticks.at(-1)?t+' UI':t,x(t),h-5)
 g.save();g.beginPath();g.rect(x(0),y(2),w-47,y(-2));g.clip()
 g.strokeStyle=colors[k];g.globalAlpha=eye?.12:1
 for(let j=0;j<(eye?200:1);j++){
  g.beginPath()
  for(let l=0;l<=n;l++)g.lineTo(x(l/24),y(a[24*j+l]))
  g.stroke()
 }
 g.restore()
 if(!eye)return
 for(const u of [z.nominal,1+z.nominal])line(x(u),y(2),x(u),y(-2),'#303c68',[4,3])
 g.fillText(fmt(z.nominal),x(z.nominal),10)
 el.onclick=e=>{
  const ui=(e.offsetX-x(0))/(x(1)-x(0))
  if(ui<0||ui>=2)return
  setIndex.sample(Math.max(6,Math.min(23,Math.round((ui%1)*24)))-6)
  render()
 }
 if(k!==2)return
 for(const t of s.pam?[-2/3,0,2/3]:[0]){
  line(x(0),y(t),x(2),y(t),'#722790',[5,2])
  g.fillStyle='#62207d';g.fillText(t>0?'+⅔':t<0?'−⅔':'0',w-10,y(t)+4)
 }
 const m=z.miss
 if(m){
  g.save();g.beginPath();g.rect(x(0),y(2),w-47,y(-2));g.clip()
  g.setLineDash([]);g.beginPath();g.strokeStyle='#db3022';g.lineWidth=1.7
  m.trace.forEach((v,j)=>g.lineTo(x(j/24),y(v)));g.stroke();g.restore()
  g.fillStyle='#c92219';g.strokeStyle='white';g.setLineDash([]);g.lineWidth=1.5
  g.beginPath();g.arc(x(m.phase),y(Math.max(-2,Math.min(2,m.value))),4.8,0,2*Math.PI);g.fill();g.stroke()
 }
}
function showSignal(s){
 const z=signal(s), first=z.bits.findIndex((v,i)=>v!==z.rx[i]),start=Math.max(0,Math.min(16320,first-16))
 const grid=(title,bits)=>`<div>${title}<div class="grid">${bits.slice(start,start+64).map((v,i)=>
  `<span class="${z.bits[start+i]===z.rx[start+i]?'':'error'}">${v}</span>`
 ).join('')}</div></div>`
 const m=z.miss
 const mark=m?`末段首错 k = ${m.index}，红点在 ${m.phase.toFixed(3)} UI，判决输入 ${m.value.toFixed(3)}${Math.abs(m.value)>2?'（超出图幅）':''}，应为 ${+m.sent.toFixed(3)}，判为 ${+m.received.toFixed(3)}。`:'末段未判错。'
 $('#result').innerHTML=receiverPath(s)+
 metrics([['端到端错误符号',z.symbols],['错误比特',z.errors+' / 16,384'],['误码率 BER',z.ber.toPrecision(3)]])+`
 <section id="wave">
   ${heading((s.relay?'末段':'')+'波形与眼图','点击下排眼图移动采样线，紫线为判决门限。纵轴为归一化幅度。')}
   <div id="eyes">${['发送端 TX','信道输出与噪声','判决器内部输入'].map(t=>'<div>'+t+'<canvas></canvas><canvas></canvas></div>').join('')}</div>
   <div class="margins" title="首个 UI 的 200 条样本轨迹，按 1/24 UI 网格估计，非合规测量">${z.openings.map(({height,width},i)=>
    `<span><b>${s.pam?['下眼','中眼','上眼'][i]:'NRZ'}</b> 高 ${height.toFixed(3)} · 宽 ${width.toFixed(3)} UI</span>`
   ).join('')}</div>
   <p class="mark">${mark}</p>
 </section>
 <section id="compare">
   ${heading('比特对照', '从 bit '+start+' 开始，'+(z.errors?'红色标出收发差异。':'当前样本未检出误码。'))}
   <div class="bits">${grid('发送序列 TX',z.bits)}${grid('接收序列 RX',z.rx)}</div>
 </section>
 <section id="curve">
   ${heading('误码曲线','横轴为 SNR（dB），纵轴为 BER（对数刻度）。零错误标在底线。')}
   ${chart}
 </section>`
 document.querySelectorAll('#eyes canvas').forEach((el,i)=>drawEye(el,i,z,s))
 const xs=options.signal[2][2]
 plot(xs,[0,1].flatMap(pam=>[0,1].map(on=>[(pam?'PAM4':'NRZ')+(on?' 所选':' 直连'),xs.map(snr=>signal({...s,pam,snr,...(on?{}:{ffe:0,ctle:0,dfe:0,relay:0})}).ber)])),'dB',true)
}
// The last column and bottom row exclude local calls on the diagonal.
function routingTable(z){
 const peak=Math.max(...z.matrix.flat())
 const labels=z.matrix.map((_,i)=>'G'+i)
 const sum=calls=>calls.reduce((a,b)=>a+b,0)
 const total=n=>`<th class="${n===z.peak?'peak':''}">${n.toLocaleString()}</th>`
 const rows=z.matrix.map((row,i)=>{
  const cells=row.map((v,j)=>`<td style="background:rgba(31,137,210,${.06+.62*v/peak})"><button type="button" tabindex="-1" aria-label="GPU ${i} 到 GPU ${j}，${v} 次调用">${v}</button></td>`)
  return `<tr><th scope="row">${labels[i]}</th>${cells.join('')}${total(sum(row)-row[i])}</tr>`
 })
 const rx=labels.map((_,j)=>total(sum(z.matrix.map(row=>row[j]))-z.matrix[j][j]))
 return `<div id="heat"><table aria-label="源卡到目标卡的专家调用次数">
  <thead><tr><th>源 / 目标</th>${labels.map(l=>'<th scope="col">'+l+'</th>').join('')}<th>远端发出</th></tr></thead>
  <tbody>${rows.join('')}</tbody>
  <tfoot><tr><th>远端收到</th>${rx.join('')}<td></td></tr></tfoot>
 </table></div><output id="pairInfo" aria-live="polite"></output>`
}

function inspectRoute(z){
 const table=$('#heat table'),n=z.matrix.length
 function choose(i,j,focus=false){
  pair=[i,j]
  const current=table.querySelector('[aria-pressed="true"]')
  if(current){current.tabIndex=-1;current.removeAttribute('aria-pressed')}
  table.querySelectorAll('.axis').forEach(el=>el.classList.remove('axis'))
  table.tHead.rows[0].cells[j+1].classList.add('axis')
  table.tBodies[0].rows[i].cells[0].classList.add('axis')
  const cell=table.tBodies[0].rows[i].cells[j+1].firstChild
  cell.tabIndex=0
  cell.setAttribute('aria-pressed','true')
  if(focus)cell.focus({preventScroll:true})
  const count=z.matrix[i][j],mb=count*z.vector/2**20
  const flow=i===j?'本地调用，不经过链路':`Dispatch ${mb} MB · Combine 反向 ${mb} MB`
  $('#pairInfo').textContent=`GPU ${i} → GPU ${j} · ${count.toLocaleString()} 次调用 · ${flow}`
 }
 table.onclick=e=>{
  const b=e.target.closest('button')
  if(b)choose(b.closest('tr').sectionRowIndex,b.closest('td').cellIndex-1)
 }
 table.onkeydown=e=>{
  const step={ArrowUp:[-1,0],ArrowDown:[1,0],ArrowLeft:[0,-1],ArrowRight:[0,1]}[e.key]
  if(!step)return
  e.preventDefault()
  choose(...pair.map((v,i)=>Math.min(n-1,Math.max(0,v+step[i]))),true)
  table.querySelector('[aria-pressed]').scrollIntoView({block:'nearest',inline:'nearest'})
 }
 if(pair.some(v=>v>=n))pair=[1,0]
 choose(...pair)
}

function showRouting(s,z){
 if(s.kind===0){
  const names=z.experts.map((es,i)=>{
   const count=s.hot?es.filter(e=>e<16).length:0
   return `<div title="${es.map(e=>'E'+e).join(' ')}"><b>GPU ${i}</b><span>E${es[0]}${s.layout?'…':'–'}${es.at(-1)}</span><small class="${count?'hot':''}">热点 ${count}</small></div>`
  })
  const trafficRow=(arr,dir)=>arr.map(v=>`<span class="${v===z.bytes?'peak':''}">${dir} ${v/2**20}</span>`).join('')
  $('#routing').innerHTML=heading('模型层 · 专家放置',`每卡 ${256/s.p} 个专家，编号步长 ${s.layout?s.p:1}。${s.hot?s.hot+'% Token 指向 E0–15。':'均匀路由。'}`)+
   `<div class="gpu" style="--p:${s.p}">${names.join('')}${trafficRow(z.tx,'Tx')}${trafficRow(z.rx,'Rx')}</div>
   <div class="fabric">各卡独立全双工接口 · 忽略争用 · Dispatch 收发量（MB），红底为峰值</div>`+
   heading('端点层 · Dispatch 调用矩阵','行发列收，合计排除本地调用。点击格子或用方向键查看传输量。')+
   routingTable(z)+
   metrics([['远端调用比例',(100*z.remote).toFixed(1)+'%'],['最忙端点每阶段调用量',z.peak.toLocaleString()+' 份'],['每阶段峰值流量',z.bytes/2**20+' MB']])
  inspectRoute(z)
  return
 }
 const model=[
  null,
  ['张量并行归约',[s.p+' 个权重分片',s.n+' × 6144 部分和','Reduce-Scatter','All-Gather']],
  ['缓存迁移',['Prefill',s.n+' 个位置','48 层主缓存与 12 份索引键','Decode']],
  ['固定消息',['发送端',s.size+' KB','接收端']]
 ][s.kind]
 $('#routing').innerHTML='<h4>'+model[0]+'</h4>'+flow(model[1])+
  metrics([['通信轮数',z.rounds],['每轮消息',z.bytes/1024+' KB'],['单向总量',z.bytes*z.rounds/2**20+' MB']])
}

const presets=['板内直连','Scale-Out · PCIe 5','Scale-Out · PCIe 6','机柜 Scale-Up']
const order=[0,3,1,2]
function showDistribution(s,z){
 const {segments,nodes,alpha,distance,conversions}=z.path
 const flow=segments.map((h,i)=>`<div class="hop ${h.bw===z.bw?'limit':''}">${h.name}<strong>${fmt(h.bw)}</strong></div><b>${nodes[i+1]}</b>`).join('')
 const rx=z.rx.indexOf(z.bytes),tx=z.tx.indexOf(z.bytes)
 const port=s.kind?'每端发送':`Dispatch · GPU ${rx>=0?rx:tx} ${rx>=0?'Rx':'Tx'}${[...z.rx,...z.tx].filter(v=>v===z.bytes).length>1?'（并列）':''}`
 const bars=order.map(path=>traffic({...s,path}))
 const maxT=Math.max(...bars.map(v=>v.time))
 $('#distribution').innerHTML=`
  <div class="wire"><b>GPU A</b>${flow}</div>
  <p>单向 GB/s · 橙色为限速段 · ${segments.length} 段 / ${conversions} 次 host 与网络接口转换 / 总长 ${fmt(distance)} m · 每轮固定与传播 ${fmt(alpha,4)} μs</p>
  <div class="actions"><strong>${port}</strong><span>首段非 PCIe ${s.weak===1?s.lanes/2:s.lanes} × ${s.weak===2?s.rate/2:s.rate} Gb/s</span>
   <button id="play">播放分发</button><button id="next">下一拍</button><span id="tick"></span>
  </div>
  <div id="lanes"><span>16 B 块</span><div id="route" class="strip"></div></div>
  ${metrics([['瓶颈带宽',fmt(z.bw)+' GB/s'],['序列化下界',z.serial.toFixed(3)+' μs'],['通信时间',z.time.toFixed(3)+' μs'],['全组链路能耗',fmt(z.mJ,5)+' mJ']])}
  <div class="comparisons">${bars.map((v,i)=>`<div class="${order[i]===s.path?'chosen':''}"><span>${presets[order[i]]}</span><i style="width:${100*v.time/maxT}%"></i><span>${v.time.toFixed(3)} μs</span></div>`).join('')}</div>
  <p>同一负载的通信时间，含启动与传播。当前单轮临界消息量 ${fmt(z.cross/1024,2)} KB。全组 ${fmt(z.groupBytes/2**20)} MB 按每有效比特 ${fmt(z.path.perBit)} pJ 折算，仅计各段收发器。</p>`
 const width=s.weak===1?s.lanes/2:s.lanes
 let tick=0
 function step(){
  $('#tick').textContent='第 '+(tick+1)+' 拍'
  $('#route').innerHTML=seq(16,i=>'<span>'+(i<width?'B'+(tick*width+i):'')+'</span>').join('')
  tick=(tick+1)%Math.max(1,Math.floor(z.bytes/(16*width)))
 }
 step()
 $('#next').onclick=step
 $('#play').onclick=e=>{
  if(timer){clearInterval(timer);timer=null}
  else timer=setInterval(step,550)
  e.target.textContent=timer?'暂停':'播放分发'
 }
}

function showTimeline(s,z){
 const stages=s.kind===0?[['Dispatch',z.time/2],['Expert Compute',s.compute],['Combine',z.time/2]]:[['通信',z.time],['计算',s.compute]]
 $('#timeline').innerHTML=`
  <div class="key">${stages.map(([name,v])=>`<span>${name} · ${+v.toFixed(3)} μs</span>`).join(' → ')}</div>
  <div class="bar">${stages.map(([,v])=>`<i style="width:${100*v/z.total}%"></i>`).join('')}</div>
  ${metrics([['串行合计',z.total.toFixed(3)+' μs'],['请求通信负载率',(100*z.offered).toFixed(1)+'%'],['串行请求上限',Math.floor(1e6/z.total)+' 次/秒']])}
  <p>Offered Load = 请求频率 × 每请求通信时间，表示通信需求。${z.total*s.freq>1e6?'<b class="hot">当前串行预算无法满足请求频率</b>':'计算和通信可在一个周期内完成。'}</p>`
}
function showTraffic(s){
 const visible={extra:s.path===1||s.path===2,hot:s.kind===0,layout:s.kind===0,n:s.kind!==3,size:s.kind===3,p:s.kind<2}
 for(const [key,show] of Object.entries(visible))$('#c'+key).style.display=show?'':'none'
 const z=traffic({...s,n:s.kind===3?s.size:s.n})
 showRouting(s,z)
 showDistribution({...s,n:s.kind===3?s.size:s.n},z)
 showTimeline(s,z)
 const axis=s.kind===3?'消息大小（KB）':'Token 数'
 const measure=s.metric?'全组链路能耗（mJ）':'通信时间（μs）'
 $('#curve').innerHTML=heading('不同路径的'+measure,'横轴为'+axis+'（等距档位）。')+chart
 const xs=options.traffic.find(([key])=>key===(s.kind===3?'size':'n'))[2]
 const series=order.map(path=>[presets[path],xs.map(n=>traffic({...s,n,path})[s.metric?'mJ':'time'])])
 plot(xs,series,s.kind===3?'KB':'Token')
}

let timer
function render(){
 clearInterval(timer);timer=null
 if(mode==='io')return showIO(state)
 if(mode==='signal')return showSignal(state)
 if(mode==='traffic')return showTraffic(state)
 const {lanes,baud,pam,eff}=state,b=lineRate(lanes,baud,pam,1)
 $('#result').innerHTML=`<h4>单向带宽与开销</h4>${metrics([['原始比特率',(8*b).toFixed(3)+' Gb/s'],['有效带宽',(b*eff/100).toFixed(3)+' GB/s']])}
 <div class="bar"><i style="width:${eff}%"></i><i style="background:#f9b657;width:${100-eff}%"></i></div>
 <div class="key"><span>有效数据 ${eff.toFixed(2)}%</span><span>综合开销 ${(100-eff).toFixed(2)}%</span></div>
 <p>达到 100 GB/s 至少需要 <strong>${Math.ceil(100*lanes/(b*eff/100)-1e-9)} 条</strong>同速 Lane。</p>`
}
render()
let last=0
new ResizeObserver(()=>{
 const main=$('main')
 if(last!==main.clientWidth){last=main.clientWidth;render()}
 if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+4)+'px'
}).observe($('main'))
