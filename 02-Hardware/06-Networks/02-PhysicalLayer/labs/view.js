const mode=location.search.slice(1)||'signal', $=x=>document.querySelector(x)
const state={},colors=['#215cc2','#bf5108','#008269','#933eaa']
const options={
 signal:[['pam','调制','NRZ|PAM4',1],['tau','信道 τ / UI',[.25,.45,.65,.85,1.05],2],['snr','SNR / dB',[8,12,16,20,24,28,32],3],['jitter','抖动 / UI',[0,.02,.04,.08,.12],2],...['FFE','CTLE','DFE','Retimer'].map((t,i)=>[i===3?'relay':t.toLowerCase(),t,'关闭|开启',+(i!==3)])],
 rate:[['lanes','Lane 数',[1,4,8,16],2],['baud','符号率 / GBd',[25,32,53.125,56,112],2],['pam','调制','NRZ|PAM4',1],['eff','效率 / %',[70,80,90,92.1875,100*16/17,98,100],4]],
 traffic:[['kind','工作负载','MoE EP|Dense TP|KV Cache|固定消息',0],['p','并行度',[4,8,16],1],['n','Token 数',[64,128,256,512,1024,4096],2],['hot','热点 Token / %',[0,25,50,75,100],2],['layout','专家放置','连续|轮转',0],['lanes','有效 Lane',[4,8,16],1],['rate','单路 / Gbps',[50,100,200],1],['fixed','固定延迟 / μs',[0,.1,.5,1,2,5],2],['distance','距离 / m',[1,2,10,50,100],1],['compute','计算时间 / μs',[0,5,20,100,500],2],['freq','请求频率 / Hz',[10,100,500,1000,2000],3],['size','消息 / KB',[64,1024,4096,16384],2]]
}
$('h3').textContent={signal:'从发射波形到错误判决',rate:'单向链路带宽',traffic:'从模型分片到物理 Lane'}[mode]
$('main').dataset.mode=mode
if(mode==='traffic'){
 $('#result').innerHTML=`
   <div id="routing"></div>
   <section>
     <h4>物理通道与分发</h4>
     <div class="parameters" id="linkParams"></div>
     <div id="distribution"></div>
   </section>
   <section>
     <h4>通信与计算时间线</h4>
     <div class="parameters" id="timingParams"></div>
     <div id="timeline"></div>
   </section>
   <section id="curve"></section>`
}
function parameterGroup(key){
 if(mode==='traffic'){
  if(['lanes','rate','fixed','distance'].includes(key))return $('#linkParams')
  if(['compute','freq'].includes(key))return $('#timingParams')
 }
 return $('#controls')
}
const resetters=[]
$('#reset').onclick=()=>{resetters.forEach(reset=>reset());render()}
const metrics=items=>'<div class="metrics">'+items.map(([t,v])=>`<div><span>${t}</span><strong>${v}</strong></div>`).join('')+'</div>'
for(const [key,title,values,index] of options[mode]){
 const l=document.createElement('label'),cat=typeof values==='string'
 l.id='c'+key;l.innerHTML=title+(cat?'<select>'+values.split('|').map(x=>'<option>'+x+'</option>').join('')+'</select>':`<strong></strong><input type=range min=0 max=${values.length-1}>`)
 parameterGroup(key).append(l)
 const el=l.querySelector('input,select')
 resetters.push(()=>{if(cat)el.selectedIndex=index;else el.value=index;sync()})
 function sync(){
  state[key]=cat?el.selectedIndex:values[el.value]
  if(!cat)el.setAttribute('aria-valuetext',l.querySelector('strong').textContent=String(+state[key].toFixed(4)))
 }
 resetters.at(-1)();el.oninput=()=>{sync();render()}
}
if(mode==='traffic')$('#clayout').after($('#csize'))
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
 xs.forEach((v,i)=>g.fillText(v,x(i),192,(R-L)/(xs.length-1)-2))
 $('#legend').innerHTML=series.map(([name,ys],k)=>{
  g.strokeStyle=g.fillStyle=colors[k];g.lineWidth=2;g.beginPath()
  ys.forEach((v,i)=>{g.lineTo(x(i),y(v));g.fillRect(x(i)-3,y(v)-3,6,6)})
  g.stroke();return `<b style="color:${colors[k]}">${name}</b>`
 }).join('')
 const el=$('#plot')
 let pos=0
 function show(i){pos=Math.max(0,Math.min(xs.length-1,i));$('output').textContent=xs[pos]+' '+label+' · '+series.map(([s,v])=>s+' '+Number(v[pos].toPrecision(4))).join(' / ')}
 el.onpointermove=e=>show(Math.round((e.offsetX-L)/(R-L)*(xs.length-1)))
 el.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(pos+(e.key==='ArrowRight'?1:-1))}}
 show(Math.max(0,xs.indexOf(log?state.snr:state.kind===3?state.size:state.n)))
}
const heading=(name,description)=>`<div class="heading"><h4>${name}</h4><p>${description}</p></div>`
const chart='<div id="legend"></div><canvas tabindex="0" aria-label="左右键读取曲线" id="plot"></canvas><output></output>'
function showSignal(s){
 const z=signal(s), first=z.bits.findIndex((v,i)=>v!==z.rx[i]),start=Math.max(0,Math.min(16320,first-16))
 const grid=(title,bits)=>`<div>${title}<div class="grid">${bits.slice(start,start+64).map((v,i)=>
  `<span class="${z.bits[start+i]===z.rx[start+i]?'':'error'}">${v}</span>`
 ).join('')}</div></div>`
 const path=[s.ffe&&'TX FFE','Channel',s.ctle&&'CTLE',s.dfe&&'DFE','Decision']
 $('#result').innerHTML=flow([s.pam?'PAM4':'NRZ',...path,...(s.relay?['Retimer TX',...path]:[])])+
 metrics([['错误符号',z.symbols],['错误比特',z.errors+' / 16,384'],['误码率 BER',z.ber.toPrecision(3)]])+`
 <section id="wave">
   ${heading('波形与眼图','上排为前 16 UI，下排为 2 UI 眼图，幅度范围 ±2。')}
   <div id="eyes">${['发送端 TX','信道输出与噪声','判决输入'].map(t=>'<div>'+t+'<canvas></canvas><canvas></canvas></div>').join('')}</div>
 </section>
 <section id="compare">
   ${heading('比特对照', '从 bit '+start+' 开始，'+(z.errors?'红色标出收发差异。':'当前样本未检出误码。'))}
   <div class="bits">${grid('发送序列 TX',z.bits)}${grid('接收序列 RX',z.rx)}</div>
 </section>
 <section id="curve">
   ${heading('误码曲线','横轴为 SNR（dB），纵轴为 BER（对数刻度）。零错误标在底线。')}
   ${chart}
 </section>`
 document.querySelectorAll('#eyes canvas').forEach((el,i)=>{
  const k=i>>1,eye=i%2,{g,w,h}=canvas(el,eye?104:58),a=z.eyes[k],n=eye?48:384
  g.fillStyle='#f3f6fa';g.fillRect(0,0,w,h);g.fillStyle='#b7c6cf';g.fillRect(0,h/2,w,1)
  g.strokeStyle=colors[k];g.globalAlpha=eye?.13:1
  for(let j=0;j<(eye?200:1);j++){
   g.beginPath()
   for(let l=0;l<n;l++)g.lineTo(l*w/(n-1),h*(.5-a[24*j+l]/4))
   g.stroke()
  }
 })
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
  const cells=row.map(v=>`<td style="background:rgba(31,137,210,${.06+.62*v/peak})">${v}</td>`)
  return `<tr><th scope="row">${labels[i]}</th>${cells.join('')}${total(sum(row)-row[i])}</tr>`
 })
 const rx=labels.map((_,j)=>total(sum(z.matrix.map(row=>row[j]))-z.matrix[j][j]))
 return `<div id="heat"><table aria-label="源卡到目标卡的专家调用次数">
  <thead><tr><th>源 ↓ 目标 →</th>${labels.map(l=>'<th scope="col">'+l+'</th>').join('')}<th>远端发出</th></tr></thead>
  <tbody>${rows.join('')}</tbody>
  <tfoot><tr><th>远端收到</th>${rx.join('')}<td></td></tr></tfoot>
 </table></div>`
}

function showRouting(s,z){
 if(s.kind===0){
  const placement=s.layout?'E0、E'+s.p+' …':'E0 至 E'+(256/s.p-1)
  $('#routing').innerHTML=heading('专家路由热力图',s.p+' 张卡，每卡 '+256/s.p+' 个专家，GPU 0 部署 '+placement+'。')+
   routingTable(z)+
   metrics([['远端调用比例',(100*z.remote).toFixed(1)+'%'],['最忙端点每阶段调用量',z.peak.toLocaleString()+' 份'],['每阶段峰值流量',z.bytes/2**20+' MB']])
  return
 }
 const model=[
  null,
  ['张量并行归约',[s.p+' 个权重分片',s.n+' × 6144 部分和','Reduce-Scatter','All-Gather']],
  ['缓存迁移',['Prefill',s.n+' 个位置','48 层主缓存与 12 份索引键','Decode']],
  ['固定消息',['发送端',s.size+' KB','接收端']]
 ][s.kind]
 $('#routing').innerHTML='<h4>'+model[0]+'</h4>'+flow(model[1])+
  metrics([['通信轮数',z.rounds],['每轮消息',z.bytes/1024+' KB'],['单向总量',z.bytes*z.rounds/1024+' KB']])
}

function showDistribution(s,z){
 const lanes=n=>'<div class="strip">'+seq(16,i=>`<span class="${i<n?'on':''}">${i}</span>`).join('')+'</div>'
 $('#distribution').innerHTML=`
   <div class="actions"><button id="play">播放分发</button><button id="next">下一拍</button>
    <span id="tick"></span><span>蓝色为活动 Lane，每拍每路发送 16 B。</span>
   </div>
   <div id="lanes">
     <span>满宽 ×16</span>${lanes(16)}
     <span>当前 ×${s.lanes}</span>${lanes(s.lanes)}
     <span>数据块</span><div id="route" class="strip"></div>
   </div>
   ${metrics([['单向净带宽',z.bw+' GB/s'],['总序列化时间',z.serial.toFixed(3)+' μs'],['单轮临界消息量',(z.cross/1024).toFixed(2)+' KB']])}
   <p>在临界消息量处，序列化时间等于固定延迟与传播时间之和。</p>`
 let tick=0
 function step(){
  $('#tick').textContent='第 '+(tick+1)+' 拍'
  $('#route').innerHTML=seq(16,i=>'<span>'+(i<s.lanes?'B'+(tick*s.lanes+i):'')+'</span>').join('')
  tick=(tick+1)%Math.max(1,Math.floor(z.bytes/(16*s.lanes)))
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
 const ratio=100*z.time/z.total
 const stages=s.kind===0?[ratio/2,100-ratio,ratio/2]:[ratio,100-ratio]
 const name=s.kind===0?'分发 → 专家计算 → 结果返回':'通信 → 计算'
 $('#timeline').innerHTML=`
  <div class="key"><span>通信 ${z.time.toFixed(3)} μs</span><span>计算 ${s.compute} μs</span><small>${name}</small></div>
  <div class="bar">${stages.map(v=>`<i style="width:${v}%"></i>`).join('')}</div>
  ${metrics([['串行合计',z.total.toFixed(3)+' μs'],['通信占用',(z.time*s.freq/1e4).toFixed(1)+'%'],['串行请求上限',Math.floor(1e6/z.total)+' 次/秒']])}`
}

function showTraffic(s){
 const visible={hot:s.kind===0,layout:s.kind===0,n:s.kind!==3,size:s.kind===3,p:s.kind<2}
 for(const [key,show] of Object.entries(visible))$('#c'+key).style.display=show?'':'none'
 const z=traffic({...s,n:s.kind===3?s.size:s.n})
 showRouting(s,z)
 showDistribution(s,z)
 showTimeline(s,z)
 const axis=s.kind===3?'消息大小（KB）':'Token 数'
 $('#curve').innerHTML=heading('不同 Lane 数下的通信时间','横轴为'+axis+'（等距档位），纵轴为通信时间（μs）。')+chart
 const xs=options.traffic.find(([key])=>key===(s.kind===3?'size':'n'))[2]
 plot(xs,[4,8,16].map(lanes=>['×'+lanes,xs.map(n=>traffic({...s,n,lanes}).time)]),s.kind===3?'KB':'Token')
}

let timer
function render(){
 clearInterval(timer);timer=null
 if(mode==='signal')return showSignal(state)
 if(mode==='traffic')return showTraffic(state)
 const {lanes,baud,pam,eff}=state,b=lineRate(lanes,baud,pam,1)
 $('#result').innerHTML=`<h4>单向带宽与开销</h4>${metrics([['原始比特率',(8*b).toFixed(3)+' Gbps'],['有效带宽',(b*eff/100).toFixed(3)+' GB/s']])}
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
