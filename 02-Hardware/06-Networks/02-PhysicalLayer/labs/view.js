const mode=location.search.slice(1)||'signal', $=x=>document.querySelector(x)
const state={},colors=['#215cc2','#bf5108','#008269','#933eaa']
const options={
 signal:[['pam','调制','NRZ|PAM4',1],['tau','时间常数 / UI',[.25,.45,.65,.85,1.05],2],['snr','参考 SNR / dB',[8,12,16,20,24,28,32],3],['jitter','采样抖动 / UI',[0,.02,.04,.08,.12],2],...['FFE','CTLE','DFE','Retimer'].map((t,i)=>[i===3?'relay':t.toLowerCase(),t,'关闭|开启',+(i!==3)])],
 rate:[['lanes','Lane 数',[1,4,8,16],2],['baud','GBd',[25,32,53.125,56,112],2],['pam','调制','NRZ|PAM4',1],['eff','效率 / %',[70,80,90,92.1875,100*16/17,98,100],4]],
 traffic:[['kind','工作负载','MoE EP|Dense TP|KV Cache|固定消息',0],['p','并行度',[4,8,16],1],['n','Token 数',[64,128,256,512,1024,4096],2],['hot','热点 Token / %',[0,25,50,75,100],0],['layout','专家放置','连续|轮转',0],['lanes','有效 Lane',[4,8,16],1],['rate','净速率 / Gbps',[50,100,200],1],['fixed','每轮固定延迟 / μs',[0,.1,.5,1,2,5],2],['distance','距离 / m',[1,2,10,50,100],1],['compute','计算 / μs',[0,5,20,100,500],2],['freq','请求频率 / Hz',[10,100,500,1000,2000],3],['size','消息 / KB',[64,1024,4096,16384],2]]
}
$('h3').textContent={signal:'从发射波形到错误判决',rate:'单向链路带宽',traffic:'从模型分片到物理 Lane'}[mode]
for(const [key,title,values,index] of options[mode]){
 const l=document.createElement('label'),cat=typeof values==='string'
 l.id='c'+key;l.innerHTML=title+(cat?'<select>'+values.split('|').map(x=>'<option>'+x+'</option>').join('')+'</select>':`<strong></strong><input type=range min=0 max=${values.length-1}>`)
 $('#controls').append(l)
 const el=l.querySelector('input,select')
 if(cat)el.selectedIndex=index;else el.value=index
 function sync(){
  state[key]=cat?el.selectedIndex:values[el.value]
  if(!cat)el.setAttribute('aria-valuetext',l.querySelector('strong').textContent=String(+state[key].toFixed(4)))
 }
 sync();el.oninput=()=>{sync();render()}
}
const flow=arr=>'<div class="flow">'+arr.filter(Boolean).map(t=>'<span>'+t+'</span>').join(' → ')+'</div>'
function canvas(el,h){
 const w=el.clientWidth
 el.width=w*2;el.height=h*2
 const g=el.getContext('2d');g.scale(2,2);g.font='12px system-ui'
 return {g,w,h}
}
function plot(xs,series,label,log=false){
 const {g,w,h}=canvas($('#plot'),205),L=46,R=w-18
 const max=Math.max(...series.flatMap(s=>s[1]))||1
 const x=i=>L+(R-L)*i/(xs.length-1), y=v=>172-151*(log?(Math.log10(Math.max(v,1e-5))+5)/5:v/max)
 for(let i=0;i<=5;i++){
  g.fillStyle='#dee6ed';g.fillRect(L,21+i*30.2,R-L,1)
  g.fillStyle='#284055';g.fillText(log?'1e-'+i:Number((max*(1-i/5)).toPrecision(3)),0,25+i*30.2,44)
 }
 xs.forEach((v,i)=>g.fillText(v,x(i)-8,192))
 $('#legend').innerHTML=series.map(([name,ys],k)=>{
  g.strokeStyle=g.fillStyle=colors[k];g.lineWidth=2;g.beginPath()
  ys.forEach((v,i)=>{g.lineTo(x(i),y(v));g.fillRect(x(i)-3,y(v)-3,6,6)})
  g.stroke();return `<b style="color:${colors[k]}">${name}</b>`
 }).join('　')
 const el=$('#plot')
 let pos=0
 function show(i){pos=Math.max(0,Math.min(xs.length-1,i));$('output').textContent=label+' '+xs[pos]+' · '+series.map(([s,v])=>s+' '+Number(v[pos].toPrecision(4))).join(' / ')}
 el.onpointermove=e=>show(Math.round((e.offsetX-L)/(R-L)*(xs.length-1)))
 el.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();show(pos+(e.key==='ArrowRight'?1:-1))}}
 show(Math.max(0,xs.indexOf(log?state.snr:state.kind===3?state.size:state.n)))
}
const chart='<div id="legend"></div><canvas tabindex="0" aria-label="左右键读取曲线" id="plot"></canvas><output></output>'
function showSignal(s){
 const z=signal(s), first=z.bits.findIndex((v,i)=>v!==z.rx[i]),start=Math.max(0,Math.min(16320,first-16))
 const grid=a=>'<div class="grid" style="grid-template-columns:repeat(16,1fr)">'+a.slice(start,start+64).map((v,i)=>'<span style="'+(z.bits[start+i]!==z.rx[start+i]?'background:#ffc3be':'')+'">'+v+'</span>').join('')+'</div>'
 const path=[s.ffe&&'TX FFE','Channel',s.ctle&&'CTLE',s.dfe&&'DFE','Decision']
 $('#result').innerHTML=flow([s.pam?'PAM4':'NRZ',...path,...(s.relay?['Retimer TX',...path]:[])])+`<strong>${z.symbols} 个错误符号 · ${z.errors} / 16384 bit · BER ${z.ber.toPrecision(3)}</strong>
 <section>末段前 16 UI 与折叠眼图 · 归一化幅度 ±2 · 每眼窗 2 UI<div id="eyes">${['TX','Channel + noise','Decision input'].map(t=>'<div>'+t+'<canvas></canvas><canvas></canvas></div>').join('')}</div></section>
 <section>TX / RX · 从 bit ${start} 起，红色标出差异${grid(z.bits)}${grid(z.rx)}</section>
 BER 随参考 SNR 变化 · 零错误绘在底线${chart}`
 document.querySelectorAll('#eyes canvas').forEach((el,i)=>{
  const k=i>>1,eye=i%2,{g,w,h}=canvas(el,eye?145:78),a=z.eyes[k],n=eye?48:384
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
function showTraffic(s){
 for(const key of ['hot','layout','n','size','p'])$('#c'+key).style.display=(key==='p'?s.kind<2:key==='size'?s.kind===3:key==='n'?s.kind!==3:!s.kind)?'':'none'
 const cfg={...s,n:s.kind===3?s.size:s.n},z=traffic(cfg),p=s.p
 const peak=Math.max(...z.matrix.flat(),1)
 const map=s.kind===0?flow(['Router',p+' GPUs · '+256/p+' experts/GPU',s.layout?'E0, E'+p+' … → GPU 0':'E0–E'+(256/p-1)+' → GPU 0','Dispatch','Combine']):
 s.kind===1?flow([p+' weight shards',s.n+' × 6144','Ring All-Reduce']):flow(s.kind===2?['Prefill','48 KV + 12 index','Decode']:['TX',s.size+' KB','RX'])
 const heat=s.kind?'':`源 GPU ↓ / 目标 GPU → · 格内为专家调用数，含本地
 <div id="heat"><div class="grid" style="min-width:${(p+1)*46}px;grid-template-columns:repeat(${p+1},1fr)">${['',...seq(p,i=>'G'+i)].map(t=>'<b>'+t+'</b>').join('')}${z.matrix.map((row,i)=>'<b>G'+i+'</b>'+row.map(v=>`<span style="background:rgba(31,137,210,${.07+.7*v/peak})">${v}</span>`).join('')).join('')}</div></div>远端 ${(100*z.remote).toFixed(1)}% · 最忙单向端点 ${z.peak} 份 / 阶段`
 const lanes=n=>'<div class="bar">'+seq(16,i=>`<div class="lane ${i<n?'on':''}">${i}</div>`).join('')+'</div>'
 const ratio=z.total?100*z.time/z.total:0
 $('#result').innerHTML=map+heat+`<section>满宽与当前宽度 · 蓝色为活动 Lane${lanes(16)}${lanes(s.lanes)}
 <button id="next">下一拍</button> <button id="play">播放分发</button><div id="route"></div></section>
 <strong>${z.bw} GB/s · ${z.rounds} 轮 × ${(z.bytes/1024).toFixed(2)} KB · 序列化 ${z.serial.toFixed(3)} μs</strong>
 <div>每轮固定与传播时间等于序列化时间时，消息为 ${(z.cross/1024).toFixed(2)} KB</div>
 <section>蓝色通信 ${z.time.toFixed(3)} μs · 橙色计算 ${s.compute} μs · 串行合计 ${z.total.toFixed(3)} μs
 <div class="bar">${(s.kind===0?[ratio/2,100-ratio,ratio/2]:[ratio,100-ratio]).map((v,i)=>`<i style="width:${v}%;background:${i===1?'#f9b657':'#287ccd'}"></i>`).join('')}</div>
 通信占用 ${(z.time*s.freq/1e4).toFixed(1)}% · 每秒最多 ${Math.floor(1e6/z.total)} 次串行请求</section>
 通信时间 / μs · 横轴为${s.kind===3?'KB':'Token 数'}（离散档位）${chart}`
 let tick=0
 function step(){
  $('#route').innerHTML=seq(s.lanes,i=>'<span>B'+(tick*s.lanes+i)+' → L'+i+'</span>').join('')
  tick=(tick+1)%Math.max(1,Math.floor(z.bytes/(16*s.lanes)))
 }
 step();$('#next').onclick=step
 $('#play').onclick=e=>{if(timer){clearInterval(timer);timer=null}else timer=setInterval(step,550);e.target.textContent=timer?'暂停':'播放分发'}
 const xs=options.traffic[s.kind===3?11:2][2]
 plot(xs,[4,8,16].map(lanes=>['×'+lanes,xs.map(n=>traffic({...s,n,lanes}).time)]),s.kind===3?'KB':'Token')
}
let timer
function render(){
 clearInterval(timer);timer=null
 if(mode==='signal')return showSignal(state)
 if(mode==='traffic')return showTraffic(state)
 const {lanes,baud,pam,eff}=state,b=lineRate(lanes,baud,pam,1)
 $('#result').innerHTML=`<strong>${(8*b).toFixed(3)} Gbps → ${(b*eff/100).toFixed(3)} GB/s</strong><div class="bar"><i style="width:${eff}%"></i><i style="background:#f9b657;width:${100-eff}%"></i></div>蓝色有效 · 橙色开销 ${(100-eff).toFixed(2)}% · 达到 100 GB/s 需要 ${Math.ceil(100*lanes/(b*eff/100)-1e-9)} 条同速 Lane`
}
render()
let last=0
new ResizeObserver(()=>{
 const main=$('main')
 if(last!==main.clientWidth){last=main.clientWidth;render()}
 if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+4)+'px'
}).observe($('main'))
