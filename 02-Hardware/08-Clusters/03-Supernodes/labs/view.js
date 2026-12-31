const $=s=>document.querySelector(s), first=!!$('#map-lab')
const base=first?SN.defaults:SN.scaling, o={...base}
const green='#147c67',blue='#386abd',amber='#dc812b',purple='#8952ae',slate='#516978'
const fmt=(a,n=2)=>a.toFixed(n), sum=a=>a.reduce((p,x)=>p+x,0)
const bandwidth=[50,100,200,400,800]
function control(key,name,values,text){
  const lab=document.createElement('label'),select=!!text
  lab.innerHTML=name+(select?'<select>'+text.map(s=>'<option>'+s+'</option>').join('')+'</select>':
    '<output></output><input type="range" min="0" max="'+(values.length-1)+'">')
  $('#controls').append(lab)
  const el=lab.querySelector('input,select')
  el.id=key;el.setAttribute('aria-label',name)
  if(select)el.selectedIndex=values.indexOf(o[key]);else el.value=values.indexOf(o[key])
  const update=()=>{
    o[key]=values[select?el.selectedIndex:+el.value]
    if(!select){
      lab.querySelector('output').textContent=o[key]
      el.setAttribute('aria-valuetext',String(o[key]))
    }
  }
  update();el.oninput=()=>{update();render()}
}
function controls(){
  $('#controls').replaceChildren()
  control('D','每域卡数',first?SN.domains:SN.sizes)
  control('b','每卡活跃序列 b',SN.batches)
  if(first){
    control('ep','EP 组大小',[32,64,128])
    control('place','专家放置',['near','random'],['按亲和性连续放置','随机等容量放置'])
  }else{
    control('layout','两组 EP256',['packed','striped'],['连续分组','奇偶交错'])
    control('stages','交换结构',[1,2],['单级理想交换','两级，8 卡一叶'])
    control('up','域内单向 GB/s',bandwidth)
    control('out','跨域单向 GB/s',[12.5,25,50,100])
    control('cut','二分及叶上行比例',[.125,.25,.5,.75,1])
    control('bytes','激活字节 / 元素',[1,2,4],['1 B','2 B','4 B'])
    control('hot','热点 token 占比',[0,.01,.025,.05,.1,.2])
    control('fault','故障注入',['none','link','switch'],['健康','卡 0 一条链路失效','域 0 一条交换平面失效'])
    control('slo','TPOT 预算 (ms)',[15,20,23,25,30,40,50,75,100])
  }
}
function legend(names,colors){
  return '<div class="legend">'+names.map((v,i)=>'<span><i style="background:'+colors[i]+'"></i>'+v+'</span>').join('')+'</div>'
}
function bar(values,colors,max=sum(values)){
  return '<div class="bar">'+values.map((v,i)=>'<div style="width:'+v/max*100+'%;background:'+colors[i]+'"></div>').join('')+'</div>'
}
function row(label,v,s){return '<div class="row"><span>'+label+'</span>'+v+'<span>'+s+'</span></div>'}
// Discrete x for hardware/batch sweeps. TPOT uses actual numeric positions.
function line(title,xs,ys,labels,unit,selected,numeric=false,guide=0){
  const div=document.createElement('div');div.className='line'
  $('#results').append(div)
  const W=Math.max(div.clientWidth,240),H=192,l=52,r=W-24,t=14,b=153
  const max=unit==='%'?100:(Math.max(...ys.flat())*1.06||1)
  const x=i=>l+(r-l)*(numeric?xs[i]/Math.max(...xs):i/(xs.length-1))
  const y=v=>b-(b-t)*v/max
  const colors=[green,blue,amber,purple]
  const label=(a,c,v,align='middle')=>'<text x="'+a+'" y="'+c+'" font-size="11" text-anchor="'+align+'" fill="'+slate+'">'+v+'</text>'
  let g=''
  for(let i=0;i<=4;i++){
    const h=y(max*i/4)
    g+='<path d="M'+l+' '+h+'H'+r+'" stroke="#dee5ea"/>'+label(l-6,h+4,Number((max*i/4).toPrecision(3)),'end')
    if(numeric)g+=label(l+i*(r-l)/4,b+21,fmt(i*Math.max(...xs)/4,1))
  }
  if(!numeric)xs.forEach((v,i)=>g+=label(x(i),b+20,v))
  if(guide&&guide<=Math.max(...xs)){
    const a=l+(r-l)*guide/Math.max(...xs)
    g+='<path d="M'+a+' 10V'+b+'" stroke="'+amber+'" stroke-dasharray="4 4"/>'+label(a,10,'SLO')
  }
  ys.forEach((s,j)=>{
    g+='<polyline stroke-width="2.3" fill="none" stroke="'+colors[j]+'" points="'+s.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
    s.forEach((v,i)=>g+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===selected?5:3)+'" fill="'+colors[j]+'"/>')
  })
  div.innerHTML='<h4>'+title+'</h4>'+legend(labels,colors)+'<svg tabindex="0" role="slider" aria-label="'+title+'" aria-valuemin="0" aria-valuemax="'+(xs.length-1)+'" viewBox="0 0 '+W+' '+H+'">'+g+'<line y1="9" y2="156" stroke="#5a717b" stroke-dasharray="3 4"/></svg><output></output>'
  const svg=div.querySelector('svg')
  let idx=selected
  function read(i){
    idx=Math.max(0,Math.min(xs.length-1,i))
    const q=svg.querySelector('line')
    for(const a of ['x1','x2'])q.setAttribute(a,x(idx))
    const s=(numeric?'b = '+SN.batches[idx]+'，TPOT '+fmt(xs[idx])+' ms':(first?'b = ':'D = ')+xs[idx])+'　'+ys.map((v,j)=>labels[j]+' '+fmt(v[idx],3)).join(' · ')+' '+unit
    div.querySelector('output').textContent=s
    svg.setAttribute('aria-valuenow',idx);svg.setAttribute('aria-valuetext',s)
  }
  svg.onpointermove=e=>{
    const pos=e.clientX-svg.getBoundingClientRect().left
    read(xs.reduce((p,v,i)=>Math.abs(x(i)-pos)<Math.abs(x(p)-pos)?i:p,0))
  }
  svg.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();read(idx+(e.key==='ArrowLeft'?-1:1))}}
  svg.onpointerleave=()=>read(selected);read(selected)
}
function mapping(){
  const {D,b,ep}=o, tr=SN.trace(o), rows=SN.domains.map(D=>SN.map({...o,D},tr))
  const cur=rows.find(v=>v.D===D),m=cur.totals.map(v=>v/2**20)
  const palette=[amber,green,blue]
  $('#results').innerHTML='<div class="note">128 卡 · '+128/ep+' 个 EP 组 · 每卡 '+tr.per+' 个路由专家 / 层 · 每卡路由权重 '+fmt(SN.X*2*48*tr.per/1e9)+' GB<br>单层往返 '+sum(m)+' MB　跨域 '+fmt(m[2])+' MB（'+fmt(m[2]/sum(m)*100)+'%）　通信 '+fmt(cur.ms,4)+' ms</div>'+
  '<div class="pair"><div><h4>专家权重 → 物理卡</h4><canvas id="map" tabindex="0" aria-label="按方向键选择卡号" width="512" height="512"></canvas><small>从 0 到 127，逐行每行 8 卡。色块按专家原属的 8 卡亲和组着色，蓝框为通信域。</small><output id="read"></output></div>'+
  '<div><h4>Dispatch 流量矩阵</h4><canvas id="traffic" width="512" height="512"></canvas><small id="heat"></small></div></div>'+
  '<h4>单层往返流量 (MB) · 末列为跨域量</h4>'+legend(['本卡 '+fmt(m[0]),'域内异卡 '+fmt(m[1]),'跨域 '+fmt(m[2])],palette)+
  rows.map(v=>row(v.D+' 卡',bar(v.totals,palette),fmt(v.totals[2]/2**20))).join('')+
  '<small>每点同一批 token，通信时间不计本卡。曲线横轴为每卡 b，按倍增档位排列，悬停或用左右键读数。</small>'
  const a=$('#map'),ctx=a.getContext('2d'),heat=$('#traffic').getContext('2d')
  const max=Math.max(...tr.matrix.map(r=>Math.max(...r)))
  const owners=Array.from({length:ep},()=>[])
  tr.order.forEach((v,e)=>owners[Math.floor(v/tr.per)].push(e))
  for(let i=0;i<128;i++){
    owners[i%ep].forEach((e,j)=>{
      ctx.fillStyle='hsl('+(149+Math.floor(e/(8*tr.per))*79)%360+' 46% 58%)'
      ctx.fillRect(i%8*64+5+j*54/tr.per,Math.floor(i/8)*32+4,54/tr.per,24)
    })
    for(let j=0;j<128;j++){
      const v=Math.floor(i/ep)===Math.floor(j/ep)?tr.matrix[i%ep][j%ep]:0
      heat.fillStyle='hsl(166 67% '+(97-73*Math.sqrt(v/max))+'%)'
      heat.fillRect(j*4,i*4,4,4)
    }
  }
  for(let i=0;i<128;i+=D){
    ctx.strokeStyle=heat.strokeStyle=blue;ctx.lineWidth=3;heat.lineWidth=2
    ctx.strokeRect(2,i*4+2,508,D*4-4);heat.strokeRect(i*4+1,i*4+1,D*4-2,D*4-2)
  }
  $('#heat').textContent='纵轴源卡，横轴目标卡，均为 0–127。浅至深为 0–'+max*12+' KB（平方根色阶）。蓝框外需要跨域。'
  let rank=0
  function read(i){rank=Math.min(127,Math.max(0,i));$('#read').textContent='卡 '+rank+' · EP 组 '+Math.floor(rank/ep)+' · 专家 '+owners[rank%ep].join(', ')}
  a.onpointermove=e=>read(Math.floor(e.offsetY*16/a.clientHeight)*8+Math.floor(e.offsetX*8/a.clientWidth))
  a.onkeydown=e=>{const dx={ArrowLeft:-1,ArrowRight:1,ArrowUp:-8,ArrowDown:8}[e.key];if(dx){e.preventDefault();read(rank+dx)}}
  read(0)
  const series=SN.domains.map(()=>[])
  for(const b of SN.batches){
    const t=SN.trace({...o,b})
    SN.domains.forEach((D,i)=>series[i].push(SN.map({...o,D,b},t)))
  }
  const names=SN.domains.map(D=>D+' 卡域')
  line('单层通信时间 (ms)  · 每卡 b',SN.batches,series.map(s=>s.map(x=>x.ms)),names,'ms',SN.batches.indexOf(b))
  line('通信阶段等效吞吐 (百万 token/s)  · 每卡 b',SN.batches,series.map(s=>s.map(x=>x.rate/1e6)),names,'百万 token/s',SN.batches.indexOf(b))
}
function scaling(){
  const {D,b,stages,slo,fault}=o, data=SN.sizes.map(D=>SN.scale({...o,D}))
  const healthy=SN.sizes.map(D=>SN.scale({...o,D,fault:'none'}))
  const i=SN.sizes.indexOf(D), now=data[i],ref=Math.max(...healthy.map(v=>v.rate))
  const colors=[amber,green,blue,purple,slate,'#99b7c2']
  const parts=['local','inside','outside','wait','expert','other']
  const name=['本卡','域内异卡','跨域','争用等待','专家计算','其余服务']
  function state(f,v,title){
    const multi=stages===2&&D>8
    const lanes=bad=>Array.from({length:4},(_,j)=>'<i style="flex:1;background:'+(bad&&j===3?'#b44':green)+';height:7px"></i>').join('')
    return '<div><h4>'+title+' · '+fmt(v.ms,3)+' ms</h4><div class="topo"><b>GPU 0</b><span>'+lanes(f==='link')+'</span><b>'+(multi?'Leaf × '+D/8:'Access')+'</b><span>'+lanes(f==='switch')+'</span><b>'+(multi?'Spine':'Fabric')+'</b></div><small>卡 0 注入 '+o.up*(f==='link' ? .75 : 1)+' GB/s　单向二分 '+fmt(v.cap,1)+' GB/s</small></div>'
  }
  $('#results').innerHTML='<div class="note">512 卡 · '+512/D+' 个域 · 每域 '+(o.layout==='packed'&&D<512?D+' 张同组卡':'两组各 '+D/2+' 卡')+'<br>TPOT '+fmt(now.ms,3)+' ms　吞吐 '+Math.round(now.rate).toLocaleString()+'　Goodput '+Math.round(now.good).toLocaleString()+' token/s</div>'+
    '<div class="pair">'+state('none',healthy[i],'健康对照')+state(fault,now,'当前配置')+'</div><small>域 0 的等效容量，四条并行通道中红色表示失效。单级只计交换矩阵，8 卡域不经过 Spine。</small>'+
    '<h4>每步时间分解 (ms)</h4>'+bar(parts.map(k=>now[k]),colors)+legend(parts.map((k,i)=>name[i]+' '+fmt(now[k],3)),colors)+
    '<small>曲线可悬停或用左右键读数。归一化分母为同一 b、同一带宽下各域规模中最高的健康吞吐（不筛 SLO）。</small>'
  line('归一化 Goodput (%)  · 域规模（倍增）',SN.sizes,[data,healthy].map(s=>s.map(v=>v.good/ref*100)),['当前','健康'],'%',i)
  const sweep=SN.batches.map(b=>SN.scale({...o,b}))
  line('吞吐 (千 token/s)  · TPOT (ms)',sweep.map(x=>x.ms),[sweep.map(x=>x.rate/1000)],['原始吞吐'],'千 token/s',SN.batches.indexOf(b),true,slo)
  const panel=document.createElement('div')
  panel.innerHTML='<h4>带宽  · 域规模 · Goodput (千 token/s)</h4><small>行是域内单向 GB/s，列是每域卡数。橙框为当前工作点，浅灰表示超过预算。</small>'
  const grid=bandwidth.map(up=>SN.sizes.map(D=>SN.scale({...o,D,up}).good/1000))
  const max=Math.max(1,...grid.flat())
  panel.innerHTML+='<table><tr><th>GB/s</th>'+SN.sizes.map(v=>'<th>'+v+'</th>').join('')+'</tr>'+grid.map((r,j)=>'<tr><th>'+bandwidth[j]+'</th>'+r.map((v,k)=>'<td class="'+(k===i&&o.up===bandwidth[j]?'active':'')+'" style="background:'+(v?'hsl(169 46% '+(94-v/max*66)+'%)':'#f2f4f5')+';color:'+(v/max>.65?'white':'#14333c')+'">'+Math.round(v)+'</td>').join('')+'</tr>').join('')+'</table>'
  $('#results').append(panel)
}
function render(){first?mapping():scaling()}
$('#reset').onclick=()=>{Object.assign(o,base);controls();render()}
let width=0
controls()
new ResizeObserver(()=>{
  const el=$('main')
  if(el.clientWidth!==width){width=el.clientWidth;render()}
  if(window.frameElement)window.frameElement.style.height=Math.ceil(el.getBoundingClientRect().height+3)+'px'
}).observe($('main'))
