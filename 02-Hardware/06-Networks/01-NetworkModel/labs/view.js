const $=id=>document.getElementById(id)
const page=document.querySelector('main').dataset.page
const isDense=page==='timeline'
const isState=page==='state'
const initial=()=>({clip:+new URLSearchParams(location.search).has('video'),variant:0,
  batch:1,n:cfg.N,p:cfg.p,b:2,context:cfg.contexts.indexOf(cfg.N),format:0,bw:isState?cfg.handoffBW:cfg.bw,alpha:isDense?cfg.alpha:0,
  pre:cfg.preBudget,dec:cfg.decBudget,replica:0,up:100,out:200,stripe:0})
let state=initial()
const MB=2**20,GB=2**30
const fmt=(x,d=2)=>+x.toFixed(d)
const size=x=>x>=GB?fmt(x/GB)+' GB':x>=MB?fmt(x/MB)+' MB':fmt(x/1024)+' KB'
const stat=(title,value,cls='')=>'<div class="stat">'+title+'<b class="'+cls+'">'+value+'</b></div>'
function options(key,titles){
  return '<div class="pair">'+titles.map((t,i)=>'<button data-key="'+key+'" data-i="'+i+'" aria-pressed="'+(state[key]===i)+'">'+t+'</button>').join('')+'</div>'
}
function range(key,title,values,unit=''){
  const i=values.indexOf(state[key])
  const label=document.createElement('label')
  label.innerHTML='<span>'+title+'</span><span class="reading"></span><input type="range" id="'+key+'" min="0" max="'+(values.length-1)+'" value="'+i+'">'
  const input=label.lastChild
  function update(){
    const x=values[+input.value]
    state[key]=x
    label.querySelector('.reading').textContent=x+' '+unit
    input.setAttribute('aria-valuetext',x+' '+unit)
  }
  update()
  input.oninput=()=>{update();render()}
  return label
}
function select(key,title,items){
  const label=document.createElement('label')
  label.innerHTML=title+'<select id="'+key+'">'+items.map(([v,t])=>'<option value="'+v+'" '+(state[key]===v?'selected':'')+'>'+t+'</option>').join('')+'</select>'
  label.lastChild.onchange=e=>{state[key]=+e.target.value;render()}
  return label
}
function controls(){
  const {variant,clip}=state
  if(isState){
    $('tabs').innerHTML=options('context',cfg.contexts.map(n=>n/1024+'K'))+
      options('format',['BF16 KV','FP8 KV'])
    $('controls').replaceChildren(range('bw','有效带宽',ranks(40).map(i=>10*(i+1)),'GB/s'))
    render()
    return
  }
  const alpha=range('alpha',isDense?'单次归约固定开销 α':'整轮固定开销 α',ranks(21),'μs')
  if(isDense){
    $('tabs').innerHTML=options('variant',['Prefill','Decode'])+'<span>LLMSys-50B · Ring</span>'
    $('controls').replaceChildren(range('bw','有效带宽 <math><msub><mi>B</mi><mi>eff</mi></msub></math>',ranks(40).map(i=>10*(i+1)),'GB/s'),alpha)
    $('more').textContent='batch size、序列长度、分片与预算'
    $('inputs').replaceChildren(range('batch','batch size',[1,2,4,8,16,32,64,128]),
      ...(variant?[]:[range('n','序列长度',[128,512,1024,2048,4096,8192,16384,32768])]),
      range('p','TP size',[2,4]),select('b','传输格式',[[2,'BF16'],[1,'FP8']]),
      select('replica','GDN',[[0,'按 head 切分'],[1,'完整复制']]),
      variant?range('dec','每步示例预算',[0.5,1,1.5,2,3,5,10],'ms'):range('pre','示例预算',[5,10,20,40,80,160,320],'ms'))
  }else{
    $('tabs').innerHTML=options('clip',['MoE','视频 DiT'])+options('variant',clip?['全局','局部窗口']:['均匀路由','专家热点'])
    $('controls').replaceChildren(range('up','端点带宽',[25,50,100,150,200,250,400,800],'GB/s'),
      range('out','域间单向带宽',[25,50,100,150,200,250,400,800],'GB/s'))
    $('more').textContent=clip?'设备放置与固定开销':'分发格式、设备放置与固定开销'
    $('inputs').replaceChildren(
      ...(clip?[]:[select('b','分发格式',[[2,'BF16'],[1,'FP8（仅载荷）']])]),
      select('stripe','域 A / 域 B',[[0,'01 / 23'],[1,'02 / 13']]),alpha)
  }
  render()
}
$('tabs').onclick=e=>{
  const {key,i}=e.target.dataset
  if(!key)return
  if(key==='clip'&&state.clip!==+i)state.variant=0
  state[key]=+i
  controls()
  $('tabs').querySelector('[data-key="'+key+'"][data-i="'+i+'"]').focus({preventScroll:true})
}
$('reset').onclick=()=>{state=initial();controls()}
const blue='#779ed1',orange='#d39a45',green='#61a189',ink='#254465'
// Draw.io and both SVGs share the same stroke and type scale, in diagram units.
const style=cfg.style
const {title,label,note}=style
const svg=(w,h,desc,s,top=0)=>'<svg role="img" aria-label="'+desc+'" viewBox="0 '+top+' '+w+' '+(h-top)+'">'+s+'</svg>'
const txt=(x,y,t,f=label,c=ink,b=500)=>'<text x="'+x+'" y="'+y+'" font-size="'+f+'" fill="'+c+'" text-anchor="middle" font-weight="'+b+'">'+t+'</text>'
const rect=(x,y,w,h,c,stroke='none',r=5,sw=style.box)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" stroke="'+stroke+'" rx="'+r+'" stroke-width="'+sw+'"/>'
const path=(d,c,w=style.line,fill='none')=>'<path d="'+d+'" fill="'+fill+'" stroke="'+c+'" stroke-width="'+w+'"/>'
// Only the translucent band encodes volume. Keep line weights and arrowheads fixed.
function arrow(x,y,X,Y,band,c){
  const a=Math.atan2(Y-y,X-x)*180/Math.PI,l=Math.hypot(X-x,Y-y),t=style.tip
  const shaft='M0 0H'+(l-t)
  return '<g transform="translate('+x+' '+y+') rotate('+a+')">'+
    '<g opacity=".26">'+path(shaft,c,style.line+band)+'</g>'+path(shaft,c)+
    path('M'+l+' 0l-'+t+' '+t*.65+'v-'+t*1.3+'Z','none',0,c)+'</g>'
}
// Native MathML keeps the live shape legible at the surrounding text size.
const dims=(...axes)=>axes.map(n=>'<mn>'+n+'</mn>').join('<mo>×</mo>')
function showDense(){
  const {variant,p,b,alpha}=state,budget=variant?state.dec:state.pre
  const phases=[state.pre,state.dec].map((budget,decode)=>reduction({...state,decode,budget}))
  const z=phases[variant]
  const fixed=100*alpha/z.us,w=560/p,band=Math.min(style.tip,Math.log2(1+z.volume/16384)*.52)
  const shape='<div class="shape"><math><msub><mi>Y</mi><mi>i</mi></msub><mo>:</mo>'+dims(z.rows,cfg.H)+'</math>'+
    '<span>'+(b===2?'BF16':'FP8')+' · 每卡 '+cfg.M/p+' 个 FFN 通道</span></div>'
  let s=''
  for(let i=0;i<p;i++){
    const x=i*w+5,c=x+w/2
    s+=rect(x+5,31,w-10,85,'#eff5fc',blue,8)+txt(c,52,'GPU '+i,title,ink,600)
    const bars=Math.min(7,1+Math.ceil(Math.log2(z.rows)/2))
    for(let k=0;k<bars;k++)s+=rect(x+20,104-k*7,w-40,5,blue,'none',1)
    s+=arrow(c,116,c,144,band,orange)+arrow(c,187,c,211,band,green)
    s+=rect(x+5,211,w-10,32,'#e2f2eb',green)+txt(c,233,'归约结果',label,'#24674c')
  }
  s+=rect(10,144,550,43,'#fceccc',orange,8)+txt(285,171,'Scale-Up · AllReduce · 每卡发、收各 '+size(z.volume),title,'#90581c',650)
  $('plot').innerHTML=shape+svg(570,250,'FFN 分片与输出归约',s,26)+timeline(phases)
  $('result').innerHTML='<div class="stats">'+stat('逻辑张量',size(z.size))+stat('固定开销占比',fmt(fixed,1)+'%')+
    stat(z.count+' 次串行',z.stage.toFixed(3)+' ms')+stat('示例预算 '+budget+' ms',z.stage<=budget?'预算内':'超出预算',z.stage<=budget?'good':'bad')+'</div>'+
    '<div class="row"><span>单次归约 '+fmt(z.us,3)+' μs</span><span>'+
    (Number.isFinite(z.required)?'至少 '+fmt(z.required,2)+' GB/s':'固定开销已用尽预算')+'</span></div>'
}
// Each row has its own microsecond scale. The budget line stays at 80%
// until an overrun needs more space. Neither segment is rounded for layout.
function timeline(phases){
  const legend='<div class="row"><span><i class="dot fixed"></i> 固定开销　<i class="dot"></i> 数据传输</span><span>┆ 单次预算</span></div>'
  return '<div class="timeline">'+legend+phases.map((z,i)=>{
    const scale=100/Math.max(1.25*z.window,z.us)
    const phase=i?'Decode':'Prefill'
    return '<div class="phase'+(state.variant===i?' current':'')+'">'+
      '<div class="row"><strong>'+phase+'</strong><span class="'+(z.us>z.window?'bad':'')+'">'+
      fmt(z.us,3)+' / '+fmt(z.window,4)+' μs</span></div>'+
      '<div class="track" aria-hidden="true"><i class="fixed" style="width:'+scale*state.alpha+'%"></i>'+
      '<i class="transfer" style="width:'+scale*z.transfer+'%"></i>'+
      '<i class="deadline" style="left:'+scale*z.window+'%"></i></div></div>'
  }).join('')+'</div>'
}
function showState(){
  const n=cfg.contexts[state.context], b=state.format?1:2
  const z=stateTransfer({n,b,bw:state.bw})
  const mb=x=>x/MB+' MB'
  // One stripe per 1024 tokens. Compress only the width when changing KV precision.
  let kv='',gdn=''
  for(let i=0;i<2;i++){
    const x=10+74*i
    kv+=txt(x+32,14,i?'V':'K',note)
    for(let j=0;j<n/1024;j++)kv+=rect(x,19+j*5,64*b/2,4,blue,'none',1)
  }
  for(let i=3;i>=0;i--)gdn+=rect(40-4*i,4+4*i,91,49,'#b3d8c5',green,0,style.detail)
  for(let i=1;i<7;i++)gdn+=path('M'+(40+13*i)+' 4v49',green,style.grid)
  for(let i=1;i<4;i++)gdn+=path('M40 '+(4+i*12.25)+'h91',green,style.grid)
  for(let i=0;i<cfg.slots;i++)gdn+=rect(29+i*27,78,21,16,green,'none',2)
  const card=(name,desc,graphic,caption,bytes)=>'<div><strong>'+name+'</strong><small>'+desc+'</small>'+
    svg(158,102,desc,graphic)+'<small>'+caption+'</small><b>'+mb(bytes)+'</b></div>'
  const capacity=cfg.fixed+Math.max(...cfg.contexts)*cfg.kv
  $('plot').innerHTML='<div class="memory">'+
    card(cfg.gqa+' 层 GQA','每 1K 一行',kv,(b===2?'BF16':'FP8')+' · '+size(z.kv/n)+'/token',z.kv)+
    card(cfg.gdn+' 层 GDN','递归矩阵与卷积缓存',gdn,mb(cfg.recurrent)+' + '+mb(cfg.history),z.fixed)+'</div>'+
    '<div class="track capacity" aria-label="蓝色为 GQA，绿色为 GDN，满刻度 '+mb(capacity)+'">'+
    '<i style="background:'+blue+';width:'+100*z.kv/capacity+'%"></i>'+
    '<i style="background:'+green+';width:'+100*z.fixed/capacity+'%"></i></div>'+
    '<div class="row"><span>0 MB</span><span>单序列交接量</span><span>'+mb(capacity)+'</span></div>'
  $('result').innerHTML='<div class="stats">'+stat('总交接量',mb(z.live))+
    stat('传输耗时下界',z.ms.toFixed(3)+' ms')+stat('最低有效带宽',z.required.toFixed(2)+' GB/s')+
    stat('示例预算 '+cfg.handoffBudget+' ms',z.ms>cfg.handoffBudget?'必超时':'下界未超时',z.ms>cfg.handoffBudget?'bad':'good')+'</div>'
}
function planes(z){
  const colors=['#79a6e2','#74b995','#ad92d9','#e2ab5c']
  const [t,h,w]=cfg.shape
  const shape='<div class="shape"><math><msub><mi>N</mi><mi>v</mi></msub><mo>=</mo>'+dims(t,h,w)+
    '<mo>=</mo><mn>'+z.vid.n.toLocaleString('en-US')+'</mn></math> 个视频 token</div>'
  let s=''
  for(let i=0;i<4;i++){
    const n=z.vid.owners.filter(a=>a===i).length,c=colors[i],x=150*i+10
    for(let j=n-1;j>=0;j--){
      const a=x+5*j,y=65-5*j
      s+=rect(a,y,92,52,'white',c,0,style.detail)+rect(a,y,92,52,c+'44','none',0)
    }
    for(let j=1;j<=3;j++)s+=path('M'+(x+23*j)+' 65v52M'+x+' '+(65+13*j)+'h92',c,style.grid)
    s+=txt(x+46,138,'G'+i+' · '+n+' 片',label)
    for(let k=i+1;k<4;k++)if(z.m[i][k]) {
      const X=x+46,Y=X+150*(k-i),b=148+37*(k-i)
      s+=path('M'+X+' 148 Q'+(X+Y)/2+' '+b+' '+Y+' 148',orange)
    }
  }
  return shape+svg(600,state.variant?178:212,'时间维切分与双向 KV 依赖',s,22)
}
function heat(z){
  const mb=x=>fmt(x/MB,1),max=Math.max(...z.m.flat())
  let s=txt(148,16,'接收端 · MB',label)+txt(267,38,'发送',note)+txt(23,38,'源',note)
  z.m.forEach((row,i)=>{
    const y=49+46*i
    s+=txt(24,y+25,'G'+i)+txt(67+54*i,38,'G'+i)
    row.forEach((v,j)=>{
      const ratio=v/max
      const c=!v?'#edf0f3':ratio>.8&&state.variant&&!state.clip?'#b64e40':ratio>.5?'#f4c47d':'#dfedfb'
      s+=rect(42+54*j,y,50,42,c)+txt(67+54*j,y+27,mb(v),label,c==='#b64e40'?'white':ink,650)
    })
    s+=txt(277,y+27,mb(z.tx[i]),label)
    s+=txt(67+54*i,252,mb(z.rx[i]),label,z.rx[i]===Math.max(...z.rx)?'#aa432e':ink,700)
  })
  return svg(308,265,'行是发送卡，列是接收卡。单位 MB。',s+txt(21,252,'收',label))
}
function network(z){
  const band=v=>style.tip*Math.sqrt(v/(state.clip?z.vid.n*2*cfg.videoH*4:24*MB))
  let s=''
  for(let i=0;i<2;i++){
    const y=5+161*i,[a,b]=z.groups[i]
    s+=rect(2,y,300,94,'#f3f7fc',blue,9,style.group)+txt(152,y+19,'Scale-Up '+(i?'B':'A'),label)
    for(let j=0;j<2;j++){
      const x=14+j*201,g=z.groups[i][j],busy=Math.max(z.tx[g],z.rx[g])===z.peak
      s+=rect(x,y+28,75,52,busy?'#fff1da':'#deebfa',busy?orange:blue)+txt(x+37,y+49,'G'+g,label,ink,650)
      s+=txt(x+37,y+68,'收 '+fmt(z.rx[g]/MB,1),note)
    }
    if(z.m[a][b])s+=arrow(90,y+41,214,y+41,band(z.m[a][b]),green)
    if(z.m[b][a])s+=arrow(214,y+65,90,y+65,band(z.m[b][a]),green)
    if(z.cuts[i])s+=arrow(74+156*i,i?166:99,74+156*i,i?99:166,band(z.cuts[i]),orange)
    s+=txt(i?269:35,138,fmt(z.cuts[i]/MB,1),label,'#995c15',650)
  }
  return svg(305,265,'物理放置与域间双向流量，橙色数字为单向 MB',s+txt(152,128,'Scale-Out',label,'#90581c')+txt(152,147,'MB',note))
}
function showMatrix(){
  const {clip,variant}=state,z=distribution(state)
  const budget=clip?10000:150
  const duration=x=>clip?fmt(x/1000)+' ms':fmt(x)+' μs'
  const desc=clip?planes(z):'<div class="row">Top-'+cfg.k+' · 每卡 64 个 token · '+(state.b===2?'BF16':'FP8')+' 分发 · '+size(cfg.H*state.b)+'/份</div>'
  $('plot').innerHTML=desc+'<div class="plots">'+heat(z)+network(z)+'</div>'
  const bound=z.endpoint===z.out?'端点与域间':z.endpoint>z.out?'端点':'域间'
  $('result').innerHTML='<div class="stats">'+stat(clip?'每层全组发送':'全组发送',size(z.total))+
    stat(clip?'最忙端点单向':'最忙接收端',size(clip?z.peak:Math.max(...z.rx)))+
    (clip?stat(cfg.depth+' 层 × '+cfg.steps+' 步',fmt(z.vid.total/GB,1)+' GB'):'')+
    stat('耗时下界 · '+bound,duration(z.time),z.time>budget?'bad':'good')+'</div>'+
    '<div class="row"><span>端点 '+duration(z.endpoint)+' · 域间 '+duration(z.out)+'</span><span>示例预算 '+duration(budget)+' · '+(z.time>budget?'必超时':'下界未超时')+'</span></div>'
}
function render(){if(isState)showState();else if(isDense)showDense();else showMatrix()}
controls()
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=Math.ceil(document.querySelector('main').getBoundingClientRect().height+3)+'px'
}).observe(document.querySelector('main'))
