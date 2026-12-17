const $=s=>document.querySelector(s),plots=$('#plots'),controls=$('#controls')
const range=n=>Array.from({length:n},(_,i)=>i)
const pct=x=>(100*x).toFixed(2)+'%', colors=['#157b70','#b35715','#4267b2','#994899','#394553']
const sizes=[32,64,128,256,512,1024], widths=[4,8,16,32,64], caps=[8,12,16,24,32,48,64,96,128,192,256,512]
const id=location.search.slice(1)||'branch'
const [title,...fields]={
 branch:['分支与活跃通道',['组宽 W',widths,8],['真分支概率 (%)',range(101),50]],
 wave:['逐拍追踪乘加',['行 P',[2,3,4,5,6,7,8],3],['列 Q',[2,3,4,5,6,7,8],3],['归约 K',[1,2,3,4,6,8,16],3],['周期 t',range(30),2]],
 shape:['阵列形状与填排',['行 M',[1,16,32,64,96,127,128,129,192,256,512],129],['列 N',sizes,256],['归约 K',[16,...sizes,2048,6144],128],['阵列行 P',sizes.slice(0,5),128],['边界供数 (元素/拍)',[64,128,192,256,320,384,448,512,544,640],256]],
 traffic:['分块与搬运',['行 M',sizes,256],['列 N',sizes,256],['归约 K',sizes,512],['SRAM (KiB)',caps,64],['机器平衡点 (FLOP/B)',[1,5,10,20,40,50,80,100,150,200,300,500],100],['A 端口 (KiB/拍)',[1,2,4,8,16,32,64],16],['B 端口 (KiB/拍)',[1,2,4,8,16,32,64],8]],
 route:['投影与专家尾块',['Token 数',[1,16,32,64,128,256,512,1024,2048,4096],512],['结构',['Dense','MoE'], 'MoE'],['热点比例 (%)',range(21).map(i=>5*i),0],['行块',[16,32,64,128],64]],
 loops:['循环投影',['驻留',modes,'OS'],['时间步',[0,1,2],1]],
 five:['同一输出块的执行路径',['组织',['CPU 向量','GPU Warp','OS 阵列','分割 K','静态流'],'GPU Warp'],['阶段',[1,2,3],1]]
}[id]
document.title=$('h3').textContent=title
const inputs=fields.map(([label,v,d])=>{
 const l=document.createElement('label')
 l.innerHTML=label+'<span class="reading"></span>'+(typeof d==='string'?'<select>'+v.map((x,i)=>'<option value="'+i+'">'+x+'</option>').join('')+'</select>':'<input type="range" min="0" max="'+(v.length-1)+'">')
 controls.append(l)
 return l.lastChild
})
function add(html){plots.insertAdjacentHTML('beforeend',html)}
function cells(n,list){add('<div class="cells" style="grid-template-columns:repeat('+n+',1fr)">'+list.map(([t,c])=>'<span style="background:'+(c||'#eef2f5')+'">'+t+'</span>').join('')+'</div>')}
function note(t){add('<small>'+t+'</small>')}
function graph(label,xs,lines,x,peak=1){
 add('<section><b>'+label+'</b><canvas></canvas></section>')
 const el=plots.lastChild.lastChild,w=el.clientWidth,h=185,c=el.getContext('2d')
 el.width=w*2;el.height=h*2;c.scale(2,2);c.font='12px system-ui'
 const X=i=>45+(w-66)*i/(xs.length-1),Y=y=>151-135*y/peak
 for(let i=0;i<=4;i++){
  const y=Y(peak*i/4)
  c.fillStyle='#e3ebee';c.fillRect(44,y,w-63,1);c.fillStyle='#385568'
  c.fillText(peak===1?i*25+'%':+(peak*i/4).toPrecision(3),1,y+4)
 }
 c.textAlign='center'
 const mark=xs.indexOf(x)
 if(mark>=0){c.fillStyle='#92a5b7';c.fillRect(X(mark),9,1,146)}
 xs.forEach((v,i)=>{if(i%Math.ceil(xs.length/(w/56))===0)c.fillText(v,X(i),174)})
 lines.forEach(([name,fn],j)=>{
  c.strokeStyle=colors[j];c.lineWidth=2;c.beginPath()
  xs.forEach((v,i)=>c.lineTo(X(i),Y(fn(v))))
  c.stroke()
  if(mark>=0){c.fillStyle=colors[j];c.beginPath();c.arc(X(mark),Y(fn(x)),3,0,7);c.fill()}
 })
 note(lines.map(([name],j)=>'<b style="color:'+colors[j]+'">━ '+name+'</b>').join('　')+'　横轴等距采样')
}
let interleaved=false
function render(){
 let params=inputs.map((e,i)=>{
  const v=fields[i][1][+e.value]
  e.previousElementSibling.textContent=e.type==='range'?v:''
  return v
 })
 let [a,b,c,d]=params
 plots.innerHTML=''
 const out=t=>$('output').textContent=t
 if(id==='branch'){
  out('分化概率 '+pct(1-(b/100)**a-(1-b/100)**a)+' · 长期有效率 '+pct(branch(a,b/100)))
  const sample=range(a).map(i=>[.12,.38,.67,.21,.91,.58,.47,.79][i%8]+Math.floor(i/8)*.01<b/100)
  note('示例组按线程编号排列，每行最多 16 个。固定阈值样本只演示掩码。')
  for(const [label,mask,color] of [['无分支 · 1 拍',sample.map(()=>true),'#bbd9fa'],['真路径',sample,'#a5e5ce'],['假路径',sample.map(v=>!v),'#ffdaae']]){
   add('<b>'+label+(mask.some(Boolean)?'':' · 跳过')+'</b>')
   if(mask.some(Boolean))cells(Math.min(a,16),mask.map((v,i)=>[v?i:'·',v?color:null]))
  }
  graph('横轴 p (%) · 纵轴有效率',range(101),widths.map(w=>['W='+w,x=>branch(w,x/100)]),b)
  const batch=masks(a,interleaved)
  add('<section><b>固定一半为真 · '+(interleaved?'交错':'按条件分组')+' · '+batch.cycles+' 拍 · '+pct(batch.use)+'</b></section>')
  note('此对照固定 p = 50%，只跟随组宽 W。每组恰好 W 项，绿色为真，橙色为假。')
  batch.groups.forEach((g,i)=>{add('组 '+i+' · '+new Set(g).size+' 拍');cells(Math.min(16,a),g.map(v=>[v?'T':'F',v?'#a5e5ce':'#ffdaae']))})
  add('<button>切换为'+(interleaved?'按条件分组':'交错排列')+'</button>')
  plots.querySelector('button').onclick=()=>{interleaved=!interleaved;render();plots.querySelector('button').focus({preventScroll:true})}
 }else if(id==='wave'){
  inputs[3].max=a+b+c-3;d=+inputs[3].value;inputs[3].previousElementSibling.textContent=d
  const count=t=>wave(a,b,c,t).filter(x=>x>=0).length
  out('t = '+d+' · 活跃 PE '+count(d)+' / '+a*b+' · 共 '+(a+b+c-2)+' 拍')
  note('上方 B ↓，左侧 A →。格中为归约下标 k，灰色表示空闲。')
  cells(b+1,[[''],...range(b).map(j=>['B'+j,'#ffdaae']),...range(a).flatMap(i=>[['A'+i,'#bddcff'],...wave(a,b,c,d).slice(i*b,(i+1)*b).map(k=>[k<0?'·':k,k<0?null:'#a5e5ce'])])])
  add('<button>播放一轮</button>')
  plots.querySelector('button').onclick=()=>{let t=0;clearInterval(timer);timer=setInterval(()=>{inputs[3].value=t++;render();if(t>a+b+c-3)clearInterval(timer)},450)}
  graph('周期 t · 活跃 PE 数',range(a+b+c-2),[['活跃',count]],d,a*b)
 }else if(id==='shape'){
  const q=16384/d,s=shape(a,b,c,d,q)
  out(d+' × '+q+' · 空间 '+pct(s.space)+' × 时间 '+pct(s.time)+' = '+pct(s.use)+' · '+s.cycles+' 拍')
  graph('归约 K · 综合利用率',fields[2][1],fields[3][1].map(p=>[p+'×'+16384/p,k=>shape(a,b,k,p,16384/p).use]),c)
  note('以上周期和热力图按供数充分计算。独立看满块稳态，需 '+(d+q)+' 元素/拍（BF16 为 '+2*(d+q)+' B/拍），当前供数上界 '+pct(supply(d,params[4]))+'。')
  graph('边界供数 (元素/拍) · 稳态上界',fields[4][1],fields[3][1].slice(0,3).map(p=>[p+'×'+16384/p,x=>supply(p,x)]),params[4])
  note('行 M ↓，列 N →，格内为综合利用率 (%)')
  const ns=[32,64,128,192,256,512]
  cells(7,[[''],...ns.map(x=>[x]),...fields[0][1].flatMap(m=>[[m],...ns.map(n=>{let u=shape(m,n,c,d,q).use;return [(100*u).toFixed(1),'rgba(38,171,141,'+u+')']})])])
 }else if(id==='traffic'){
  const plans=traffic(a,b,c,d),min=Math.min(...plans.map(o=>o.total))
  out('最低搬运量 '+min+' KiB · '+plans.filter(o=>o.total===min).map(o=>o.mode).join(' / ')+' · '+(2*a*b*c/(min*1024)).toFixed(1)+' FLOP/B')
  const intensity=2*a*b*c/(min*1024)
  note('分界 '+intensity.toFixed(2)+' FLOP/B · 当前 '+params[4]+' FLOP/B · '+(params[4]>intensity?'搬运受限':params[4]<intensity?'计算受限':'两项相等')+'（仅计所选存储边界）')
  note('输入 A（绿） / 权重 B（橙） / 输出与部分和 C（蓝），单位 KiB')
  for(const t of plans){
   add('<b>'+t.mode+' · '+t.a+'×'+t.b+' 块 · 占用 '+t.size+' KiB · '+t.parts.join(' + ')+' = '+t.total+'</b><div style="display:flex;margin:4px 0 10px">'+t.parts.map((x,i)=>'<span style="height:16px;background:'+colors[i]+';width:'+100*x/Math.max(...plans.map(o=>o.total))+'%"></span>').join('')+'</div>')
  }
  const os=plans[0],alt=traffic(a,b,c,d,true)[0]
  const choices=alt.a===os.a?[os]:[os,alt]
  const groupName=t=>t.a+'×'+t.b
  note('OS 同总量方案，独立 A、B、C 端口并行，C 固定 64 KiB/拍。列出最小与最大 a 的代表解。')
  for(const t of choices) add('<div>'+groupName(t)+' · '+t.parts.join(' + ')+' KiB → 至少 '+ports(t,params[5],params[6])+' 拍</div>')
  const times=choices.map(t=>[groupName(t),x=>ports(t,params[5],x)])
  graph('B 端口 (KiB/拍) · 传输下界 (拍)',fields[6][1],times,params[6],Math.max(2,...times.map(t=>t[1](1))))
  graph('容量 (KiB) · 双向搬运 (MiB)',caps,modes.map((m,i)=>[m,s=>traffic(a,b,c,s)[i].total/1024]),d,Math.max(...traffic(a,b,c,8).map(o=>o.total))/1024)
  note('行 M ↓，列 N →。最少搬运策略，等号表示并列。')
  cells(7,[[''],...sizes.map(n=>[n]),...sizes.flatMap(m=>[[m],...sizes.map(n=>{const r=traffic(m,n,c,d),t=r.filter(o=>o.total===Math.min(...r.map(l=>l.total)));return t.length>1?['=']:[t[0].mode,['#a5e5ce','#ffdaae','#bddcff'][modes.indexOf(t[0].mode)]]})])])
 }else if(id==='route'){
  const dense=b==='Dense',e=dense?1:256,r=dense?1:16
  inputs[2].disabled=dense
  const sim=(t,p)=>route(t,e,r,c,p),s=sim(a,d)
  out(a+' tokens → '+(dense?'单路':'Top-16 → 256 专家')+' → ['+s.peak+', 6144] × [6144, '+(dense?30720:2176)+']（最大分组） · 有效 '+a*r+' / 分配 '+s.rows+' 行 · '+pct(s.use))
  const group=dense?1:plots.clientWidth<500?8:4
  const peaks=range(e/group).map(i=>Math.max(...s.loads.slice(i*group,(i+1)*group)))
  note(dense?'Dense 只有一个输入矩阵。':'按编号每 '+group+' 个专家一组，格内为组内最大行数。前 16 个专家接收热点流量。')
  cells(dense?1:plots.clientWidth<500?4:8,peaks.map(x=>[x,'rgba(20,170,130,'+(.05+.7*x/s.peak)+')']))
  graph('Token 数 · 行块利用率',fields[0][1],fields[3][1].map(p=>['P='+p,t=>sim(t,p).use]),a)
  if(!dense){
   const strategies=['连续放置','轮转放置']
   note('16 台设备，按编号从 0 到 15 排列。每格为实际收到的行数，深色代表更多行。')
   strategies.forEach((name,i)=>{
    const u=placement(s.loads,i)
    add('<b>'+name+' · 峰均比 '+u.ratio.toFixed(2)+'</b>')
    cells(plots.clientWidth<500?4:8,u.devices.map(n=>[n,'rgba(20,170,130,'+(.08+.67*n/Math.max(...placement(s.loads,false).devices,...placement(s.loads,true).devices))+')']))
   })
   const scan=fields[2][1], data=scan.map(h=>route(a,e,r,h,d))
   graph('热点比例 (%) · 行块利用率',scan,[['行块',h=>data[h/5].use]],c)
   graph('热点比例 (%) · 设备峰均比 (倍)',scan,strategies.map((name,i)=>[name,h=>placement(data[h/5].loads,i).ratio]),c,16)
  }
 }else if(id==='loops'){
  const i=modes.indexOf(a)
  out(['固定输出，沿 k 更新','固定权重，沿 m 换行','固定输入，沿 n 换列'][i])
  note('橙色切片沿斜轴推进，下方格子标出投影坐标 (m,n,k) 与驻留地址。')
  add('<canvas></canvas>')
  const el=plots.lastChild
  el.width=600;el.height=320;el.style.maxWidth='420px'
  const ctx=el.getContext('2d')
  ctx.font='22px system-ui'
  const axis=[['m','n','k'],['k','n','m'],['m','k','n']][i]
  for(let t=2;t>=0;t--)for(let y=0;y<3;y++)for(let x=0;x<3;x++){
    ctx.fillStyle=t===b?'#ce6b1b':'#c2d5e2'
    ctx.fillRect(120+96*x+48*t,125+y*66-43*t,56,28)
  }
  ctx.fillStyle='#13464e';ctx.fillText(axis[0]+' ↓',54,191);ctx.fillText(axis[1]+' →',225,313);ctx.fillText(axis[2]+' ↗',475,69)
  cells(3,range(9).map(j=>{let x=Math.floor(j/3),y=j%3
   const [m,n,k]=[[x,y,b],[b,y,x],[x,b,y]][i]
   return [[m,n,k].join(',')+'<br><b>'+['C'+m+n,'B'+k+n,'A'+m+k][i]+'</b>','#b8ebdc']}))
 }else{
  const steps=[['向量装载','各 lane 沿 K 做 FMA','向量加偏置与激活'],['Warp 载入片段','协作 MMA','线程分担输出元素'],['左上角相遇','同时向右、向下传播','右下角收到首项'],['输入多播','PE 组归约','下游 PE 执行激活'],['存储切片发流','矩阵切片接收','向量切片按时接收']][fields[0][1].indexOf(a)]
  out(a+' · '+steps[b-1])
  cells(3,steps.map((s,i)=>[s,i===b-1?'#a5e5ce':null]))
  const key=['SIMD','SIMT','Systolic','Spatial','Streaming'][fields[0][1].indexOf(a)]
  const lanes={
   SIMD:['Lane 0','Lane 1','Lane 2','Lane 3'],
   SIMT:['Warp 0','Warp 0','Warp 1','Warp 1'],
   Systolic:['PE 00','PE 01','PE 10','PE 11'],
   Spatial:['Source','PE 0','PE 1','Sink'],
   Streaming:['MEM','MXM','VXM','MEM']
  }[key]
  const active=key==='Systolic'?[[0],[1,2],[3]]:key==='Spatial'||key==='Streaming'?[[0],[1],[2,3]]:[[0,1,2,3],[0,1,2,3],[0,1,2,3]]
  note(key==='Systolic'?'观察一条沿反对角线推进的波前，依次标出首项到达的位置。':'蓝色标出本阶段参与的资源，按逻辑分组示意。')
  cells(key==='Systolic'?2:4,lanes.map((v,i)=>[v,active[b-1].includes(i)?'#bbd9fa':null]))
  note('三个逻辑阶段允许重叠，阶段编号不代表时钟周期。')
 }
}
let timer
function reset(){interleaved=false;clearInterval(timer);inputs.forEach((e,i)=>e.value=fields[i][1].indexOf(fields[i][2]));render()}
controls.oninput=()=>{clearInterval(timer);render()}
$('#reset').onclick=reset
reset()
let width
new ResizeObserver(()=>{
 if(width!==plots.clientWidth){width=plots.clientWidth;render()}
 if(window.frameElement)frameElement.style.height=$('main').offsetHeight+8+'px'
}).observe($('main'))
