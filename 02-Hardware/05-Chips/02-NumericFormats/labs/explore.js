'use strict'
const layoutMode=location.search==='?layout'
const types=['FP8','MXFP8','MXINT8','MXFP6','MXINT6','MXFP4','MXINT4','NVFP4']
const layouts={'Attention':['BSHD','BHSD'],'Video DiT':['NTHWC','NCTHW'],'Linear':['Row-major','Tiled']}
const form=document.querySelector('form'),main=document.querySelector('main')
const options=a=>a.map(v=>'<option>'+v+'</option>').join('')
const controls=layoutMode?{'场景':Object.keys(layouts),'布局':layouts.Attention,'格式':['BF16','FP6','FP4',...types],'缓冲级数':[2,1,3,4],'位置':[0,1,2,3,4,5,6,7],'流水模型':['按扇区','L=4, C=6','L=8, C=6']}:
 {'张量':['Wq','Q','FFN','dY','dWq'],'格式':types,'MX 块长':[32,8,16,64],'峰值倍率':[1,2,4,8,16,32,64]}
form.innerHTML=Object.entries(controls).map(([k,a])=>'<label>'+k+'<select>'+options(a)+'</select></label>').join('')+'<button type="reset">恢复默认</button>'
const colors=['#117b75','#3475bc','#c97720','#975ab6','#d74c60','#526779','#409652','#aa5455']
const rect=(x,y,w,h,c)=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`
const txt=(x,y,t,c='#234351')=>`<text x="${x}" y="${y}" font-size="12" fill="${c}">${t}</text>`
const list=(n,f)=>seq(n,f).join('')
function panel(label,g,note){
 main.innerHTML+=`<section><b>${label}</b><svg viewBox="0 0 380 154" role="img" aria-label="${label}">${g}</svg>${note}</section>`
}
function report(title,legend){
 document.querySelector('output').textContent=title
 document.querySelector('small').textContent=legend
}
function estimate(a,t,n){
 if(t==='FP8'){
  const s=max(a)/448||1,q=a.map(x=>formats.E4M3.q(x/s))
  return {error:nmse(a,q.map(x=>x*s)),out:q.map(x=>x*s),used:new Set(q).size,bits:8+32/a.length}
 }
 const nv=t==='NVFP4'
 return block(a,nv?16:n,t.includes('INT')?t:({4:'E2M1',6:'E3M2',8:'E4M3'})[t.slice(-1)],nv?'E4M3':'MX')
}
function accuracy(key,t,n,k){
 const {data,cols}=measured[key],idx=data.findIndex(x=>abs(x)===max(data))
 const input=f=>data.map((x,i)=>i===idx?x*f:x)
 const a=input(k),r=estimate(a,t,n),m=max(a),freq=seq(41,()=>0)
 for(const x of a)freq[Math.round(20+20*x/m)]++
 const pct=x=>(100*x).toFixed(2)+'%'
 const available=t.includes('INT')?2**Number(t.slice(-1)):({4:15,6:63,8:253})[t.slice(-1)]
 report(key+' · '+a.length+' 个元素 ｜ NMSE '+r.error.toExponential(3)+' ｜ 已用数值码点 '+r.used+'/'+available+' ('+pct(r.used/available)+') ｜ '+r.bits.toFixed(3)+' bit/元素',
 'microGPT 实测样本按行展平，仅放大一个绝对值最大的元素。Wq 为权重，Q、FFN 为激活，dY、dWq 为梯度。FP8 用张量尺度，NVFP4 固定 16，MX 标准块长 32，其余为对照。码点合并正负零，容量计尺度与尾组，数据紧排。')
 panel('原始分布 · 每桶计数',list(41,i=>{const h=111*freq[i]/max(freq);return rect(5+9*i,128-h,8,h,i===20?colors[2]:colors[1])})+txt(3,147,(-m).toPrecision(3))+txt(183,147,'0')+txt(322,147,m.toPrecision(3))+txt(4,14,'最高 '+max(freq)),'等宽分桶，橙色为零附近。')
 const heat=(arr,dx)=>arr.map((x,i)=>rect(dx+180*(i%cols)/cols,24+124*Math.floor(i/cols)*cols/a.length,180/cols,124*cols/a.length,`hsl(${x<0?210:12},75%,${96-57*Math.min(1,abs(x)/m)}%)`)).join('')
 panel('同尺度热图 · 蓝负红正',txt(5,16,'原始')+txt(196,16,t)+heat(a,4)+heat(r.out,196),'最大绝对误差 '+max(diff(a,r.out)).toPrecision(4))
 const factors=[1,2,4,8,16,32,64],lines=types.map(v=>factors.map(f=>estimate(input(f),v,n)))
 const log=r=>Math.log10(Math.max(1e-10,r.error))
 const low=Math.floor(Math.min(...lines.flat().map(log))),high=Math.ceil(Math.max(...lines.flat().map(log)))+0.01
 const y=r=>120-103*(log(r)-low)/(high-low),axis=txt(0,18,'1e'+Math.round(high))+txt(0,122,'1e'+low)+rect(39,12,1,110,'#abc')
 const path=(points,c,w)=>`<polyline fill="none" stroke="${c}" stroke-width="${w}" points="${points.join(' ')}"/>`
 const legend=types.map((v,i)=>`<span style="color:${colors[i]}">${v===t?'◆':'●'} ${v}</span>`).join(' ')
 const points=lines.map(l=>l[factors.indexOf(+k)])
 panel('峰值倍率与 NMSE · 对数纵轴',axis+lines.map((l,i)=>path(l.map((v,j)=>[45+53*j,y(v)]),colors[i],types[i]===t?3:1)).join('')+list(7,j=>txt(41+j*53,144,factors[j]+'×'))+rect(41+53*factors.indexOf(+k),y(r)-4,8,8,colors[types.indexOf(t)]),legend)
 const x=r=>48+307*(r.bits-4)/(Math.max(...points.map(p=>p.bits))-4)
 const front=points.filter(p=>!points.some(q=>q.bits<=p.bits&&q.error<=p.error&&(q.bits<p.bits||q.error<p.error))).sort((a,b)=>a.bits-b.bits)
 panel('平均位宽与 NMSE · 左下更优',axis+path(front.map(p=>[x(p),y(p)]),'#334455',1)+points.map((p,i)=>`<circle cx="${x(p)}" cy="${y(p)}" r="${types[i]===t?6:4}" fill="${colors[i]}"><title>${types[i]} ${p.error}</title></circle>`).join('')+txt(42,144,'4 bit')+txt(310,144,Math.max(...points.map(p=>p.bits)).toFixed(2)+' bit'),'连线为 Pareto 前沿，圆点颜色同误差曲线。')
}
// Source tensor in HBM. Row padding is not part of a scale group.
function physicalLayout(scene,layout,t,pos){
 const [att,vid]=[scene==='Attention',scene==='Video DiT'],alt=layouts[scene][1]===layout
 const b=t==='BF16'?16:+t.slice(-1),g=t==='NVFP4'?16:t.startsWith('MX')?32:0
 const tiled=!att&&!vid&&alt, planar=vid&&alt
 // Tiled Linear stores complete 16 x 16 tiles, in tile-major order.
 const width=planar?128:tiled?256:80
 const rows=(att||vid?1024:128)*80/width
 const pitch=16*Math.ceil(width*b/128),payload=rows*pitch
 const groups=g?Math.ceil(width/g):0,ns=rows*groups
 function loc(i,j){
  const row=att?(alt?pos*128+i:i*8+pos):
    planar?j*8+pos:vid?128*pos+i:tiled?Math.floor(i/16)*5+Math.floor(j/16):i
  const col=planar?i:tiled?i%16*16+j%16:j
  return [row*pitch*8+col*b,g?payload+row*groups+Math.floor(col/g):null]
 }
 return {att,vid,b,g,pitch,payload,ns,loc,arraySize:rows*width*b/8}
}
function schedule(n,stages,L,C){
 const tiles=[]
 let bus=0,last=0
 for(let i=0;i<n;i++){
  const load=Math.max(bus,tiles[i-stages]?.end||0)
  bus=load+L
  const start=Math.max(bus,last)
  last=start+C
  tiles.push({load,start,end:last,slot:i%stages})
 }
 return {tiles,last,idle:last-n*C}
}
function storage(scene,layout,t,stages,pos,mode='按扇区'){
 const {att,vid,b,g,pitch,payload,ns,loc,arraySize}=physicalLayout(scene,layout,t,pos)
 const total=payload+ns,tx=new Set(),sc=new Set()
 for(let i=0;i<128;i++)for(let j=0;j<64;j++){
  const [bit,s]=loc(i,j)
  tx.add(Math.floor(bit/256));tx.add(Math.floor((bit+b-1)/256))
  if(g){tx.add(Math.floor(s/32));sc.add(s)}
 }
 const row=att||vid?0:pos,first=loc(row,0)[0]
 const bytes=1024*b,scale=g?8192/g:0,slot=2*(bytes+scale)
 const pct=x=>(x*100).toFixed(1)+'%'

 const shape=att?'[1,128,8,80]':vid?'[1,2,4,128,80]':'[128,80]'
 panel(scene+' · '+shape,list(8,i=>list(10,j=>rect(4+37*j,6+i*18,35,16,j>=8?'#dfe6eb':i===row?colors[2]:colors[0])))+txt(9,18,b+' bit','#fff'),
 (att?'head '+pos:vid?'帧 '+Math.floor(pos/4)+'，行 '+pos%4:'矩阵行 '+pos)+' · 前 8 行，每格 8 通道，取前 64 列。')
 panel(layout+' · 前 8 个元素的起始地址',list(8,j=>{
  const [bit,s]=loc(row,j)
  return txt(4,15+19*j,'q'+j)+txt(35,15+19*j,Math.floor(bit/8)+' B + '+bit%8+' b')+rect(154+bit%8*7,5+19*j,b*7,10,bit%8+b>8&&bit%8?colors[2]:colors[1])+txt(275,15+19*j,g?'S '+s+' B':'—')
 }), '行距 '+pitch+' B，裸码区 '+payload+' B'+(g?'，尺度基址 +'+payload+' B':'')+'。A 共 '+total+' B，填充 '+(payload-arraySize)+' B，尺度占 '+pct(ns/total)+'。选区触及 '+tx.size+' 个 32 B 扇区，有效载荷 '+pct(bytes/(32*tx.size))+'。')
 const sizes=[bytes,bytes,scale,scale]
 panel('SRAM · '+slot*stages/1024+' KiB',list(stages,i=>list(4,j=>rect(6+365*sum(sizes.slice(0,j))/slot,8+29*i,365*sizes[j]/slot,23,colors[j])))+txt(6,144,'A        B        Scale A       Scale B    /    '+slot+' B 每级'),sizes.join(' + ')+' B。按 K 重新分组后的输入，未计输出。')
 const fixed=mode!=='按扇区',loadA=tx.size,loadB=Math.ceil((bytes+scale)/32),u=b<8?80:0,c=g?32:0
 const L=fixed?Number(mode[2]):loadA+loadB,C=fixed?6:u+c+420
 const {tiles,last,idle}=schedule(fixed?4:6,stages,L,C)
 const bars=[]
 for(const [i,{load,start,end,slot:row}] of tiles.entries()){
  if(fixed){
   bars.push([load,L-1,1,row],[load+L-1,1,2,row],[load+L,start-load-L,3,row],[start,C,0,row])
  }else{
   const prev=tiles[i-1]?.end||0
   bars.push([load,loadA,0,0],[load+loadA,loadB,1,0],[prev,start-prev,5,1],
             [start,u,2,1],[start+u,c,3,1],[start+u+c,420,4,1])
  }
 }
 if(fixed){
  const x=t=>48+326*t/last
  panel('4 个 Tile · '+last+' ticks · 加速 '+(4*(L+C)/last).toFixed(2)+'×',
   list(stages,i=>txt(0,23+31*i,['Ping','Pong','Slot 2','Slot 3'][i]))+
   bars.map(([s,d,k,r])=>rect(x(s),8+31*r,326*d/last,22,colors[k])).join('')+
   tiles.map(({start,slot},i)=>txt(x(start)+3,23+31*slot,'T'+i,'white')).join('')+
   txt(48,148,'0')+txt(332,148,last+' ticks'),
   '蓝色搬运，橙色尺度，紫色就绪等待，绿色计算。计算占比 '+pct(24/last)+'，计算通路等待 '+idle+'。')
 }else panel('6 个 Tile · MMA 占比 '+pct(2520/last),txt(4,19,'Load A / B')+txt(4,86,'Wait / Unpack / Scale / MMA')+bars.map(([s,d,k,r])=>rect(4+370*s/last,28+r*65,370*d/last,28,colors[k])).join('')+txt(4,144,'0')+txt(292,144,last+' ticks'),'灰色等待 '+idle+'，橙色解包，紫色尺度，红色计算。')
 report(t+' · A 起始位 '+first+' ｜ A 涉及 '+sc.size+' 个尺度 ｜ 双输入每级 '+slot+' B',
 '教学切片按逻辑顺序标形状。Attention 选 head，视频选帧内行，Linear 位置只改变观察行。A 的连续 80 元素行对齐 16 B，NCTHW 连续宽度 128，Tiled 用紧排 16×16。尺度独立存放，按物理顺序分组，普通行末另起一组，每 '+(g||'—')+' 个有效值分组。B 已紧排。'+(fixed?'固定时序只比较槽位复用，L 含尺度，C 含解包，不随格式变化。':'每扇区 1 tick，低于 8 位解包 80，块尺度 32，MMA 420。忽略缓存、重排和重新量化时间，固定张量尺度另计。'))
}
function render(){
 const v=Array.from(form.querySelectorAll('select'),el=>el.value)
 main.innerHTML=''
 if(layoutMode)storage(v[0],v[1],v[2],+v[3],+v[4],v[5])
 else accuracy(v[0],v[1],+v[2],+v[3])
}
form.onchange=e=>{
 if(layoutMode&&e.target===form[0])form[1].innerHTML=options(layouts[form[0].value])
 render()
}
form.onreset=()=>setTimeout(()=>{if(layoutMode)form[1].innerHTML=options(layouts.Attention);render()},0)
render()
if(window.frameElement)new ResizeObserver(()=>{
 window.frameElement.style.height=(document.body.offsetHeight+4)+'px'
}).observe(document.body)
