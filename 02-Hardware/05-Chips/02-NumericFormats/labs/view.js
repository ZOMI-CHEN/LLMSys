const $=s=>document.querySelector(s),id=+location.search.slice(1)||1
const titles=['','浮点数轴与编码','一万次更新','通道与长尾','点积的归约顺序','突发峰值与历史窗口','矩阵分块','两级尺度','低秩旁路','专家选择','迭代去噪','容量与 Roofline']
const state={},colors=['#087e76','#c55726','#5455b5','#9e4673','#2673ac','#806020']
const fmt=x=>Number.isFinite(x)?+x.toPrecision(4):'∞'
function control(name,values,d=values[0]){
 if(!state[name]){
  const label=document.createElement('label'),cat=typeof d==='string'
  label.innerHTML=name+(cat?'<select>'+values.map(v=>'<option>'+v+'</option>').join('')+'</select>':'<span class="reading"></span><input type="range" min="0" max="'+(values.length-1)+'">')
  const el=label.lastChild
  if(cat)el.selectedIndex=values.indexOf(d)
  else el.value=values.indexOf(d)
  state[name]={el,cat}
  el.oninput=render
  $('#controls').append(label)
 }
 const {el,cat}=state[name]
 if(cat)return el.value
 const v=values[+el.value]
 el.previousSibling.textContent=v
 return v
}
function panel(name,h=172){
 const s=document.createElement('section')
 s.innerHTML='<strong>'+name+'</strong><canvas></canvas>'
 $('.grid').append(s)
 const c=s.lastChild,w=c.clientWidth
 c.width=w*2;c.height=h*2;c.style.height=h+'px'
 const g=c.getContext('2d');g.scale(2,2);g.font='12px system-ui'
 return [g,w,h,s]
}
function line(name,labels,data,log=false,point=null){
 const [g,w,h,s]=panel(name)
 const xs=data.map(a=>log?Math.log2(a[0]):a[0]),ys=data.flatMap(a=>a.slice(1))
 const lo=Math.min(...ys),hi=Math.max(...ys),left=Math.min(...xs),right=Math.max(...xs)
 const X=x=>57+((log?Math.log2(x):x)-left)/(right-left||1)*(w-71)
 const Y=y=>h-24-(y-lo)/(hi-lo||1)*(h-40)
 for(let i=0;i<4;i++){
  if(hi===lo&&i)continue
  const y=lo+(hi-lo)*i/3
  g.fillStyle='#425865';g.fillText(fmt(y),0,Y(y)+3,54)
  g.fillStyle='#dae4e8';g.fillRect(57,Y(y),w-65,1)
 }
 g.fillStyle='#425865'
 for(const i of [0,Math.floor(data.length/2),data.length-1]){
  const x=data[i][0];g.fillText(fmt(x),Math.min(w-42,X(x)-6),h-5,40)
 }
 labels.forEach((l,j)=>{
  g.strokeStyle=g.fillStyle=colors[j];g.lineWidth=2;g.beginPath()
  data.forEach(a=>g.lineTo(X(a[0]),Y(a[j+1])));g.stroke()
  if(data.length<=32)data.forEach(a=>g.fillRect(X(a[0])-2,Y(a[j+1])-2,4,4))
  s.insertAdjacentHTML('beforeend','<b style="color:'+colors[j]+'">● '+l+'　</b>')
 })
 if(point){g.fillStyle='#172836';g.beginPath();g.arc(X(point[0]),Y(point[1]),5,0,7);g.fill()}
}
function heat(title,a,n,limit=max(a)||1,height=124,group=0){
 const [g,w,h]=panel(title,height)
 const dx=w/n,dy=h*n/a.length
 a.forEach((v,i)=>{
  g.fillStyle=v<0?'#c55726':'#087e76';g.globalAlpha=.04+.96*Math.min(1,abs(v)/limit)
  g.fillRect(i%n*dx,Math.floor(i/n)*dy,dx,dy)
 })
 g.globalAlpha=1;g.strokeStyle='#344953'
 if(group)for(let x=group;x<n;x+=group)g.strokeRect(x*dx,0,.5,h)
}
function result(text,note=''){
 $('output').textContent=text
 $('small').textContent=note+'　热图颜色越深，绝对值越大。青为正，橙为负。'.slice($('.grid').innerText.includes('热图')?0:100)
}
function render(){
 $('.grid').replaceChildren()
 const rng=random(),c=control
 if(id===1){
  const e=c('指数位',seq(7,i=>i+2),4),m=c('尾数位',seq(10,i=>i+1),3)
  const x=c('输入',seq(801,i=>(i-400)/100),1.19),s=c('尺度',powers(-4,4),1)
  const chop=c('舍入',['最近偶数','向零'])==='向零',f=format(e,m),q=a=>s*f.q(a/s,chop)
  const y=q(x),r=Math.max(.01,abs(x)/3),D=seq(257,i=>x+r*(i/128-1))
  line('输入 → 重建值',['量化','恒等'],D.map(z=>[z,q(z),z]),false,[x,y])
  const [g,w]=panel('局部数轴 · 蓝点为输入，橙线为重建',94)
  const X=v=>w*(.5+(v-x)/r/2)
  g.fillStyle='#47596d';g.fillRect(0,45,w,1)
  const levels=new Set()
  for(let a=0;a<2**e-1;a++)for(let b=0;b<2**m;b++){
   const v=s*((a?1:0)+b/2**m)*2**(Math.max(a,1)-2**(e-1)+1)
   for(const z of [v,-v])if(abs(z-x)<=r)levels.add(z)
  }
  levels.forEach(v=>g.fillRect(X(v),33,1,24))
  g.fillStyle=colors[1];g.fillRect(X(y)-1,21,3,48);g.fillStyle=colors[2];g.fillRect(w/2-3,42,6,6)
  g.fillStyle='#425865';g.fillText(fmt(x-r),1,85);g.fillText(fmt(x+r),w-46,85)
  result('S E F = '+f.bits(f.q(x/s,chop))+' ｜重建 '+fmt(y)+' ｜绝对误差 '+fmt(abs(x-y))+' ｜相对误差 '+(x?fmt(abs(y/x-1)):'未定义'),'IEEE 型保留全一指数，有限饱和。局部窗口内有 '+levels.size+' 个点，超出窗口的重建值不画。')
 }
 if(id===2){
  const d=c('每步减量',[1e-6,1e-5,1e-4,5e-4],1e-5),w=[1,1,1],types=['FP32','FP16','BF16']
  const rows=seq(10001,i=>{if(i)types.forEach((t,j)=>w[j]=formats[t].q(w[j]-d));return [i,...w]}).filter(a=>a[0]%50===0)
  line('步数 → 权重',types,rows);line('步数 → 绝对误差',types,rows.map(([i,...a])=>[i,...a.map(x=>abs(x-(1-i*d)))]))
  result('末值 '+types.map((t,j)=>t+' '+fmt(w[j])).join(' ｜ '),'精确参考为 1 − 步数 × 减量。只在写回时舍入。')
 }
 if(id===3){
  const names=['Embedding','QKV','Score','Softmax','FFN Up','FFN Down','dY','Update']
  const j=names.indexOf(c('位置',names,'FFN Down')),a=c('异常通道倍率',powers(0,8),32)
  const samples=names.map((_,k)=>seq(32,()=>{
   const row=seq(32,i=>(rng()+rng()+rng()-1.5)*[1,.5,2,2,1,2,.001,.00001][k]*(i===7&&k>=4?a:1))
   if(k!==3)return row
   const z=row.map(Math.exp);return z.map(x=>x/sum(z))
  }).flat())
  const quant=v=>v.map(abs).sort((a,b)=>a-b),A=samples[j],q=quant(A)
  heat('热图 · 横轴通道，纵轴 token',A,32)
  line('位置编号 → log₁₀ 幅值',['P50','P99','P99.9','最大值'],samples.map((v,i)=>[i,...[511,1013,1022,1023].map(l=>Math.log10(quant(v)[l]))]))
  result('P50 '+fmt(q[511])+' ｜ P99 '+fmt(q[1013])+' ｜ max / P99 '+fmt(q[1023]/q[1013]),names.map((n,i)=>i+' '+n).join(' · '))
 }
 if(id===4){
  const k=c('K',powers(5,14),1024),t=c('输入',['BF16','FP16','E4M3','FP32']),p=c('局部累加',['BF16','FP16','FP32']),s=c('分段长度',powers(0,14),16384)
  const z=gemm(k,t,p,s),b=gemm(k,t,'FP32',16384)
  line('K（对数）→ 相对误差',['当前','FP32 累加'],z.curve.map((a,i)=>[...a,b.curve[i][1]]),true)
  line('k → 左上角部分和',['FP64','当前'],z.trace)
  heat('热图 · 输出误差',z.error,6)
  line('分段长度（对数）→ 相对误差',['FP32 合并'],powers(0,Math.log2(k)).map(v=>[v,gemm(k,t,p,v).curve.at(-1)[1]]),true)
  result('相对误差 '+fmt(z.curve.at(-1)[1])+' ｜ FP32 累加 '+fmt(b.curve.at(-1)[1]),'6 × K 乘 K × 6，乘积在写入局部和前不单独舍入。')
 }
 if(id===5){
  const win=c('历史步数',[1,2,4,8,16],4),gain=c('突增倍率',powers(1,8),32)
  const a=seq(50,i=>(1+.25*Math.sin(i/4))*(i===20?gain:1)),f=formats.E4M3
  const rows=a.map((v,i)=>{
   const D=[v,...seq(255,()=>v*(rng()-.5)*.05)]
   const bounds=[1,v,i?max(a.slice(Math.max(0,i-win),i)):1]
   return [i,...bounds,...bounds.map(h=>nmse(D,D.map(x=>h*f.q(x*448/h)/448))),...bounds.map(h=>100*D.filter(x=>abs(x)>h).length/D.length)]
  })
  const labels=['静态','当前','历史']
  ;['上限 448s','NMSE','越界占比 %'].forEach((n,i)=>line('步数 → '+n,labels,rows.map(a=>[a[0],...a.slice(1+3*i,4+3*i)])))
  result('突增时历史越界 '+fmt(rows[20][9])+'% ｜ 下一步历史 NMSE '+fmt(rows[21][6]),'每步 256 个值，窗口只含过去的峰值。')
 }
 if(id===6||id===7){
  const sizes=[1,2,4,8,16,32,64,128,1024]
  const B=id===6?c('共享元素数',sizes,32):32
  const t=id===6?c('元素',['E2M1','E2M3','E3M2','E4M3']):'E2M1'
  const sc=id===6?c('块尺度',['E8M0','E4M3']):'E8M0',gain=c('离群倍率',powers(0,9),32)
  const A=seq(1024,i=>(rng()*2-1)*2**Math.floor(i/128)*(i%97?1:gain))
  const z=block(A,B,t,sc),v=block(A,16,t,'E4M3')
  if(id===6){
   heat('热图 · 输入 8 × 128',A,128,max(A),100,B)
   heat('热图 · 块尺度（展开）',A.map((_,i)=>z.scales[Math.floor(i/B)]),128,max(z.scales)||1,100,B)
   heat('热图 · 重建',z.out,128,max(A),100,B);heat('热图 · 误差',diff(z.out,A),128)
   line('bit / 元素 → NMSE',['分块扫描'],sizes.slice().reverse().map(b=>{let r=block(A,b,t,sc);return [r.bits,r.error]}),false,[z.bits,z.error])
   result(z.scales.length+' 个块尺度 ｜ '+fmt(z.bits)+' bit / 元素 ｜ NMSE '+fmt(z.error),'128 为逐行，1024 为全张量。黑线为块边界。')
  }else{
   const j=c('观察位置',seq(1024),9)
   line('位置 → 重建',['原值','MX','NV'],seq(32,i=>{let k=j-j%32+i;return [k,A[k],z.out[k],v.out[k]]}))
   line('块长（对数）→ NMSE',['E8M0','E4M3'],sizes.map(b=>[b,...['E8M0','E4M3'].map(s=>block(A,b,t,s).error)]),true)
   const values=[-6,-4,-3,-2,-1.5,-1,-.5,0,.5,1,1.5,2,3,4,6]
   line('码点序号 → 实值',['MX','NV'],values.map((x,i)=>[i,x*z.scales[j>>5],x*v.scales[j>>4]]))
   result('MX32 NMSE '+fmt(z.error)+' ｜ NV16 NMSE '+fmt(v.error)+' ｜ x = '+fmt(A[j])+' → '+fmt(z.out[j])+' / '+fmt(v.out[j]),'扫描时固定尺度编码，只有 32 和 16 的对应点代表两种配方。')
  }
 }
 if(id===8){
  const r=c('Rank',seq(17),4),d=c('谱衰减',[.25,.5,1,1.5,2],1),z=low(r,d)
  line('序号 → 奇异值',['σ'],z.sigma.map((v,i)=>[i+1,v]))
  line('Rank → 相对误差',['INT4 残差'],seq(17,i=>[i,low(i,d).relative]),false,[r,z.relative])
  heat('热图 · 合并误差',z.err,16)
  result('16 → 16 INT4'+(r?' ＋ 16 → '+r+' → 16 高精度':'')+' ｜ 额外 MAC '+32*r+' ｜ 相对误差 '+fmt(z.relative),'正交基合成矩阵，输入为单位阵，高精度分支按 FP64 计算。')
 }
 if(id===9){
  const t=c('打分存储',['BF16','FP16','E4M3','FP32']),k=c('Top-k',[1,2,4,8,16],4)
  const A=seq(256,()=>seq(32,()=>1/(1+Math.exp(4*rng()-2))))
  function top(a){return seq(32).sort((i,j)=>a[j]-a[i])}
  const changes=[],loads=seq(32,()=>[0,0]),map=[]
  for(const a of A){
   const ref=top(a),test=top(a.map(x=>formats[t].q(x))).slice(0,k)
   const r=ref.slice(0,k),gap=a[ref[k-1]]-a[ref[k]]
   changes.push([gap,+r.some(i=>!test.includes(i))])
   loads.forEach((v,i)=>{v[0]+=+r.includes(i);v[1]+=+test.includes(i);map.push(+test.includes(i)-r.includes(i))})
  }
  changes.sort((a,b)=>a[0]-b[0])
  line('平均边界间隔 → 切换率 %',['每组 32 行'],seq(8,i=>[0,1].map(j=>sum(changes.slice(i*32,i*32+32).map(a=>a[j]))/32*(j?100:1))))
  line('专家编号 → token 数',['参考','舍入'],loads.map((a,i)=>[i,...a]))
  heat('热图 · 前 32 行路由差，正为新增',map.slice(0,1024),32,1)
  result('集合改变 '+sum(changes.map(a=>a[1]))+' / 256 ｜ 最大负载 '+Math.max(...loads.map(a=>a[1])),'32 个教学专家，同分按编号升序。')
 }
 if(id===10){
  const n=c('步数',[8,16,32,64],32),bits=c('位宽',[4,6,8],4),g=c('误差增益',[.75,.9,1,1.02,1.05],.9)
  const target=seq(576,i=>Math.exp(-((i%24-12)**2+(i/24-12)**2)/52)*Math.cos(i%24/2))
  const noise=target.map(()=>rng()*2-1)
  const frame=i=>target.map((v,j)=>v+(noise[j]-v)*(1-i/n)**2)
  const fpStates=[noise,noise,noise,noise],fpRows=[]
  const states=[noise,noise],q=2**(bits-1)-1
  let s0,mid
  const rows=seq(n,i=>{
   const a=frame(i),b=frame(i+1),u=diff(b,a),s=max(u)/q
   if(!i)s0=s
   fpRows.push([i+1,...fpStates.map((v,l)=>{
    const type=['BF16','E4M3','E2M1',i<n/4?'BF16':'E2M1'][l]
    const f=formats[type],scale=type==='BF16'?1:max(u)/f.hi
    fpStates[l]=v.map((x,j)=>a[j]+g*(x-a[j])+scale*f.q(u[j]/scale))
    return Math.sqrt(norm(diff(fpStates[l],b))/576)
   })])
   const errors=states.map((v,l)=>{
    const h=l?s:s0
    states[l]=v.map((x,j)=>a[j]+g*(x-a[j])+h*even(u[j]/h))
    return Math.sqrt(norm(diff(states[l],b))/576)
   })
   if(i===n/2-1)mid=states[1]
   return [i+1,...errors,s,s0]
  })
  line('步数 → RMSE',['固定','逐步'],rows.map(a=>a.slice(0,3)))
  line('步数 → 尺度',['逐步','固定'],rows.map(a=>[a[0],a[3],a[4]]))
  line('浮点增量 · 步数 → RMSE',['BF16','FP8','FP4','前 ¼ BF16'],fpRows)
  heat('热图 · FP4 末步误差',diff(fpStates[2],target),24)
  for(const [i,v] of [mid,states[0],states[1],target].entries())heat('热图 · '+['中途动态','最终固定','最终动态','目标'][i],v,24,1,118)
  result('末步 RMSE '+rows.at(-1).slice(1,3).map(fmt).join(' / '),'24 × 24 合成场，量化每一步参考增量。')
 }
 if(id===11){
  const model=c('投影',['Dense','MoE','DiT']),phase=c('阶段',['Decode','Prefill','Training'])
  const b=c('Batch',powers(0,10)),l=c('序列长度',powers(4,17),4096)
  const modes=['BF16','FP8','MXFP8','MXFP4','NVFP4','W4A16'],t=c('格式',modes,'NVFP4')
  const peak=c('低精度峰值倍数',[1,2,3,4],4),kv=c('KV 位宽',[4,8,16],16),extra=c('额外 μs',seq(51),0)
  const get=(mode=t,batch=b,len=l)=>roof(model,phase,batch,len,mode,extra,peak,kv)
  const share=c('投影时间占比 %',seq(21,i=>i*5),60)/100,over=c('整网新增开销 %',seq(21),3)/100
  const r=get(),base=get('BF16'),speed=base.time/r.time
  const a=powers(-2,18).concat(r.ai,r.ridge).sort((a,b)=>a-b)
  line('FLOP/B（对数）→ TFLOP/s',['上限','含开销'],a.map(i=>[i,4*Math.min(r.ridge,i),r.perf]),true,[r.ai,r.perf])
  line('Batch（对数）→ 百万行/s',['BF16',t],powers(0,10).map(i=>[i,get('BF16',i).rate/1e6,get(t,i).rate/1e6]),true)
  line('序列长度（对数）→ 缓存 GiB',['含固定状态'],powers(4,17).map(i=>[i,get(t,b,i).states[3]/2**30]),true)
  line('格式序号 → 加速比',['投影','整网'],modes.map((m,i)=>{
   const speed=base.time/get(m).time
   return [i,speed,m==='BF16'?1:1/(1-share+share/speed+over)]
  }))
  const [ctx,w,h,s]=panel('容量构成 · GB',32)
  let x=0
  r.states.forEach((v,i)=>{const len=w*v/sum(r.states);ctx.fillStyle=colors[i];ctx.fillRect(x,6,len,21);x+=len;s.insertAdjacentHTML('beforeend','<b style="color:'+colors[i]+'">'+['权重','尺度','主权重','梯度','双矩','缓存'][i]+' '+fmt(v/1e9)+'　</b>')})
  result('M '+r.m+' ｜ '+fmt(r.bytes/2**20)+' MiB ｜ '+fmt(r.ai)+' FLOP/B ｜ '+(r.ai<r.ridge?'带宽':'计算')+'受限 ｜ 分界 '+fmt(r.boundary)+' 行 ｜ '+fmt(r.time)+' μs ｜ '+fmt(speed)+'× ｜ 整网 '+fmt(t==='BF16'?1:1/(1-share+share/speed+over))+'× ｜ 额外时间预算 '+fmt(base.time-r.time+(t==='BF16'?0:extra))+' μs',modes.join(' / ')+'。时间仅计一次前向。'+(model==='DiT'?'每样本固定 75600 行，容量限该层，序列长度和 KV 无效。':model==='MoE'?'单个活跃专家，行数向上取整。':'容量计主干。')+'训练关闭缓存。')
 }
}
$('h3').textContent=id+' · '+titles[id]
$('#reset').onclick=()=>location.reload()
render()
let width=innerWidth
onresize=()=>{if(width!==innerWidth){width=innerWidth;render()}}
new ResizeObserver(()=>{
 if(window.frameElement)frameElement.style.height=$('main').offsetHeight+6+'px'
}).observe($('main'))
