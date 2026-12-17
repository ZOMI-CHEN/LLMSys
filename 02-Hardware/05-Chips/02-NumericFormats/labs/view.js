const $=s=>document.querySelector(s)
const groups={A:[1,2],B:[3,5],C:[4,12],D:[6,7,13],E:[11,14,15],rank:[8],router:[9]}
const tabs=groups[location.search.slice(1)]||[+location.search.slice(1)||1]
let id=tabs[0]
const titles=['','编码与数轴','参数更新','张量分布','误差分解','动态缩放','分块误差','尺度对照','低秩旁路','路由边界','','Roofline','归约对照','块长与码本','状态与缓存','吞吐与收益']
const state={},colors=['#087e76','#c55726','#5455b5','#9e4673','#2673ac','#806020','#8867ba','#6c7b8a']
const fmt=x=>Number.isFinite(x)?+x.toPrecision(4):'∞'
function control(name,values,d=values[0],advanced=false){
 if(!state[name]){
  const label=document.createElement('label'),cat=typeof d==='string'
  label.innerHTML=name+(cat?'<select>'+values.map(v=>'<option>'+v+'</option>').join('')+'</select>':'<span class="reading"></span><input type="range" min="0" max="'+(values.length-1)+'">')
  const el=label.lastChild
  if(cat)el.selectedIndex=values.indexOf(d)
  else el.value=values.indexOf(d)
  state[name]={el,cat}
  el.oninput=render
  $(advanced?'#inputs':'#controls').append(label)
 }
 const {el,cat}=state[name];el.parentNode.hidden=false
 if(cat)return el.value
 const v=values[+el.value]
 el.previousSibling.textContent=v
 return v
}
function panel(name,h=142){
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
 if(point)for(const [x,y,color] of (Array.isArray(point[0])?point:[point])){
  g.fillStyle=color||'#172836';g.beginPath();g.arc(X(x),Y(y),5,0,7);g.fill()
 }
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
 for(const {el} of Object.values(state))el.parentNode.hidden=true
 draw()
 $('details').hidden=!$('#inputs label:not([hidden])')
}
function draw(){
 $('.grid').replaceChildren()
 const rng=random(),c=control
 if(id===1){
  const name=c('格式',['E4M3FN','E5M2','FP16','BF16','E3M2','E2M3','E2M1','自定义'])
  const f=name==='自定义'?format(c('指数位',seq(7,i=>i+2),4),c('小数位',seq(10,i=>i+1),3)):formats[name==='E4M3FN'?'E4M3':name]
  const x=c('输入',seq(801,i=>(i-400)/100),1.19),s=c('尺度',powers(-4,4),1,true)
  const chop=c('舍入',['最近偶数','向零'])==='向零',q=z=>s*f.q(z/s,chop),y=q(x)
  const r=Math.max(.01,abs(x)/3,abs(y-x)*1.1),D=seq(257,i=>x+r*(i/128-1))
  line('输入 → 重建值',['量化','恒等'],D.map(z=>[z,q(z),z]),false,[x,y])
  const [g,w]=panel('数轴 · 紫点为输入，橙线为重建',110)
  const X=v=>w*(.5+(v-x)/r/2)
  g.fillStyle='#47596d';g.fillRect(0,45,w,1)
  const levels=new Set()
  for(let a=0;a<2**f.e;a++){
   const unit=s*2**(Math.max(a,1)-2**(f.e-1)+1)
   if(unit*2<abs(x)-r||a&&unit>abs(x)+r)continue
   for(let b=0;b<2**f.m;b++){
    const v=unit*((a?1:0)+b/2**f.m)
    for(const z of [v,-v])if(v<=f.hi*s&&abs(z-x)<=r)levels.add(z)
   }
  }
  levels.forEach(v=>g.fillRect(X(v),33,1,24))
  g.fillStyle=colors[1];g.fillRect(X(y)-1,21,3,48);g.fillStyle=colors[2];g.fillRect(w/2-3,42,6,6)
  g.fillStyle='#425865';g.fillText(fmt(x-r),1,85);g.fillText(fmt(x+r),w-46,85)
  result('S E F = '+f.bits(f.q(x/s,chop))+' ｜ 最大有限值 '+fmt(f.hi)+' ｜ 重建 '+fmt(y)+' ｜ 绝对误差 '+fmt(abs(x-y))+' ｜ 相对误差 '+(x?fmt(abs(y/x-1)):'未定义'),({FN:'仅最高幅值码保留给 NaN',IEEE:'全一指数保留给 Inf 和 NaN',all:'所有编码均为有限值'})[f.kind]+'。越界饱和。局部数轴共 '+levels.size+' 个实值。')
 }
 if(id===2){
  const t=c('写回',['FP16','BF16','E4M3']),d=c('每步减量',[1e-6,1e-5,1e-4,5e-4],1e-5)
  const rows=updates(d,t,c('随机种子',seq(100),52,true)),labels=['最近偶数','随机','FP32 主权重']
  line('步数 → 权重',labels,rows)
  line('步数 → 绝对误差',labels,rows.map(([i,...a])=>[i,...a.map(x=>abs(x-(1-i*d)))]))
  result('末值 '+rows.at(-1).slice(1).map(fmt).join(' / ')+' ｜ 理想值 '+fmt(1-1e4*d),'随机舍入单次轨迹有方差。改变种子比较终值。')
 }
 if(id===3){
  const real=c('数据源',['实测','教学合成'])==='实测'
  const names=real?Object.keys(measured):['Embedding','QKV','Score','Softmax','FFN Up','FFN Down','dY','Update']
  const j=names.indexOf(c(real?'实测张量':'独立样本',names,real?names[1]:'FFN Down')),a=real?1:c('异常通道倍率',powers(0,8),32)
  const samples=real?Object.values(measured).map(z=>z.data):names.map((_,k)=>seq(32,()=>{
   const row=seq(32,i=>(rng()+rng()+rng()-1.5)*[1,.5,2,2,1,2,.001,.00001][k]*(i===7&&k>=4?a:1))
   if(k!==3)return row
   const z=row.map(Math.exp);return z.map(x=>x/sum(z))
  }).flat())
  function stats(v){
   const sorted=v.map(abs).sort((a,b)=>a-b)
   return [.5,.99,1].map(x=>sorted[Math.ceil(x*v.length)-1])
  }
  const A=samples[j],q=stats(A),t=c('张量缩放',['E4M3','E5M2','E2M1']),f=formats[t],s=max(A)/f.hi||1
  heat('热图 · '+names[j],A,real?measured[names[j]].cols:32)
  line('张量序号 → log₁₀ 幅值',['P50','P99','峰值'],samples.map((v,i)=>[i,...stats(v).map(x=>Math.log10(Math.max(1e-12,x)))]))
  result('P50 '+fmt(q[0])+' ｜ P99 '+fmt(q[1])+' ｜ amax '+fmt(q[2])+' ｜ NMSE '+fmt(nmse(A,A.map(x=>s*f.q(x/s)))),names.map((n,i)=>i+' '+n).join(' · ')+'。零值按 −12 显示。')
 }
 if(id===4||id===12){
  const k=c('K',powers(5,14),1024),t=c('输入',['BF16','FP16','E4M3','FP32']),p=c('局部累加',['BF16','FP16','FP32'])
  const order=c('归约',['Sequential','Pairwise','Chunked'])
  const output=c('写回',['FP32','BF16','FP16'], 'FP32',true)
  const s=order==='Chunked'||id===12?c('分段长度',powers(0,14),32):k
  const z=gemm(k,t,p,s,6,order,output),last=z.curve.at(-1)
  if(id===4){
   line('K（对数）→ 相对误差',['最终','输入','累加','写回'],z.curve,true)
   heat('热图 · 输出减 FP64',z.error,6)
  }else{
   const methods=['Sequential','Pairwise','Chunked']
   const rows=methods.map(m=>gemm(k,t,p,s,6,m,output).curve)
   line('K（对数）→ 总误差',methods,z.curve.map(([x],i)=>[x,...rows.map(a=>a[i][1])]),true)
   line('左上角部分和',['FP64','当前'],z.trace,true)
  }
  result('最终 '+fmt(last[1])+' ｜ 输入 '+fmt(last[2])+' ｜ 累加 '+fmt(last[3])+' ｜ 写回 '+fmt(last[4]),'各项共用原始 FP64 结果的范数作分母。Pairwise 按相邻两项建树，Chunked 用 FP32 合并。')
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
  ;['上限 448s','NMSE'].forEach((n,i)=>line('步数 → '+n,labels,rows.map(a=>[a[0],...a.slice(1+3*i,4+3*i)])))
  result('突增时历史越界 '+fmt(rows[20][9])+'% ｜ 下一步历史 NMSE '+fmt(rows[21][6]),'每步 256 个值，窗口只含过去的峰值。')
 }
 if([6,7,13].includes(id)){
  const sizes=[1,2,4,8,16,32,64,128,1024]
  const name=c('编码',['MXFP4','MXINT4','MXFP6','MXINT6','MXFP8','MXINT8','NVFP4'])
  const t=name==='MXFP6'?c('六位元素',['E3M2','E2M3']):name==='MXFP8'?c('八位元素',['E4M3','E5M2']):name.endsWith('FP4')?'E2M1':name
  const def=name==='NVFP4'?16:32,B=c('块长 · '+def+' 为预设',sizes,def)
  const gain=c('离群倍率',powers(0,9),32)
  const A=seq(1024,i=>(rng()*2-1)*2**Math.floor(i/128)*(i%97?1:gain))
  const sc=name==='NVFP4'?'E4M3':'UE8M0'
  const z=block(A,B,t,sc),used=z.used/(2**formats[t].width)
  if(id===6){
   heat('热图 · 输入 8 × 128',A,128,max(A),130,B)
   heat('热图 · 重建误差',diff(z.out,A),128,max(diff(z.out,A))||1,130,B)
  }else if(id===7){
   heat('热图 · 展开尺度',A.map((_,i)=>z.scales[Math.floor(i/B)]),128,max(z.scales),130,B)
   heat('热图 · 重建',z.out,128,max(A),130,B)
  }else{
   const peer=t.startsWith('MX')?({4:'E2M1',6:'E3M2',8:'E4M3'})[formats[t].width]:'MXINT'+formats[t].width
   const rows=sizes.slice().reverse().map(b=>{
    const v=block(A,b,t,sc),other=block(A,b,peer,'UE8M0')
    return [v.bits,v.error,other.error,v.used*100/2**formats[t].width]
   })
   line('bit / 元素 → NMSE',[name],rows.map(r=>r.slice(0,2)),false,[z.bits,z.error])
   line('块长（对数） → NMSE',[name,peer],rows.map((r,i)=>[sizes.at(-i-1),r[1],r[2]]).reverse(),true)
  }
  result(fmt(z.bits)+' bit/元素 ｜ '+z.scales.length+' 个块 ｜ NMSE '+fmt(z.error)+' ｜ 码本利用率 '+fmt(100*used)+'%',t+' · '+sc+'。利用率为全张量不同解码值数（施加尺度前）除以编码总数，正负零合并。非预设块长与 MXINT6/4 均为研究示例。')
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
 if([11,14,15].includes(id)){
  const model=c('投影',['Dense','MoE','DiT']),phase=c('阶段',['Decode','Prefill','Training'])
  const t=c('格式',Object.keys(peakByFormat),'NVFP4'),b=c('Batch',powers(0,10))
  const l=model==='DiT'?4096:c('序列长度',powers(4,17),4096,true)
  const kv=model==='DiT'||phase==='Training'?16:c('KV 位宽',[4,8,16],16,true)
  const policy=phase==='Training'?c('工作权重',['按需转换','单方向','双方向','替换']):'按需转换'
  const ng=model!=='DiT'&&c('N-gram',['单列 160 GB','不计'],'单列 160 GB',true)==='单列 160 GB'
  const peak=peakByFormat[t]&&t!=='BF16'&&t!=='W4A16'?c(t+' PFLOP/s',[1,2,3,4],peakByFormat[t],true):peakByFormat[t]
  const extra=peak&&t!=='BF16'?c('额外 μs',seq(10001,i=>i/100),0,true):0
  const get=(m=t,batch=b,len=l,bits=kv)=>roof(model,phase,batch,len,m,extra,m===t?peak:peakByFormat[m],bits,policy,ng)
  const r=get(),base=get('BF16'),speed=base.time/r.time
  const note=model==='DiT'?'仅视频单层投影，每样本固定 75600 行，不计缓存。':model==='MoE'?'时间为单个活跃专家，容量计全部主干。':'时间为单次前向投影，容量计全部主干。'
  const report='M '+r.m+' ｜ '+fmt(r.bytes/2**20)+' MiB ｜ '+fmt(r.ai)+' FLOP/B'
  if(id===14||!peak){
   const modes=[...new Set(['BF16','FP8','MXFP8','NVFP4',t])]
   const [ctx,w,h,s]=panel('常驻容量 · GB（图例为当前配置）',modes.length*25)
   const total=sum(Object.values(r.states))
   const scale=Math.max(...modes.map(m=>sum(Object.values(get(m).states))))
   modes.forEach((mode,row)=>{
    const v=Object.values(get(mode).states)
    const y=row*25
    ctx.fillStyle='#33465a'
    ctx.fillText((mode===t?'▸ ':'')+mode,0,y+16,65)
    ctx.fillText(fmt(sum(v)/1e9),w-52,y+16,51)
    let x=68
    v.forEach((value,i)=>{
     const len=(w-125)*value/scale
     ctx.fillStyle=colors[i]
     ctx.fillRect(x,y+3,len,17)
     x+=len
    })
   })
   Object.values(r.states).forEach((v,i)=>{
    if(v)s.insertAdjacentHTML('beforeend','<b style="color:'+colors[i]+'">'+['工作权重','副本','尺度','主权重','梯度','双矩','KV 与固定状态','N-gram'][i]+' '+fmt(v/1e9)+'　</b>')
   })
   if(model!=='DiT'&&phase!=='Training'){
    line('序列长度（对数） → 缓存 GiB',['4 位','8 位','16 位'],powers(4,17).map(i=>[i,...[4,8,16].map(v=>get(t,b,i,v).states.kvCache/2**30)]),true,[l,r.states.kvCache/2**30])
   }else{
    const [g,W]=panel('BF16 与当前配置 · GB',90)
    ;[base,r].forEach((v,i)=>{const cap=sum(Object.values(v.states));g.fillStyle=colors[i];g.fillText((i?t:'BF16')+' '+fmt(cap),0,22+i*36);g.fillRect(112,10+i*36,(W-115)*cap/Math.max(total,sum(Object.values(base.states))),16)})
   }
   result((peak?'':'仅软件模拟，无原生峰值假设。')+'总量 '+fmt(total/1e9)+' GB ｜ 缓存 '+fmt(r.states.kvCache/2**30)+' GiB ｜ BF16 总量 '+fmt(sum(Object.values(base.states))/1e9)+' GB',note+'按需转换不计临时工作区。')
  }else{
   const speeds=powers(0,10).map(i=>[i,get('BF16',i).rate/1e6,get(t,i).rate/1e6])
   const balance=base.time-r.time+extra
   let end=''
   if(id===11){
    const a=powers(-2,14).concat(r.ai,r.ridge,base.ai,base.ridge).sort((a,b)=>a-b)
    line('FLOP/B（对数）→ TFLOP/s',['BF16',t],a.map(i=>[i,4*Math.min(base.ridge,i),4*Math.min(r.ridge,i)]),true,[[base.ai,base.perf,colors[0]],[r.ai,r.perf,colors[1]]])
    line('Batch（对数）→ 百万行/s',['BF16',t],speeds,true)
   }else{
    const f=c('投影占比 %',seq(21,i=>i*5),60,true)/100,over=c('整网额外 %',seq(21),3,true)/100
    const whole=s=>t==='BF16'?1:1/(1-f+f/s+over)
    line('Batch（对数）→ 相对 BF16',['投影','整网'],speeds.map(([i,a,v])=>[i,v/a,whole(v/a)]),true)
    line('额外 μs → 加速比',['投影','持平'],seq(101,i=>[i,t==='BF16'?1:base.time/(r.time-extra+i),1]),false,[extra,speed])
    end=' ｜ 整网 '+fmt(whole(speed))+'×'
   }
   result(report+' ｜ '+(r.ai<r.ridge?'带宽':'计算')+'受限 ｜ 分界 '+fmt(r.boundary)+' 行 ｜ '+fmt(r.time)+' μs ｜ '+fmt(speed)+'× ｜ 额外预算 '+fmt(balance)+' μs'+end,note+'屋顶使用教学峰值，散点计入发射与额外开销。')
  }
 }
}
function activate(tab,reset=false){
 id=tab
 if(reset)for(const name of Object.keys(state))delete state[name]
 if(reset)$('#controls').replaceChildren()
 if(reset)$('#inputs').replaceChildren()
 $('details').open=false
 for(const button of document.querySelectorAll('nav button'))button.setAttribute('aria-pressed',button.textContent===titles[id])
 render()
}
for(const t of tabs){
 const btn=document.createElement('button')
 btn.textContent=titles[t];btn.onclick=()=>activate(t);$('nav').append(btn)
}
$('#reset').onclick=()=>activate(id,true)
activate(id)
let width=innerWidth
new ResizeObserver(()=>{
 if($('main').clientWidth&&width!==$('main').clientWidth){width=$('main').clientWidth;render()}
 if(window.frameElement&&$('main').offsetHeight)frameElement.style.height=$('main').offsetHeight+16+'px'
}).observe($('main'))
