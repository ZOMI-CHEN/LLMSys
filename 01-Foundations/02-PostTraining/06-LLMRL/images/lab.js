const $=s=>document.querySelector(s)
const colors=['#336ab3','#117964','#ad4b29','#8253ac']
const labs={
  advantage:['四条回答的相对优势',...[1,.8,.2,0].map((v,i)=>['ABCD'[i]+' 奖励',0,1,.01,v])],
  state:['独立 Critic 的模型状态',['骨干',['50B Dense','500B-A40 MoE'],1],['Critic / Actor',0,100,5,100,'%']],
  sample:['二值奖励的组采样',['单次成功率',0,100,1,10,'%'],['每组回答数',[4,8,16,32],1],['生成配额',32,1024,32,320,' 条'],['每条长度',128,4096,128,512,' Token']],
  length:['长短回答的损失归约',['短例 A',128,8192,128,512,' Token'],['长例 D',128,8192,128,4096,' Token']],
  gate:['策略梯度权重',['优势符号',['正','负'],0],['概率比 ρ',.1,2,.01,1.25],['DAPO 上界',1.2,1.6,.01,1.28],['正优势温度',1,20,1,4],['负优势温度',1,20,1,8],['CISPO 限幅',['教学双侧','仅上界'],0]],
  route:['专家选择与路由记录',['记录位置数',512,32768,512,7680],['每层 Top-k',1,32,1,16],['每个编号字节数',[1,2,4],1]],
  flow:['去噪轨迹与模型求值',['条件数 B',1,16,1,4],['候选数 G',1,16,1,8],['采样步数 S',1,64,1,20],['潜变量边长',[64,128,256],1],['每步求值次数',[1,2],0]]
}
const mode=location.hash.slice(1)||'advantage'
const [title,...defs]=labs[mode]
$('h3').textContent=title
$('#controls').innerHTML=defs.map(([l,min,max,step])=>'<label>'+l+
 (Array.isArray(min)?'<select>'+min.map(v=>'<option>'+v+'</option>').join('')+'</select>':
 '<output class="reading"></output><input type="range" aria-label="'+l+'" min="'+min+'" max="'+max+'" step="'+step+'">')+'</label>').join('')
const fields=[...document.querySelectorAll('input,select')]
const fmt=(x,d=3)=>Number(x.toFixed(d)).toString()
const percent=x=>x>0&&x<.00005?'＜0.005%':fmt(100*x,2)+'%'
function table(head,rows){
 return '<table><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(row=>'<tr>'+row.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>'
}
function bar(values,total=1){
 return '<div class="bar">'+values.map((v,i)=>'<span style="background:'+colors[i]+';width:'+100*v/total+'%"></span>').join('')+'</div>'
}
function plot(label,unit,l,r,at,series){
 const w=$('main').clientWidth-parseFloat(getComputedStyle($('main')).paddingLeft)*2
 const xs=Array.from({length:401},(_,i)=>l+(r-l)*i/400)
 const top=Math.max(.01,...series.flatMap(([,fn])=>xs.map(fn)))
 const x=t=>48+(t-l)/(r-l)*(w-70), y=v=>184-166*v/top
 let s='<h4>'+label+'</h4><div class="legend">'+series.map(([name,f],i)=>'<span style="color:'+colors[i]+'">● '+name+' '+fmt(f(at),4)+'</span>').join('')+'</div><svg role="img" aria-label="'+label+'" viewBox="0 0 '+w+' 226">'
 for(let i=0;i<=4;i++){
   const v=top*i/4,t=l+(r-l)*i/4
   s+='<path stroke="#dfe7eb" d="M48 '+y(v)+'H'+(w-22)+'"/><text text-anchor="end" x="43" y="'+(y(v)+4)+'">'+fmt(v,2)+'</text><text text-anchor="middle" x="'+x(t)+'" y="202">'+fmt(t,2)+'</text>'
 }
 s+='<path stroke="#657987" stroke-dasharray="4 3" d="M'+x(at)+' 18V184"/>'
 series.forEach(([,f],i)=>{
   s+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="2.3" points="'+xs.map(t=>x(t)+','+y(f(t))).join(' ')+'"/><circle cx="'+x(at)+'" cy="'+y(f(at))+'" r="4" fill="'+colors[i]+'"/>'
 })
 return s+'<text text-anchor="middle" x="'+w/2+'" y="222">'+unit+'</text></svg>'
}
function render(){
 const a=fields.map((e,i)=>{
   if(e.tagName==='SELECT')return defs[i][1][e.selectedIndex]
   e.previousElementSibling.value=e.value+(defs[i][5]||'')
   return +e.value
 })
 let out=''
 if(mode==='advantage'){
   const mean=a.reduce((s,x)=>s+x,0)/4,sd=Math.sqrt(a.reduce((s,x)=>s+(x-mean)**2,0)/4)
   const v=a.map(x=>sd?(x-mean)/sd:0)
   out='均值 <b>'+fmt(mean)+'</b>　总体标准差 <b>'+fmt(sd)+'</b>'+table(['回答','奖励','RLOO','GRPO'],a.map((x,i)=>['ABCD'[i],x,fmt((x-mean)*4/3),fmt(v[i])]))
   out+='<h4>GRPO 优势（中线为零）</h4>'+v.map((x,i)=>'<div style="display:flex;align-items:center;gap:10px">'+'ABCD'[i]+'<div style="flex:1;background:linear-gradient(90deg,transparent 49.7%,#abc 50%,transparent 50.3%);padding:6px 0"><div style="height:16px;background:'+colors[x>=0?1:2]+';width:'+Math.abs(x)*28+'%;margin-left:'+(50+28*Math.min(x,0))+'%"></div></div>'+fmt(x)+'</div>').join('')
 }else if(mode==='state'){
   const [name,c]=a,p=name==='50B Dense'?50:500,actor=.016*p,ref=.002*p,critic=actor*c/100,total=actor+ref+critic
   out='蓝色 Actor · 绿色 Critic · 橙色 Reference（TB）<p>PPO　'+fmt(total)+bar([actor,critic,ref],total)+'GRPO　'+fmt(actor+ref)+bar([actor,0,ref],total)+'节省 <b>'+fmt(critic)+' TB</b>，全局逻辑状态，不含激活。'
   out+=plot('状态合计（TB）','Critic / Actor（%）',0,100,c,[['PPO',x=>actor*(1+x/100)+ref],['GRPO',()=>actor+ref]])
 }else if(mode==='sample'){
   const p=a[0]/100,g=a[1],q=(x,n)=>1-x**n-(1-x)**n
   out='有差异 <b>'+percent(q(p,g))+'</b>　全同 <b>'+percent(1-q(p,g))+'</b><p>全对 '+percent(p**g)+'　全错 '+percent((1-p)**g)+bar([p**g,(1-p)**g,q(p,g)])+'蓝色全对，绿色全错，橙色混合。每个混合组平均需生成 '+(q(p,g)?fmt(g/q(p,g),2):'∞')+' 条回答。'
   const count=a[2],length=a[3],mixed=q(p,g)
   out+='<h4>相同生成预算下的期望值</h4>共 '+(count*length).toLocaleString('en-US')+' 个动作 Token，验证 '+count+' 次。'
   out+=table(['组大小','混合组','保留回答','全同组 Token'],[4,8,16,32].map(n=>{
     const rate=q(p,n)
     return [(g===n?'● ':'')+n,fmt(count*rate/n,2),fmt(count*rate,2),Math.round(count*(1-rate)*length).toLocaleString('en-US')]
   }))
   out+='<p>选中 G='+g+'，折算每 100 条生成约得到 <b>'+fmt(100*mixed/g,2)+'</b> 个混合组。</p>'
   out+=plot('出现成败对照的概率','单次成功率 p',0,1,p,[4,8,16,32].map(n=>['G='+n,x=>q(x,n)]))
 }else if(mode==='length'){
   const [u,v]=a,t=u+v
   out='蓝色 A · 绿色 D<p>GRPO　50% / 50%'+bar([1,1],2)+'DAPO　'+percent(u/t)+' / '+percent(v/t)+bar(a,t)
   out+=table(['单位置系数','A','D'],[['GRPO',.5/u,.5/v],['DAPO',1/t,1/t]].map(([l,x,y])=>[l,x.toExponential(3),y.toExponential(3)]))
   out+=plot('D 的整条权重','D 长度（Token）',128,8192,v,[['GRPO',()=>.5],['DAPO',x=>x/(x+u)]])
 }else if(mode==='gate'){
   const [sign,r,h,pos,neg,cap]=a,positive=sign==='正',tau=positive?pos:neg
   const hard=hi=>x=>(positive?x>hi:x<.8)?0:x
   out='纵轴给出乘在优势与对数概率梯度前的系数。硬裁剪在边界点取未裁剪侧。'
   out+=plot('梯度系数（无量纲）','概率比 ρ',.1,2,r,[['PPO / GRPO',hard(1.2)],['DAPO',hard(h)],['CISPO '+cap,x=>Math.max(cap==='仅上界'?0:.8,Math.min(x,1.2))],['SAPO',x=>x/Math.cosh(tau*(x-1)/2)**2]])
 }else if(mode==='route'){
   const [n,k,b]=a,mem=t=>n*48*t*b/2**20,active=t=>39.340422144+(t-16)*48*.040108032
   out='48 层，每层 1 个共享专家 + 256 选 '+k+'。绿色表示选中数量，格子按编号顺序示意。<div style="display:grid;grid-template-columns:repeat(32,1fr);gap:2px;margin:16px 0">'+Array.from({length:256},(_,i)=>'<i style="height:8px;background:'+(i<k?colors[1]:'#dbe4ec')+'"></i>').join('')+'</div>激活骨干约 '+fmt(active(k))+'B，总骨干 501.385B。'
   out+=plot('编号存储（MiB）','Top-k',1,32,k,[['路由记录',mem]])+plot('激活骨干（B）','Top-k',1,32,k,[['含输入嵌入',active]])
 }else{
   const [b,g,s,d,m]=a,unit=b*g*16*d*d*2/2**20
   out='BF16 · 16 × '+d+' × '+d+'　每批 '+b*g+' 张图。<p>共 <b>'+b*g*s*m+'</b> 次单样本模型求值，保留每一步的端点，不存内部求解阶段。'
   out+=plot('潜变量存储（MiB）','采样步数',1,64,s,[['全部端点',x=>(x+1)*unit],['仅成图潜变量',()=>unit]])
 }
 $('#result').innerHTML=out
}
function reset(){
 fields.forEach((e,i)=>{if(e.tagName==='SELECT')e.selectedIndex=defs[i][2];else e.value=defs[i][4]})
 render()
}
$('#reset').onclick=reset
$('#controls').oninput=render
reset()
let lastWidth=innerWidth
new ResizeObserver(()=>{
 if(lastWidth!==innerWidth){lastWidth=innerWidth;render()}
 if(frameElement)frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+3)+'px'
}).observe($('main'))
