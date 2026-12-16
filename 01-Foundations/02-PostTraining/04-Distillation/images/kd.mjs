import {models,soft,kl,drift,cost,budget} from './model.mjs'
const $=s=>document.querySelector(s), mode=location.hash.slice(1)||'cache'
const choices=models.slice(1,3).map(x=>x[0])
const settings={
 temp:['温度与分布对齐',['温度 τ',1,0.5,8,.1],['学生第三项 Logit',0,-4,6,.1]],
 drift:['前缀偏移与错误恢复',['偏离概率 (%)',2,0,20,1],['恢复概率 (%)',10,0,100,1],['生成步数',64,1,256,1],['在线轨迹占比 (%)',50,0,100,5]],
 flow:['少步生成与积分误差',['学生步数',2,1,16,1],['衰减率 a',1,.1,1.9,.1],['教师步数',32,16,64,16]],
 cache:['蒸馏数据存储成本计算器',['监督 Token 数（亿）',10,1,100,1],['教师词表大小',0,models.map(x=>x[0]+' · '+x[1])],['稀疏 Logits 保留数量',64,1,512,1],['有效带宽 (GB/s)',25,1,200,1],['消费速率 (千 Token/s)',100,10,1000,10]],
 compute:['模型结构与在线计算量',['教师',1,choices],['学生',0,choices],['每条轨迹评分教师数',1,1,4,1],['处理 Token 数（百万）',10,1,100,1]]
}
const [title,...args]=settings[mode],canvas=$('canvas'),ctx=canvas.getContext('2d')
$('h3').textContent=title
const inputs=args.map(([name,v,min,max,step])=>{
 const l=document.createElement('label')
 l.innerHTML=name+'<span class="reading"></span>'+(max?'<input type="range" min="'+min+'" max="'+max+'" step="'+step+'">':'<select>'+min.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select>')
 $('#controls').append(l)
 const el=l.lastChild
 el.value=v
 el.oninput=render
 return el
})
$('#reset').onclick=()=>{inputs.forEach((el,i)=>el.value=args[i][1]);render()}
const fmt=x=>+x.toPrecision(4),colors=['#2267a1','#c25416','#18745b']
let cursor,points,labels,axis
function read(i){
 cursor=Math.max(0,Math.min(points.length-1,i))
 const [x,...ys]=points[cursor]
 $('output').textContent=axis+' = '+fmt(x)+'　'+ys.map((y,j)=>labels[j]+' '+fmt(y)).join(' · ')
}
canvas.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();read(cursor+(e.key==='ArrowLeft'?-1:1))}}
canvas.onpointermove=e=>read(Math.round((e.offsetX-48)/(canvas.clientWidth-74)*(points.length-1)))
function plot(xname,yname,names,lo,hi,step,current,f){
 axis=xname;labels=names
 points=Array.from({length:Math.round((hi-lo)/step)+1},(_,i)=>[lo+i*step,...f(lo+i*step)])
 $('#legend').innerHTML=names.map((s,i)=>'<span style="color:'+colors[i]+'">━ '+s+'</span>').join('')
 const w=canvas.clientWidth,scale=devicePixelRatio||1
 canvas.width=w*scale;canvas.height=244*scale;ctx.scale(scale,scale)
 const ymax=Math.max(1e-6,...points.flatMap(p=>p.slice(1))),X=x=>48+(w-74)*(x-lo)/(hi-lo),Y=y=>192-158*y/ymax
 ctx.font='12px system-ui';ctx.fillStyle='#415462';ctx.fillText(yname,0,15)
 ctx.textAlign='right'
 for(let k=0;k<=4;k++){
  const y=ymax*k/4
  ctx.fillText(+y.toPrecision(3),45,Y(y)+4);ctx.fillStyle='#dfe6ea';ctx.fillRect(48,Y(y),w-74,1);ctx.fillStyle='#415462'
 }
 ctx.textAlign='center'
 for(let k=0;k<3;k++){let x=Math.round((hi-lo)/step*k/2)*step+lo;ctx.fillText(fmt(x),X(x),210)}
 ctx.fillText(xname,w/2,235);ctx.fillRect(X(current),28,1,165)
 names.forEach((s,j)=>{
  ctx.beginPath();ctx.strokeStyle=ctx.fillStyle=colors[j];ctx.lineWidth=2
  points.forEach(p=>ctx.lineTo(X(p[0]),Y(p[j+1])));ctx.stroke()
  ctx.beginPath();ctx.arc(X(current),Y(f(current)[j]),4,0,7);ctx.fill()
 })
 read(Math.round((current-lo)/step))
}
function show(path,stats,note){
 $('#path').innerHTML=path
 $('#result').innerHTML=Object.entries(stats).map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('')
 $('small').textContent=note+' 竖线为当前设置。悬停或聚焦曲线后按左右键读数。'
}
function structure(i,role){
 const [name,v,,,depth]=models[i+1]
 const block=(s,c)=>'<span class="tile '+c+'">'+s+'</span>'
 const layers=i?block('DSA','blue')+block('路由 16 / 256 ＋ 共享 1','green'):
  block('GDN × 3','blue')+block('Gated GQA × 1','blue')+block('每层 SwiGLU FFN','green')
 return '<div class="branch"><strong>'+role+' · '+name+'</strong><br>词表 '+v+' → 6144 维<div class="stack">'+layers+
 '</div>× '+(i?depth+' 层':depth/4+' 组，共 '+depth+' 层')+' → LM Head</div>'
}
function render(){
 const [a,b,c,d,e]=inputs.map((el,i)=>{
  if(el.type==='range')el.previousSibling.textContent=(mode==='cache'&&i===2?'Top-':'')+el.value
  return +el.value
 })
 if(mode==='temp'){
  const p=t=>soft([4,3,0],t),q=t=>soft([3,1,b],t),f=t=>[kl(p(t),q(t)),kl(q(t),p(t))]
  const dist=v=>v.map(x=>(100*x).toFixed(2)+'%').join('　')
  show('教师 [4, 3, 0] → '+dist(p(a))+'<br>学生 [3, 1, '+b+'] → '+dist(q(a)),{'正向 KL':fmt(f(a)[0]),'反向 KL':fmt(f(a)[1]),'τ² × 正向 KL':fmt(a*a*f(a)[0])},'自然对数。曲线为未缩放散度，教师与学生同步改变温度。')
  plot('温度 τ','散度 (nat)',['正向 KL','反向 KL'],.5,8,.1,a,f)
 }else if(mode==='drift'){
  const f=n=>{const [u,v,mean]=drift(a/100,b/100,n);return [100*u,100*v,d*mean]},p=f(c)
  show('正常 → 偏离 ('+a+'%)　偏离 → 正常 ('+b+'%)<br>固定轨迹 '+(100-d)+'% ＋ 学生采样 '+d+'%',{'至少偏离过':fmt(p[0])+'%','当前偏离':fmt(p[1])+'%','混合监督全程占比':fmt(p[2])+'%'},'每步预测读取前一步的状态，固定轨迹全程正常。混合比例只改变采到的状态，恢复率由你独立指定。')
  plot('生成步数','概率 (%)',['累计偏离','当前偏离','混合监督全程占比'],0,256,1,c,f)
 }else if(mode==='flow'){
  const end=(1-b/c)**c, f=n=>[Math.abs((1-b/n)**n-end),Math.abs(end**(1/n)**n-end)]
  show('教师 '+c+' 步 → 学生 '+a+' 步　每步乘数 '+fmt(end**(1/a)),{'教师终点':fmt(end),'直接减步终点':fmt((1-b/a)**a),'解析终点':fmt(Math.exp(-b))},'标量线性方程。学生精确匹配教师端点，未模拟神经网络拟合误差。')
  plot('学生步数','相对教师的绝对误差',['直接 Euler','匹配端点'],1,16,1,a,f)
 }else if(mode==='cache'){
  const v=models[b][1],[full,top,id]=cost(v,c,a*1e8),need=2*v*e/1e6
  show('完整分布 → Top-'+c+' 分数与 ID → 仅序列 ID<br>全量所需 '+fmt(need)+' GB/s，'+(need>d?'超过':'未超过')+'带宽。可持续上限 '+fmt(d*1e6/(2*v))+' 千 Token/s<br>稀疏所需 '+fmt(6*c*e/1000)+' MB/s，当前带宽最多支持 K = '+Math.min(v,Math.floor(d*1e6/(6*e)))+'（上限为词表大小）',{'完整 Logits（BF16）':fmt(full/1e12)+' TB','Top-K Logits + ID':fmt(top/1e9)+' GB','序列 Token ID':fmt(id/1e9)+' GB','加 FP32 归一化项':fmt((top+id)/1e9)+' GB','Top-K 压缩比':(full/top).toFixed(1)+' 倍','全量读取':fmt(full/1e9/d)+' s','稀疏读取':fmt(top/1e9/d)+' s'},'Logit 2 B，ID 4 B。十进制单位。仅标明归一化项的读数包含每位置额外 4 B，带宽按基础载荷计算。')
  plot('保留项 K','所需带宽 (MB/s)',['分数 + ID','仅 ID',...(d*1000<=4*e?['可用带宽']:[])],1,512,1,c,k=>[6*k*e/1000,4*e/1000,...(d*1000<=4*e?[d*1000]:[])])
 }else{
  const f=n=>budget(a+1,b+1,n,c),p=f(d)
  show('<div class="pair">'+structure(b,'学生')+structure(a,'教师 × '+c)+'</div>学生生成 → '+(a===b?'同配置评分':'跨词表对齐（假设重分词后等长）')+' → 学生更新',{'教师 Backbone 权重':fmt(2*c*models[a+1][2])+' GB','教师评分':fmt(p[0])+' PFLOP','学生生成':fmt(p[1])+' PFLOP','学生更新':fmt(p[2])+' PFLOP'},'每位教师独立驻留。BF16 仅计 Backbone，按激活参数估算，不含额外表、注意力二次项与通信。')
  plot('处理 Token 数（百万）','计算量 (PFLOP)',['教师评分','学生生成','学生更新'],1,100,1,d,f)
 }
}
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+(mode==='flow'?14:3)+'px'}).observe(document.body)
new ResizeObserver(render).observe(canvas)
render()
