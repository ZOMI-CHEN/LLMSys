// Run numerical checks with node reward.js
const sigmoid=x=>1/(1+Math.exp(-x))
function dpo(a,b,beta){
 const win=beta*(a+15),lose=beta*(b+14),z=win-lose
 return [win,lose,sigmoid(z),Math.log1p(Math.exp(-z)),beta*sigmoid(-z)]
}
function best(n,p,q){
 const safe=(1-q)**n,poor=(1-q-p)**n
 return [1-.2*safe-.6*poor,.1+.9*safe-.8*poor]
}
function load(B,P,K,L,J,M,H,R,E){
 const n=B*K,t=n*(P+L),d=n*J*R
 const backbone=[50416609280,501384950784][M],v=[248320,131072][M]
 const full=2*(backbone+8e10)/1e9
 const extra=[full-2*(v*6144-6145)/1e9,full,0,full,0][H]
 const forward=[t,t*R,0,t,0][H],decode=H===1?d:0
 return {n,t,d,full,extra,forward,decode,per:(forward+decode)/(n*E/100)}
}
// Fit one pair with a fraction q of votes for A.
function votes(d,q){
 const softplus=x=>Math.max(x,0)+Math.log1p(Math.exp(-Math.abs(x)))
 return [q*softplus(-d)+(1-q)*softplus(d),softplus(-d)]
}
// Frozen MoE geometry. The active pool limits which experts can be reached.
function coverage(m,pool){
 const unique=pool*(1-(1-16/pool)**m)
 return {unique,gb:unique*40108032*2/1e9}
}
if(typeof document==='undefined'){
 const assert=require('node:assert/strict')
 const near=(x,y)=>assert(Math.abs(x-y)<1e-7)
 near(coverage(1,256).unique,16)
 near(coverage(64,16).unique,16)

 let u=0
 for(let m=1;m<=128;m++){
   u+=16*(1-u/256)
   near(coverage(m,256).unique,u)
 }
 const d=Math.log(4)
 near(votes(d,.8)[0],-.8*Math.log(.8)-.2*Math.log(.2))
 near(dpo(-14,-18,.2)[3],dpo(-12,-16,.2)[3])
 const [w,l,p,c,g]=dpo(-12,-16,.2)
 near(w,.6);near(l,-.4);near(p,.73105858);near(c,.31326169)
 near(g,(dpo(-12,-16.00001,.2)[3]-dpo(-12,-15.99999,.2)[3])/-.00002)
 for(let n=1;n<=64;n++)near(best(n,.3,0)[1],1-.8*.7**n)
 for(let m=0;m<2;m++)for(let h=0;h<5;h++){
 const a=load(64,512,8,2048,512,m,h,1,80)
 assert.equal(a.t,1310720);assert.equal(a.d,262144)
 near(a.full,[260.83321856,1162.769901568][m])
 near(a.per,[3200,3840,0,3200,0][h])
 }
 console.log('Votes, expert coverage, DPO, best-of-N and 10 model paths passed')
}else{
const $=id=>document.getElementById(id),fmt=x=>x.toLocaleString('en-US',{maximumFractionDigits:3})
const pct=x=>(100*x).toFixed(1)+'%',col=['#2873ae','#008477','#b85931']
let values,params,render
function plot(end,at,fn,names,unit,min=0){
 const canvas=$('plot'),w=canvas.clientWidth,h=225
 canvas.width=w*2;canvas.height=h*2
 const ctx=canvas.getContext('2d');ctx.scale(2,2);ctx.font='12px system-ui'
 const xs=Array.from({length:161},(_,i)=>min+(end-min)*i/160),ys=xs.map(fn)
 const max=Math.max(1,...ys.flat()),X=x=>46+(w-72)*(x-min)/(end-min),Y=y=>185-y/max*158
 ctx.textAlign='right'
 for(let i=0;i<=4;i++){
 const y=Y(max*i/4);ctx.fillStyle='#526473';ctx.fillText(fmt(+(max*i/4).toPrecision(3)),43,y+4)
 ctx.fillStyle='#dee7e8';ctx.fillRect(46,y,w-72,1)
 }
 ctx.fillStyle='#526473';ctx.textAlign='center'
 for(let i=0;i<=4;i++){let x=min+(end-min)*i/4;ctx.fillText(fmt(min===1?Math.round(x):x),X(x),205)}
 ctx.fillRect(X(at),20,1,165)
 names.forEach((n,j)=>{
 ctx.strokeStyle=ctx.fillStyle=col[j];ctx.lineWidth=2.5;ctx.beginPath()
 xs.forEach((x,i)=>ctx.lineTo(X(x),Y(ys[i][j])));ctx.stroke()
 ctx.beginPath();ctx.arc(X(at),Y(fn(at)[j]),4,0,7);ctx.fill()
 })
 $('legend').innerHTML=names.map((n,j)=>'<b style="color:'+col[j]+'">● '+n+'</b>').join('　')+'<br>'+unit
}
function metrics(...pairs){
 $('results').innerHTML=pairs.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('')
}
function bar(name,v,max,i){
 return '<div class="row">'+name+' <b>'+fmt(v)+'</b></div><div class="track"><div style="height:100%;background:'+col[i]+';width:'+100*v/max+'%"></div></div>'
}
const mode=document.body.dataset.lab
if(mode==='votes'){
 params=[['十票中选择 A 的票数',8,6,10,1],['奖励差 d',1.4,-4,6,.1]]
 render=([a,d])=>{
 const q=a/10,f=x=>votes(x,q),[all,one]=f(d)
 $('flow').textContent='同题独立投票 → A 获 '+a+' 票，B 获 '+(10-a)+' 票 → 比较两种标签'
 metrics(['预测胜率',pct(sigmoid(d))],['保留票数的最优分差',a===10?'趋向正无穷':fmt(Math.log(a/(10-a)))],['平均损失',all.toFixed(4)],['仅留胜负的损失',one.toFixed(4)],['平均损失对 d 的导数',(sigmoid(d)-q).toFixed(4)])
 plot(6,d,f,['逐票平均','仅留 A 胜'],'横轴为 A 与 B 的奖励差，纵轴为负对数似然（自然对数）',-4)
 }
}else if(mode==='coverage'){
 params=[['同层 Token 数',64,1,128,1],['可达专家数',128,16,256,16]]
 render=([m,pool])=>{
 const a=coverage(m,pool),base=coverage(m,256)
 $('flow').textContent='48 层 DSA · 观察其中一层 → '+m+' 个 Token → 每个从 '+pool+' 个可达专家中选 16 个 → 合并专家编号'
 metrics(['路由次数',fmt(16*m)],['期望不同专家数',fmt(a.unique)],['涉及的路由权重 (GB)',fmt(a.gb)],['全层路由权重 (GB)',fmt(coverage(1,16).gb*16)],['均匀基线 (GB)',fmt(base.gb)])
 $('bars').innerHTML=bar('期望覆盖 · '+pool+' 个可达',a.unique,256,1)+bar('全层部署 · 路由专家数',256,256,0)
 plot(128,m,x=>[coverage(Math.round(x),256).unique,coverage(Math.round(x),pool).unique],['全部可达','限制可达集合'],'横轴为同层 Token 数，纵轴为期望不同路由专家数。两条线在全可达时重合。',1)
 }
}else if(mode==='dpo'){
 params=[['A · log π',-12,-24,-4,.5],['B · log π',-16,-24,-4,.5],['β',.2,.05,1,.05]]
 render=([a,b,k])=>{
 const [u,v,p,c,g]=dpo(a,b,k)
 metrics(['A 隐式奖励',u.toFixed(3)],['B 隐式奖励',v.toFixed(3)],['评审选 A 的预测概率',pct(p)],['DPO Loss',c.toFixed(4)],['只留 A 胜 · 对 h 的导数',(-g).toFixed(4)],['八比二 · 对 h 的导数',(k*(p-.8)).toFixed(4)])
 $('flow').textContent='参考 A、B 为 −15、−14，差值 −1　→　策略差值 '+fmt(a-b)+'　→　相对边际 h = '+fmt(a-b+1)
 plot(20,a-b,x=>[sigmoid(k*(x+1)),k*sigmoid(-k*(x+1))],['预测选 A 的概率','只留 A 胜的梯度绝对值'],'横轴为策略序列对数概率差，纵轴无量纲',-20)
 }
}else if(mode==='risk'){
 params=[['候选数 N',8,1,64,1],['优质概率 (%)',30,5,70,1],['漏洞概率 (%)',3,0,20,1]]
 render=([n,p,q])=>{
 const f=x=>best(Math.max(1,Math.round(x)),p/100,q/100),a=f(n)
 const peak=Array.from({length:64},(_,i)=>i+1).reduce((x,y)=>f(y)[1]>f(x)[1]?y:x)
 metrics(['代理奖励',fmt(a[0])],['真实任务质量',fmt(a[1])],['选中漏洞概率',pct(1-(1-q/100)**n)],['质量最高的 N',q?peak:'64'])
 $('flow').textContent='独立采样 N 次 → 代理分最高者入选 → 独立复核'
 plot(64,n,f,['代理奖励','真实任务质量'],'横轴为候选数 N（取整），纵轴为期望分数',1)
 }
}else if(mode==='process'){
 params=[['第 2 步评分 (%)',10,0,100,1],['修正评分 (%)',80,0,100,1],['附加步骤数',0,0,24,1]]
 render=([b,c,m])=>{
 const f=x=>{const seq=[.95,b/100,c/100,.95,...Array(Math.round(x)).fill(.95)]
 return [Math.min(...seq),seq.reduce((a,b)=>a+b)/seq.length,seq.reduce((a,b)=>a*b)]}
 $('flow').textContent='共享骨干 → '+(m+4)+' 个步骤读出点　|　0.95 → '+fmt(b/100)+' → '+fmt(c/100)+' → 0.95'+(m?' × '+(m+1):'')
 const names=['最小值','平均值','连乘']
 metrics(['结果奖励','1.000'],...f(m).map((v,i)=>[names[i],v.toFixed(4)]))
 plot(24,m,f,names,'横轴为附加步骤数（取整），纵轴为过程聚合分')
 }
}else{
 params=[['Prompt 数量',64,8,128,8],['Prompt 长度 (Token)',512,128,4096,128],['每题候选数',8,2,32,2],['回答长度 (Token)',2048,256,8192,256],['评语长度 (Token)',512,128,4096,128],['模型',0,['LLMSys-50B Dense','LLMSys-500B-A40 MoE']],['反馈路径',1,['Scalar RM','Generative RM','外部 Verifier','DPO · 在线算参考值','DPO · 预计算参考值']],['每候选评审次数',1,1,8,1],['有效反馈率 (%)',80,5,100,5]]
 render=([B,P,K,L,J,M,H,R,E])=>{
 const a=load(B,P,K,L,J,M,H,R,E),gen=a.t*R+a.d
 $('flow').textContent=(M?'48 层 DSA · 256 选 16 + 1 共享专家':'64 层 · 16 × (3 GDN + 1 GQA)')+' → '+['末位标量头','LM Head → '+R+' 次评语生成','外部执行 × '+fmt(a.n),'冻结参考前向 → '+fmt(a.n/2)+' 对','读缓存 → '+fmt(a.n/2)+' 对'][H]
 metrics(['候选回答总数',fmt(a.n)],['策略生成 Token',fmt(H<3?a.n*L:0)],['策略 Prefill Token',fmt(H<3?a.n*P:0)],['奖励或参考输入 Token',fmt(a.forward)],['奖励输出 Token',fmt(a.decode)],['额外权重 GB',fmt(a.extra)],['每有效回答额外 Token',fmt(a.per)])
 $('bars').innerHTML='<b>同批候选的评分对照 · Token</b>'+bar('Scalar RM · 仅 Forward',a.t,gen,0)+bar('Generative RM · Prefill + Decode',gen,gen,1)+'<p>生成式评审额外输出 '+fmt(a.d)+' Token，合计比单次标量评分多 '+pct(gen/a.t-1)+'。独立处理，不计额外模板、前缀复用与补齐。逻辑长度不代表耗时。</p>'
 plot(32,K,x=>[B*x*(P+L)/1e6,B*x*R*(P+L+J)/1e6],['标量前向','生成式总量'],'横轴为候选数，纵轴为百万 Token（独立评分）')
 }
}
$('controls').innerHTML=params.map(([n,v,a,b,s],i)=>'<label>'+n+(Array.isArray(a)?'<select>'+a.map(t=>'<option>'+t+'</option>').join('')+'</select>':'<output></output><input type="range" min="'+a+'" max="'+b+'" step="'+s+'">')+'</label>').join('')
function update(reset){
 values=Array.from(document.querySelectorAll('select,input'),(el,i)=>{
 const key=el.tagName==='SELECT'?'selectedIndex':'value'
 if(reset===true)el[key]=params[i][1]
 if(key==='value')el.previousElementSibling.value=fmt(+el.value)
 return +el[key]
 })
 render(values)
}
$('controls').oninput=update;$('reset').onclick=()=>update(true);update(true)
new ResizeObserver(()=>{render(values);if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+6+'px'}).observe(document.querySelector('main'))
}
