const mode=location.search.slice(1)||'A', $=s=>document.querySelector(s)
const c={...base,M:128,L:4096,B:8,skew:25,R:10,H:16,T:81,cond:256,other:1,net:100,ns:10,kind:0,alpha:2,overlap:50,cap:256,re:0}
if(mode==='S')c.L=32768
if(mode==='H')Object.assign(c,{M:512,peak:2000,b:8,s:128})
Object.assign(c,{intensity:1500,seq:8192,copy:16})
const ms=[1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192],pow=n=>Array.from({length:n},(_,i)=>2**i)
const colors=['#137869','#bb5422','#485fb0','#984580'],num=x=>Number(x.toPrecision(4)),mb=x=>num(x/Mi)
let data,graphs
$('h3').textContent={A:'权重复用与带宽拐点',B:'矩阵转向与尾波',C:'从输入结构到重复投影',D:'专家分布与分组计算',P:'序列切分与配对计算',G:'训练投影与梯度累积',F:'归约与融合',T:'FFN 训练负载与资源敏感性仿真',S:'Decode · 权重与状态访问',W:'单 token 训练计算构成',R:'TPU 8t 与 8i · FP4 理论上界',H:'七种负载的相对速度',U:'Blackwell · 异步复制实测'}[mode]
function input(k,name,values,unit=''){
 const label=document.createElement('label'),cat=typeof values[0]==='string'
 label.innerHTML=name+'<b></b>'+(cat?'<select>'+values.map(x=>'<option>'+x+'</option>').join('')+'</select>':'<input type="range" min="0" max="'+(values.length-1)+'">')
 $('#controls').append(label)
 const el=label.lastChild
 el.setAttribute('aria-label',name)
 if(cat)el.selectedIndex=c[k];else el.value=values.indexOf(c[k])
 el.oninput=()=>{c[k]=cat?el.selectedIndex:values[+el.value];label.firstElementChild.textContent=cat?'':c[k]+' '+unit;if(!cat)el.setAttribute('aria-valuetext',c[k]+' '+unit);render()}
 if(!cat){label.firstElementChild.textContent=c[k]+' '+unit;el.setAttribute('aria-valuetext',c[k]+' '+unit)}
}
if(mode==='R'){
 input('intensity','算术强度',Array.from({length:301},(_,i)=>10*i),'FLOP/B')
}else if(mode==='W'){
 input('seq','序列长度',pow(7).map(x=>2048*x),'token')
}else if(mode==='U'){
 input('copy','在途数据',copyData.map(x=>x[0]),'KiB/SM')
}else if(mode==='H'){
 input('M','训练微批',ms.slice(7),'行')
 input('skew','专家最忙卡超均值',[0,25,50,75,100],'%')
 input('peak','B · 矩阵峰值',[1000,1500,2000,2500,3000],'TFLOP/s')
 input('s','C · SRAM',[16,32,64,128,256],'MiB')
}else if(mode==='P'){
 input('L','单序列长度',pow(11).map(i=>i*128),'token')
 input('B','独立序列数',pow(8))
}else if(mode==='S'){
 input('L','历史长度',pow(13).map(i=>i*64),'行')
 input('B','并发请求',pow(8))
}else{
 if('ADGFT'.includes(mode))input('M','有效行数',mode==='T'?ms.slice(7):ms)
 if(mode==='T'){
 input('kind','骨干模型',['50B Dense','500B-A40 MoE'])
 input('cap','可用显存',[80,96,128,192,216,256,288,320,512],'GB')
 input('re','重算比例',[0,25,50,75,100],'%')
 input('net','链路带宽',[25,50,100,200,400,800],'GB/s')
 input('alpha','每轮启动',[0,1,2,4,8,16],'μs')
 input('overlap','可重叠计算占比',[0,25,50,75,100],'%')
 input('skew','专家最忙卡超均值',[0,25,50,75,100],'%')
 }
 if(mode==='F')input('ns','每级归约',[2,5,10,20,40],'ns')
 if(mode==='A'){
 input('res','跨调用权重',['全部冷读','预留至多一半'])
 input('fmt','输入与权重',['BF16 × BF16','训练 FP8 × FP8','推理 BF16 × INT8','推理 BF16 × INT4'])
 }
 if(mode==='C'){
 input('H','动作步数',[4,8,16,32,64])
 input('cond','视觉语言条件',[64,128,256,512,1024],'行')
 input('T','视频帧数',[1,17,33,49,65,81,97,121])
 input('R','网络评估次数',[1,4,8,10,16,20,30,40,80])
 input('other','每个任务其余总耗时',[0,1,5,10,50,100,500,1000],'ms')
 }
 if(mode==='D'){input('skew','集中到热点的比例',[0,10,25,50,75,100],'%');input('net','每方向链路',[25,50,100,200,400],'GB/s')}
 if(mode!=='F'){
 input('u','块高',[16,32,64,128])
 input('v','块宽',[16,32,64,128])
 input('l','并行块数',pow(8))
 input('s','片上缓冲',[16,32,64,128,256,512],'MiB')
 input('p','矩阵峰值',[100,200,300,600,900,1000,1200,1800],'TFLOP/s')
 input('on','片上带宽',[10,20,30,60,120,240],'TB/s')
 }
 input('h','每次发射',[0,.5,1,2,4,8,16],'μs')
}
if(mode==='T')$('h3').insertAdjacentHTML('afterend','<p>128 卡 × 8192 行 = 2²⁰ 行/步，为预训练全局批量的四分之一。公共权重和梯度复制，路由专家及优化器状态分片。时间仅计 FFN、所列更新与通信项，显存仅计选定状态和激活。未计 Attention 与词表计算、N-gram 表、运行时工作空间。结果为教学估算。</p>')
if(mode==='A'){
 const presets=document.createElement('div')
 $('#controls').before(presets)
 for(const [m,label] of [[1,'单请求 Decode'],[128,'批量 Decode'],[4096,'训练投影']]){
  const button=document.createElement('button')
  button.textContent=label+' · '+m
  button.onclick=()=>{const el=$('input');el.value=ms.indexOf(m);el.dispatchEvent(new Event('input'))}
  presets.append(button)
 }
}
if(!'PWRU'.includes(mode))input('b',mode==='H'?'C · HBM 带宽':'外存带宽',[.5,1,2,3,4,6,8,12],'TB/s')
function chart(title,keys,rows,log=false,point=null,marks=[]){
 data.push([title],keys,...rows);if(point)data.push(['工作点',...point])
 const X=log?Math.log2:x=>x,Y=log?Math.log2:x=>x
 const xs=rows.map(r=>X(r[0])),ys=rows.flatMap(r=>r.slice(1).map(Y))
 if(point)ys.push(Y(point[1]))
 const lo=log?Math.floor(min(...ys)):0,hi=max(lo+1e-6,...ys)
 const x=v=>76+486*(X(v)-xs[0])/(xs.at(-1)-xs[0]),y=v=>211-185*(Y(v)-lo)/(hi-lo||1)
 let g='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 255" font-size="17" fill="#354e61">'
 for(let i=0;i<=4;i++){
 const a=lo+(hi-lo)*i/4,b=xs[0]+(xs.at(-1)-xs[0])*i/4
 g+='<path d="M76 '+(211-i*46.25)+'h486" stroke="#d6e3e6"/><text text-anchor="end" x="71" y="'+(216-i*46.25)+'">'+Number((log?2**a:a).toPrecision(3))+'</text><text x="'+(76+i*121.5)+'" y="239" text-anchor="middle">'+Number((log?2**b:b).toPrecision(3))+'</text>'
 }
 keys.slice(1).forEach((k,i)=>{g+='<polyline fill="none" stroke="'+colors[i]+'" stroke-width="3" points="'+rows.map(r=>x(r[0])+','+y(r[i+1])).join(' ')+'"/>'})
 marks.forEach(([v,w,label,dy,dx])=>{
  g+='<path d="M'+x(v)+' 211V'+y(w)+'" stroke="#626b75" stroke-dasharray="5 4"/><circle cx="'+x(v)+'" cy="'+y(w)+'" r="4" fill="#203348"/><text text-anchor="middle" x="'+(x(v)+dx)+'" y="'+(y(w)+dy)+'">'+label+'</text>'
 })
 if(point)g+='<circle cx="'+x(point[0])+'" cy="'+y(point[1])+'" r="7" fill="#cb4316" stroke="white"/>'
 g+='</svg>';graphs.push([title+' · '+keys.join(' / '),g])
 return '<section><strong>'+title+'</strong><small>横轴 '+keys[0]+(log?' · 双对数':'')+'</small>'+keys.slice(1).map((s,i)=>'<i style="background:'+colors[i]+'"></i>'+s).join(' ')+g+'</section>'
}
// Reuse the same vector drawing for screen and SVG export.
function bars(title,labels,keys,values,stacked){
 const pal=[...colors,'#a67916','#754997','#396477','#9c463c','#4f7c30']
 data.push([title],['case',...keys],...labels.map((v,i)=>[v,...values[i]]))
 const sum=a=>a.reduce((p,q)=>p+q,0)
 const peak=max(...values.map(a=>stacked?sum(a):max(...a)))
 const h=stacked?42:67
 let g='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 '+(h*values.length+8)+'" font-size="17" fill="#234459">'
 values.forEach((a,i)=>{
  const y=6+i*h
  g+='<text x="2" y="'+(y+h/2+4)+'">'+labels[i]+'</text>'
  let x=136
  a.forEach((v,j)=>{
   const w=373*v/peak,t=y+(stacked?0:j*20)
   g+='<rect x="'+x+'" y="'+t+'" height="'+(stacked?31:17)+'" width="'+w+'" fill="'+pal[j]+'"><title>'+keys[j]+' · '+num(v)+'</title></rect>'
   if(stacked)x+=w
   else g+='<text x="'+(x+w+6)+'" y="'+(t+15)+'">'+v.toFixed(2)+'×</text>'
  })
  if(stacked)g+='<text x="'+(x+7)+'" y="'+(y+21)+'">'+num(sum(a))+'</text>'
 })
 g+='</svg>';graphs.push([title,g])
 return '<section><strong>'+title+'</strong><div>'+keys.map((s,i)=>'<i style="background:'+pal[i]+'"></i>'+s).join(' ')+ '</div>'+g+'</section>'
}
function tile(o){
 const {rows:r,cols:n,m}=o
 let s='<svg viewBox="0 0 300 140"><rect x="5" y="5" width="288" height="128" fill="#ffe0bb"/><rect x="5" y="5" width="'+288*o.n/(n*c.v)+'" height="'+128*m/(r*c.u)+'" fill="#208476"/>'
 for(let i=1;i<n;i+=ceil(n/48))s+='<path d="M'+(5+i*288/n)+' 5v128" stroke="white"/>'
 for(let i=1;i<r;i+=ceil(r/24))s+='<path d="M5 '+(5+i*128/r)+'h288" stroke="white"/>'
 return '<section>'+m+' × '+o.n+' 输出 · '+r+' × '+n+' 块'+s+'</svg><small>绿为有效，橙为填充，网格按轴缩放并抽样</small>填充效率 '+num(o.fill*100)+'% · 波次效率 '+num(o.wave*100)+'%</section>'
}
function info(o){
 return '<section>'+num(o.F/1e9)+' GFLOP · 外存 '+mb(o.Q)+' MiB · 片上 '+mb(o.S)+' MiB<br>计算 / 外存 / 片上各 '+[o.compute,o.dram,o.local].map(num).join(' / ')+' μs<br>当前下界 '+num(o.lb)+' μs → <strong>仿真 '+num(o.t)+' μs</strong> · '+num(o.rate)+' TFLOP/s</section>'
}
function render(){
 data=[];graphs=[]
 const g=(m,n=30720,k=6144)=>gemm(m,n,k,c)
 let out=''
 if(mode==='R'){
 const r1=10.1/.008601,r2=12.6/.006528,cross=10.1/.006528
 const xs=[0,r1,cross,r2,3000]
 out='当前上界 · 8t / 8i = '+tpu(c.intensity).map(num).join(' / ')+' PFLOP/s'
 out+=chart('理论上界 · PFLOP/s',['FLOP/B','TPU 8t','TPU 8i'],xs.map(i=>[i,...tpu(i)]),false,[c.intensity,tpu(c.intensity)[0]],[[r1,10.1,'8i · 1174',-15,-42],[cross,10.1,'交叉 1547',42,3],[r2,12.6,'8t · 1930',-8,41]])
 out+='<small>橙点表示当前 8t 工作点。只比较 FP4 峰值与 HBM 带宽，未计内核效率及系统开销。</small>'
 }else if(mode==='H'){
 out='A · 1000 TFLOP/s，4 TB/s，64 MiB。B 只改峰值，C 只改带宽和容量。训练沿用 FFN 估算，其他项只计一次代表投影。'
 out+=bars('速度比 · A = 1',['Dense 训练','MoE 训练','Prefill','Decode 1','Decode 128','视频 DiT','动作 DiT'],['A 基准','B 算力','C 数据供应'],compare(c),false)
 }else if(mode==='U'){
 const row=copyData.find(x=>x[0]===c.copy)
 out='同组最高带宽 · LDGSTS / TMA = '+row.slice(1).map(num).join(' / ')+' TB/s'
 out+=chart('DRAM 带宽 · TB/s',['KiB/SM','LDGSTS','TMA 2D'],copyData,false,row.slice(0,2))
 }else if(mode==='W'){
 const names=['FFN','Attention 投影','配对','GDN','Indexer','Router','LM head','N-gram 投影','其他已计向量']
 const lengths=pow(7).map(x=>2*x+'K'),idx=Math.log2(c.seq/2048)
 const all=Object.values(trainingData),current=all.map(a=>a[idx])
 out='仅计已建模项 · GDN 分块核心、Softmax、Top-K、重算等未计入。'
 out+=bars('当前长度 · GFLOP/token',['50B','500B-A40'],names,current,true)
 out+='<table style="width:100%;text-align:right"><tr><th>GFLOP/token</th><th>50B</th><th>500B-A40</th></tr>'+names.map((n,i)=>'<tr><td>'+n+'</td>'+current.map(a=>'<td>'+num(a[i])+'</td>').join('')+'</tr>').join('')+'</table>'
 all.forEach((a,i)=>{out+=bars((i?'500B-A40':'50B')+' · GFLOP/token',lengths,names,a,true)})
 }else if(mode==='P'){
 const sizes=pow(11).map(i=>i*128), labels=['Dense FFN','GQA','DSA 主路径','Indexer']
 const total=c.B*c.L
 out='合计 '+total+' 行 · 单层前向，Indexer 每四层一次'
 const v=pairs(c.L,c.B)
 out+=v.map((x,i)=>'<div>'+labels[i]+' · '+num(x/1e12)+' TFLOP<div style="height:10px;background:'+colors[i]+';width:'+100*x/max(...v)+'%"></div></div>').join('')
 out+=chart('固定序列数 · TFLOP',['序列长度',...labels],sizes.map(s=>[s,...pairs(s,c.B).map(x=>x/1e12)]),true,[c.L,v[1]/1e12])
 out+=chart('固定总行数 · TFLOP',['独立序列数',...labels],pow(8).map(b=>[b,...pairs(total/b,b).map(x=>x/1e12)]),true,[c.B,v[1]/1e12])
 }else if(mode==='G'){
 const names=['M','Forward','Dgrad','Wgrad']
 const list=ms.map(m=>phases(m,c))
 out='每次更新 8192 行 · 累积 '+8192/c.M+' 次 · 当前输入 '+mb(c.M*12288)+' MiB'
 out+=' · 权重冷读 '+num(720*8192/c.M/1024)+' GiB · 三次乘法累计 '+num(projections(c.M,c))+' ms/更新'
 out+=chart('容量与读取量 · MiB',['M','保存 X','更新累计冷读 W'],ms.map(m=>[m,m*12288/Mi,720*8192/m]),true,[c.M,c.M*12288/Mi])
 out+=chart('单投影每次更新 · ms',['M','累计前反向'],ms.map(m=>[m,projections(m,c)]),true,[c.M,projections(c.M,c)])
 phases(c.M,c).forEach((o,i)=>out+='<strong>'+names[i+1]+'</strong>'+info(o))
 for(const [key,title] of [['rate','有效 TFLOP/s'],['tiles','输出块数'],['t','单次时间 · μs']]){
 out+=chart(title,names,list.map((a,i)=>[ms[i],...a.map(v=>v[key])]),true,[c.M,phases(c.M,c)[0][key]])
 }
 }else if(mode==='F'){
 const ds=[512,1024,2048,4096,6144,8192,16384,32768]
 const a=reduceCost(6144,c.M,c),names=['D','分步','融合 Norm','融合残差','融合量化']
 out='D = 6144 · 归约 '+num(a[0].red)+' μs · 每行可驻留，忽略小向量'
 a.forEach((v,i)=>out+='<section>'+names[i+1]+' · '+v.k+' 次发射 · '+mb(v.traffic)+' MiB · '+num(v.t)+' μs<div style="height:12px;background:'+colors[i]+';width:'+100*v.traffic/a[0].traffic+'%"></div></section>')
 for(const k of ['t','bw'])out+=chart(k==='t'?'耗时 · μs':'有效 TB/s',names,ds.map(d=>[d,...reduceCost(d,c.M,c).map(v=>v[k])]),true,[6144,a[0][k]])
 }else if(mode==='T'){
 const run=(m,r=c.re/100,config=c)=>update(m,r,config),o=run(c.M)
 out='<strong>'+num(o.gb)+' GB / '+c.cap+' GB · '+(o.gb>c.cap?'超出容量，以下为假想时间':num(o.rate)+' token/s/卡')+'</strong>'
 out+='状态 '+num(o.stateGB)+' GB · 保存 '+num(o.actGB)+' GB · 同步 / 专家交换 '+num(o.sync)+' / '+num(o.ep)+' ms'
 const names=['Forward','Dgrad','Wgrad','Recompute','Optimizer','Exposed comm'],pal=[...colors,'#658432','#74533c']
 out+='<section>更新周期 '+num(o.ms)+' ms<div style="display:flex;height:28px">'+o.parts.map((x,i)=>'<div style="background:'+pal[i]+';width:'+100*x/o.ms+'%"></div>').join('')+'</div>'+names.map((n,i)=>'<i style="background:'+pal[i]+'"></i>'+n+' '+num(o.parts[i])+' ms').join(' · ')+'</section>'
 data.push(names,o.parts)
 const ps=[200,600,1000,1800],bs=[1,2,4,8],grid=bs.map(b=>ps.map(p=>run(c.M,c.re/100,{...c,b,p}).rate))
 const top=max(...grid.flat())
 data.push(['TB/s vs TFLOP/s',...ps],...grid.map((row,i)=>[bs[i],...row]))
 out+='<section>每卡 token/s（忽略容量） · 行 TB/s，列 TFLOP/s<table style="width:100%;text-align:center"><tr><th></th>'+ps.map(p=>'<th>'+p+'</th>').join('')+'</tr>'+grid.map((row,j)=>'<tr><th>'+bs[j]+'</th>'+row.map(x=>'<td style="background:rgba(23,153,129,'+(.1+.5*x/top)+')">'+Math.round(x)+'</td>').join('')+'</tr>').join('')+'</table></section>'
 const pts=ms.slice(7).flatMap(m=>[0,.25,.5,.75,1].map(r=>{const z=run(m,r);return [z.gb,z.rate,m,r]})).sort((a,b)=>a[0]-b[0]||b[1]-a[1])
 data.push(['GB','token/s','M','recompute'],...pts)
 const front=pts.filter((p,i)=>pts.slice(0,i).every(q=>q[1]<p[1]))
 const best=front.filter(p=>p[0]<=c.cap).at(-1)
 out+=best?'预算内最高 '+num(best[1])+' token/s · M = '+best[2]+' · 重算 '+best[3]*100+'%':'没有可行点'
 out+=chart('吞吐上沿 · token/s/卡',['GB','可达最高值'],[...front.map(p=>p.slice(0,2)),[pts.at(-1)[0]+.01,front.at(-1)[1]]],false,[o.gb,o.rate])
 }else if(mode==='A'){
 const o=g(c.M),ops=ms.map(m=>g(m)),ridge=c.p/c.b
 const roof=Array.from({length:81},(_,i)=>2**(i/5-2)).concat(ops.map(v=>v.I),ridge).sort((a,b)=>a-b)
 out=tile(o)+info(o)+'<small>权重 '+mb(o.W)+' MiB，其中驻留 '+mb(o.hot)+' MiB。输入 / 输出 '+mb(o.x)+' / '+mb(o.y)+' MiB。每组最多 '+o.group+' 个行块。外存脊点 '+num(ridge)+' FLOP/B，当前 '+num(o.I)+' FLOP/B。</small>'
 out+=chart('外存上界与当前仿真点 · TFLOP/s',['FLOP/B','外存与计算上界'],roof.map(i=>[i,min(c.p,i*c.b)]),true,[o.I,o.rate])
 out+=chart('外存流量 · MiB',['M','分组读写','理想读写'],ops.map(v=>[v.m,v.Q/Mi,v.ideal/Mi]),true,[c.M,o.Q/Mi])
 out+=chart('延迟 · μs',['M','仿真','当前下界','冷读时间'],ops.map(v=>[v.m,v.t,v.lb,v.cold]),true,[c.M,o.t])
 data.push(Object.keys(o),...ops.map(Object.values))
 }else if(mode==='B'){
 const pair=l=>[[32,1024],[1024,32]].map(([m,n])=>gemm(m,n,1024,{...c,l}))
 const a=pair(c.l)
 out='<div class="pair">'+a.map(o=>'<div>'+tile(o)+info(o)+'</div>').join('')+'</div>'+chart('并行度与延迟 · μs',['并行块数','宽输出','高输出'],pow(8).map(l=>[l,...pair(l).map(o=>o.t)]),true,[c.l,a[0].t])
 data.push(Object.keys(a[0]),...a.map(Object.values))
 out+='<section>瓶颈热图 · 行为块高，列为块宽（16、32、64、128）<div class="pair">'+a.map(o=>'<div>'+o.m+' × '+o.n+[16,32,64,128].map(u=>'<div>'+[16,32,64,128].map(v=>{const z=gemm(o.m,o.n,1024,{...c,u,v}),times=[z.compute,z.dram,z.local,c.h],j=times.indexOf(max(...times));return '<span style="display:inline-block;text-align:center;color:white;background:'+colors[j]+';width:25%">'+['计算','外存','片上','发射'][j]+'</span>'}).join('')+'</div>').join('')+'</div>').join('')+'</div></section>'
 }else if(mode==='C'){
 const V=((c.T-1)/4+1)*45*80
 const cases=[g(4096),g(1),g(128),g(c.H+1,1536,1536),g(c.cond,1536,1536),g(V,13824,5120)]
 out='<div class="pair"><section>'+architecture(false,V)+'状态 1 ＋ 动作 '+c.H+' → 查询 '+(c.H+1)+' 行<br>条件 '+c.cond+' → 交叉注意力 K</section><section>'+architecture(true,V)+c.T+' 帧 → '+((c.T-1)/4+1)+' × 45 × 80<br>视频 FFN → '+V+' 行</section></div>'
 cases.forEach((o,i)=>{out+='<div><strong>'+['训练前向 / Prefill','Decode × 1','Decode × 128','动作 Q','条件 K','视频上投影'][i]+'</strong> · '+o.m+' × '+o.k+' × '+o.n+info(o)+'</div>'})
 const one=g(4096*16/256,2176,6144)
 out+='<section><strong>均匀 MoE · 单个路由专家</strong> · 4096 × 16 / 256 = '+one.m+' 行'+info(one)+'</section>'
 const pts=[...cases,one].sort((a,b)=>a.I-b.I)
 out+=chart('代表投影 · TFLOP/s',['FLOP/B','有效算力','计算与外存上界'],pts.map(o=>[o.I,o.rate,min(c.p,c.b*o.I)]),true,[cases[2].I,cases[2].rate])
 out+='<small>橙点为 128 行 Decode，连线仅用于比较离散工作点。</small>'
 out+='<small>按两组代表投影累计，其余时间为外加常数。条件 K 缓存 '+mb(c.cond*1536*2)+' MiB。</small>'
 const line=r=>[r,...[cases[3].t+cases[4].t,cases[3].t+cases[4].t/r,cases[5].t].map(t=>c.other+t*r/1000)]
 out+=chart('任务预算 · ms',['评估次数','动作重算 K','动作缓存 K','视频'],Array.from({length:80},(_,i)=>line(i+1)),true,[c.R,line(c.R)[1]])+'当前三项 '+line(c.R).slice(1).map(num).join(' / ')+' ms'
 data.push(Object.keys(cases[0]),...cases.map(Object.values),Object.values(one))
 }else if(mode==='D'){
 const d=grouped(c.M,c.skew,c),bytes=c.M*6144*2,link=bytes*16*7/8/c.net/1000
 out='路由 '+c.M+' × 16 → '+d.counts.filter(Boolean).length+' 个非空专家 ＋ 共享专家 '+c.M+' 行<br>按编号取模分给 8 个 rank，各接收 '+d.ranks.join(' / ')+' 行'
 out+='<small>最忙 rank / 均值 = '+num(max(...d.ranks)*8/(16*c.M))+'，按每行 12 KiB 计算，该 rank 接收输入 '+mb(max(...d.ranks)*12288)+' MiB（含本地）。</small>'
 out+='<section>专家矩阵 · 每列一组，每行一个组内编号。颜色越深，输入越多。<div style="display:grid;grid-template-columns:repeat(16,1fr);gap:2px;margin-block:10px">'+Array.from({length:256},(_,j)=>{const id=(j%16)*16+Math.floor(j/16),n=d.counts[id];return '<div title="Expert '+id+' · '+n+'" style="height:12px;background:rgba(16,118,103,'+(.06+.94*n/max(...d.counts))+')"></div>'}).join('')+'</div></section>'
 out+=chart('专家输入分布 · 行',['专家编号','路由行数'],d.counts.map((v,i)=>[i,v]))
 out+='Dense '+num(d.dense.rate)+' · Grouped '+num(d.rate)+' TFLOP/s<br>单投影耗时（μs）　Dense '+num(d.dense.t)+' ｜分发 '+num(link)+' ｜分组 '+num(d.cost)+' ｜共享 '+num(d.shared.t)+' ｜回传 '+num(link)
 out+=chart('串行阶段 · μs',['输入行数','Dense','分组','共享','双向通信'],ms.map(m=>{const z=grouped(m,c.skew,c);return [m,z.dense.t,z.cost,z.shared.t,2*link*m/c.M]}),true)
 }else{
 const step=(l,m)=>{const s=state(l,c.B,m);return s.read+s.rw+s.append}
 const d=decode(c.L,c.B), bs=pow(8)
 out='50B · 名义权重 / KV 历史 / GDN 读写 / 合计（含追加） · '+d.traffic.map(num).join(' / ')+' GiB'
 out+='<small>历史 KV 与 100 GB 等量时 Batch ≈ '+num(1e11/state(c.L,1,false).read)+'。假设每步权重只读一次，无请求间 KV 共享。</small>'
 out+=chart('每步估算流量 · GiB',['Batch','权重','GQA KV','GDN','合计'],bs.map(b=>[b,...decode(c.L,b).traffic]),true,[c.B,d.traffic[3]])
 out+='500B-A40 · 平均覆盖 '+num(d.active)+' 个专家/层（'+num(d.coverage)+'%），总行数 / 期望覆盖数 = '+num(d.avgRows)+'。48 层路由权重约 '+num(d.expertGiB)+' GiB/步。'
 out+=chart('期望专家覆盖率 · %',['Batch','Top-16 / 256'],Array.from({length:128},(_,i)=>[i+1,decode(c.L,i+1).coverage]),false,[c.B,d.coverage])
 out+=chart('路由专家权重 · GiB',['Batch','BF16 冷读'],bs.map(b=>[b,decode(c.L,b).expertGiB]),true,[c.B,d.expertGiB])
 out+=[0,1].map(i=>{const s=state(c.L,c.B,i);return '<section><strong>'+(i?'48 DSA · 12 索引':'16 GQA ＋ 48 GDN')+'</strong><br>常驻 '+mb(s.cache)+' MiB · 历史读 / 固定读写 / 追加 '+[s.read,s.rw,s.append].map(mb).join(' / ')+' MiB<br>仅状态传输 '+num(step(c.L,i)/c.b/1e6)+' μs · 与 360 MiB 投影等流量的并发 '+num(360*Mi*c.B/step(c.L,i))+'</section>'}).join('')
 const ls=pow(13).map(i=>i*64)
 out+=chart('状态容量 · MiB',['历史行数','Dense','MoE'],ls.map(l=>[l,...[0,1].map(i=>state(l,c.B,i).cache/Mi)]),true,[c.L,state(c.L,c.B,0).cache/Mi])+chart('状态流量 · MiB/步',['历史行数','Dense','MoE','单投影权重'],ls.map(l=>[l,step(l,0)/Mi,step(l,1)/Mi,360]),true,[c.L,step(c.L,0)/Mi])
 }
 $('#view').innerHTML=out
}
function save(type,body){
 const a=document.createElement('a');a.download='workload-'+mode+'.'+type;a.href=URL.createObjectURL(new Blob([body],{type:type==='svg'?'image/svg+xml':'text/csv'}));a.click();setTimeout(()=>URL.revokeObjectURL(a.href),3000)
}
$('#reset').onclick=()=>location.reload()
$('#csv').onclick=()=>save('csv',[Object.keys(c),Object.values(c),...data].map(row=>row.join(',')).join('\n'))
$('#plot').onclick=()=>save('svg','<svg xmlns="http://www.w3.org/2000/svg" width="600" height="'+graphs.length*300+'"><rect width="100%" height="100%" fill="white"/>'+graphs.map(([s,g],i)=>'<text x="8" y="'+(i*300+23)+'">'+s+'</text>'+g.replace('<svg ','<svg y="'+(i*300+34)+'" height="255" width="600" ')).join('')+'</svg>')
render()

// Input rows and condition branches use the same shape parameters as the projections.
function architecture(video,V){
 const n=video?V:c.H+1
 let s='<svg viewBox="0 0 320 225" font-size="13" text-anchor="middle" fill="#203d57">'
 const rect=(x,y,w,h,fill,label='')=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="2" stroke="#48617b" fill="'+fill+'"/><text x="'+(x+w/2)+'" y="'+(y+h/2+4)+'">'+label+'</text>'
 const blue='#dceafb',green='#d5ebe2',orange='#ffe5bf'
 s+=rect(12,8,296,29,blue,video?'FFN   5120 → 13824':'Action Decoder   ·   last '+c.H+' rows')
 s+=rect(12,61,296,29,green,'Cross-Attention   ·   Q × '+n)
 s+=rect(12,115,173,29,blue,video?'Self-Attention':'State + Action')
 s+=rect(202,115,106,29,orange,video?'Text K, V':'K × '+c.cond)
 s+='<path stroke="#304f68" stroke-width="1.5" fill="none" d="M160 61V37m-4 5 4-5 4 5 M98 115V90m-4 5 4-5 4 5 M255 115V90m-4 5 4-5 4 5"/>'
 if(video){
  const t=(c.T-1)/4+1
  for(let i=0;i<t;i++)s+=rect(55+i*1.7,158+i*.6,71,29,blue)
  s+='<text x="100" y="219">'+t+' × 45 × 80</text>'
 }else{
  for(let j=0;j<n;j++)s+=rect(12+173*j/n,164,173/n,28,j?blue:orange)
  s+='<text x="98" y="214">1 + '+c.H+' rows</text>'
 }
 s+=rect(202,164,106,28,orange,video?'Text Encoder':'VLM')
 return s+'<path d="M98 158V144m-4 5 4-5 4 5 M255 164V144m-4 5 4-5 4 5" stroke="#304f68" fill="none"/></svg>'
}
new ResizeObserver(()=>{
 if(window.frameElement)window.frameElement.style.height=(document.querySelector('main').offsetHeight+6)+'px'
}).observe(document.querySelector('main'))
