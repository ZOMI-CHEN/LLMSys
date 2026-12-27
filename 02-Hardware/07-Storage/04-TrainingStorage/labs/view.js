'use strict'
const S=Storage74, by=id=>document.getElementById(id)
const main=document.querySelector('main'), loading=main.id==='feed'
const defaults=loading?S.inputDefaults:S.saveDefaults, p={...defaults}
const fields=loading?{
  kind:['样本表示',S.profiles.map(x=>x.name)],
  scale:['GPU 规模',S.nodes.map(n=>n*8+' GPU')],loader:['解码位置',['训练节点','独立服务池']],
  local:['读者本地命中','%',0,100,5],region:['区域条件命中','%',0,100,5],
  bandwidth:['容量层读上限',' GB/s',100,3000,100],wire:['服务池出口上限',' GB/s',1000,12000,250],
  tail:['回源慢请求率','‰',0,10,0.5],depth:['额外预取',' 批',0,4,1]
}:{
  model:['参考模型',S.models.map(x=>x.name)],scope:['参数范围',['名义 Backbone','精确 Backbone','精确 Backbone + 80B 表']],
  write:['远端写上限',' GB/s',5,400,5],period:['有效训练间隔',' min',1,60,1],
  dram:['可用 host DRAM',' GB',0,12000,100],mtbf:['作业平均无故障时间',' h',0.5,24,0.5],
  isolated:['存储资源',['共享后端','独立读写池']],
  pool:['共享预算',' GB/s',100,500,10],demand:['训练读需求',' GB/s',10,90,5],
  protect:['读取保底比例','%',0,100,5],read:['恢复聚合读',' GB/s',25,500,25]
}
for(const [k,[label,u,min,max,step]] of Object.entries(fields)){
  const select=Array.isArray(u)
  const html=select?'<select id="'+k+'">'+u.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select>':
    '<span class="reading" id="v'+k+'"></span><input type="range" id="'+k+'" min="'+min+'" max="'+max+'" step="'+step+'">'
  by('controls').insertAdjacentHTML('beforeend','<label>'+label+html+'</label>')
  by(k).oninput=e=>{p[k]=+e.target.value;render()}
}
by('reset').onclick=()=>{Object.assign(p,defaults);render()}
const fmt=(n,d=2)=>Number(n.toPrecision(13)).toLocaleString('en-US',{maximumFractionDigits:d,useGrouping:false}), pct=n=>fmt(100*n)+'%'
const colors=['#2866ac','#b25a16','#8351af','#157b67','#66758a']
const stats=rows=>'<div class="stats">'+rows.map(([k,v])=>'<div>'+k+'<strong>'+v+'</strong></div>').join('')+'</div>'
const table=rows=>'<table>'+rows.map((row,r)=>'<tr>'+row.map(x=>r?'<td>'+x+'</td>':'<th>'+x+'</th>').join('')+'</tr>').join('')+'</table>'
function bar(title,segments,max,right){
  return '<div class="row"><span>'+title+'</span><div class="track">'+segments.map(([t,d,c,tip])=>d>0?
    '<i title="'+tip+'" style="left:'+100*t/max+'%;width:'+100*d/max+'%;background:'+colors[c]+'"></i>':'').join('')+'</div><span>'+right+'</span></div>'
}
function chart(id,xs,series,unit,index,top){
  const el=by(id), w=el.clientWidth,h=185,left=43,dx=(w-left-25)/(xs.length-1)
  const x=i=>left+dx*i,y=v=>h-v/top*161
  let html='<svg role="img" tabindex="0" aria-label="'+el.previousElementSibling.textContent+'，左右键查看读数" width="100%" height="215">'
  for(let i=0;i<=4;i++){
    const v=top*i/4
    html+='<path d="M'+left+' '+y(v)+'H'+(w-10)+'" stroke="#d8e2e7"/><text x="1" y="'+(y(v)+4)+'">'+fmt(v,1)+'</text>'
  }
  const stride=Math.ceil(xs.length/((w-left-25)/46))
  xs.forEach((v,i)=>{if(!(i%stride))html+='<text x="'+x(i)+'" y="205" text-anchor="middle">'+fmt(v,0)+'</text>'})
  series.forEach(([name,vs,c],j)=>{
    html+='<polyline fill="none" stroke-width="2.6" stroke="'+colors[c]+'" '+(j===2?'stroke-dasharray="5 5"':'')+' points="'+vs.map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>'
    vs.forEach((v,i)=>{html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(j===2?1.8:2.8)+'" fill="'+colors[c]+'"/>'})
  })
  el.innerHTML=html+'<path stroke="#354652" stroke-dasharray="4 3"/></svg><output></output>'
  const svg=el.firstChild
  function cursor(i){
    index=Math.min(xs.length-1,Math.max(i,0))
    svg.lastChild.setAttribute('d','M'+x(index)+' 15V185')
    el.lastChild.innerHTML='<b>'+fmt(xs[index])+' '+unit+'</b>　'+series.map(([k,v,c])=>'<span style="color:'+colors[c]+'">'+k+' '+fmt(v[index])+'</span>').join('　')
  }
  svg.onpointermove=e=>cursor(Math.round((e.clientX-svg.getBoundingClientRect().left-left)/dx))
  svg.onkeydown=e=>{if(['ArrowLeft','ArrowRight'].includes(e.key)){e.preventDefault();cursor(index+(e.key==='ArrowLeft'?-1:1))}}
  cursor(index)
}
function inputView(){
  const v=S.profiles[p.kind], r=S.feed(p)
  const scenarios=[['无缓存',0,0,0],['分层缓存',p.local,p.region,0],['缓存与服务池',p.local,p.region,1]]
  by('results').innerHTML='<aside>'+r.n+' 个八卡节点，每节点每步 '+v.mb+' MB → '+(p.loader?'服务池解码 → 网络分发':'节点内解码')+' → '+v.host+' MB → HBM。每节点额外预取空间 '+r.buffer+' MB。</aside>'+
    stats([['平均等待',fmt(r.wait)+' ms'],['慢请求出现概率',pct(r.prob)],['集群步时 P99',fmt(r.p99)+' ms'],['计算时间占比',pct(r.busy)]])+
    '<small>单请求原始 I/O P99 未建模。按同步步统计，预取后额外等待的 P99 为 '+fmt(r.tailP99)+' ms，加上稳态下限 '+fmt(r.floor)+' ms，得到集群步时 P99。</small>'+
    '<h4>各段流量与服务时间</h4>'+
    '<p>按 50 ms 一步，区域出口 '+fmt(r.regional)+' GB/s，含区域命中 '+fmt(r.regionalHits)+' GB/s 和容量层回源 '+fmt(r.remote)+' GB/s。独立服务池另发 '+fmt(r.delivery)+' GB/s。按实际步时折算，容量层平均读 '+fmt(r.actual)+' GB/s。</p>'+
    Object.entries(r.stages).map(([k,v],i)=>bar(k,[[0,v,[0,0,1,2,2,3][i],k]],r.floor,fmt(v)+' ms')).join('')+
    '<small>各段并行，最长一段决定稳态下限。蓝色为存储读取，橙色为解码，紫色为传输，绿色为计算。慢请求另计。</small>'+
    table([['路径','容量层需求 GB/s','等待 ms','平均步时 ms'],...scenarios.map(([label,local,region,loader])=>{
      const a=S.feed({...p,local,region,loader});return [label,fmt(a.remote),fmt(a.wait),fmt(a.step)]})])+
    '<h4>GPU 规模与同步等待（ms）</h4><div id="scalePlot"></div><small>横轴为离散规模。左右键可读各点。橙线与蓝线之差是偶发慢请求带来的平均等待。</small>'
  const runs=S.nodes.map((_,scale)=>S.feed({...p,scale}))
  chart('scalePlot',S.nodes.map(n=>n*8),[['平均等待',runs.map(a=>a.wait),1],['持续瓶颈',runs.map(a=>a.floor-50),0]],'GPU',p.scale,Math.max(4,Math.ceil(Math.max(...runs.map(a=>a.wait))/4)*4))
  by('assumptions').textContent='每节点一个读者。区域命中率按本地未命中的字节计算，区域出口 2000 GB/s，H2D 每节点 24 GB/s。单批解码 '+v.decode+' ms，节点内 4 路或服务池等效 12 路均分。各段独立，忽略冷启动、请求放大和本地命中开销。每次回源独立地以所选概率触发 90 ms 抖动，每批额外预取抵消 50 ms，慢步概率按至少一次抖动计算，步时按两点分布求分位数。'
}
function saveView(){
  const runs=[0,1,2].map(m=>S.save(p,m)),r=runs[2], names=['同步','DRAM','分层']
  const limit=Math.max(...runs.map(a=>a.stage+a.drain)), status=r.D/r.I
  const timeline=runs.map((a,i)=>{
    let t=a.stage, end=t+a.drain
    return bar(names[i],[[0,t,1,'暂存'],[t,a.write,0,'远端写'],[t+a.write,1,2,'发布']],limit,fmt(end)+' s')+
      bar('读 '+fmt(a.input),[[0,t,4,'暂停'],[t,a.drain-a.pause,3,'并行训练'],[end-a.pause,a.pause,4,'阻塞']],limit,fmt(a.next)+' s')
  }).join('')
  by('results').innerHTML='<aside>'+S.models[p.model].layers+'。快照 '+fmt(r.D)+' GB，分层方案暂存到 DRAM '+fmt(r.D-r.spill)+' GB、NVMe '+fmt(r.spill)+' GB。'+(runs[1].fallback?'仅用 DRAM 容量不足，退回同步。':'整份可放入 DRAM，两种异步方案重合。')+'</aside>'+
    stats([['写 '+fmt(r.bw)+' GB/s',fmt(r.write)+' s'],['目标平均写',fmt(status)+' GB/s'],['分层提交间隔',fmt(r.cycle)+' s'],['远端恢复',fmt(r.restore)+' s']])+
    '<p>分层方案写入期间，训练读取分到 '+fmt(r.input)+' / '+p.demand+' GB/s，训练速度为平时的 '+pct(r.rate)+'。'+(p.isolated?'独立池不受共享预算与保底比例限制。':'读写共享后端，保底之外优先写入。')+'</p>'+
    '<h4>从同一更新边界到各自提交（秒）</h4>'+timeline+
    '<small>橙为暂存，蓝为写入，紫为发布。读取行左侧为带宽（GB/s），深灰表示暂停，绿表示读取并训练，右列为期间完成的等效训练秒数。浅灰超出本次观测窗口。</small>'+
    '<p>'+(r.pause>1e-6?'分层方案在下一保存边界阻塞 '+fmt(r.pause)+' s。':'分层方案在下一保存边界前可完成发布。')+'实际可写带宽'+(status>r.bw?'低于':'达到')+'目标平均值。</p>'+
    table([['方案','暂存 s','稳态间隔 s','有效占比'],...runs.map((a,i)=>[names[i],fmt(a.stage),fmt(a.cycle),pct(a.efficiency)])])+
    '<h4>快照容量（GB）与保存耗时（s）</h4><div id="sizePlot"></div>'+
    '<small>仅改变容量，比较远端纯写和分层方案从触发至提交的耗时。虚线标出所选点。</small>'+
    '<h4>保存周期（min）与有效训练时间占比（%）</h4><div id="periodPlot"></div>'+
    '<small>包含恢复、重算和写入竞争。聚焦曲线后按左右键查看各点。分层用虚线，重合时读数相同。</small>'+
    '<h4>分层方案故障注入（s）</h4>'+
    table([['节点失效时刻','选取版本','恢复','回退进度'],...r.failures.map(([k,v],i)=>[k,i===3?'本轮':'上轮',fmt(r.restore),fmt(v)])])+
    '<small>假设上一轮已发布。恢复计到能继续运行，回退按未降速的训练秒数计。节点本地副本全部失效。</small>'
  const sizes=Array.from({length:11},(_,i)=>r.D*(i+1)/5),periods=Array.from({length:60},(_,i)=>i+1)
  const times=sizes.map(n=>{const a=S.save(p,2,n);return a.stage+a.drain})
  chart('sizePlot',sizes,[['纯写',sizes.map(n=>n/r.bw),0],['分层提交',times,1]],'GB',4,Math.ceil(times[10]/4)*4)
  chart('periodPlot',periods,names.map((n,m)=>[n,periods.map(period=>100*S.save({...p,period},m).efficiency),[0,1,3][m]]),'min',p.period-1,100)
  by('assumptions').textContent='每参数 14 B。暂存带宽 1000 GB/s，溢出部分另以 400 GB/s 写本地盘，远端写带宽按端到端有效值计。发布 1 s，恢复另需 30 s。故障间隔服从指数分布，恢复期间不再注入故障。只允许一份在途快照，按指数生存概率累加各次已提交进度计算有效占比。读写配额固定至发布，达到下一保存边界后暂停训练且不重新分配配额。'
}
function render(){
  for(const [k,[,u]] of Object.entries(fields)){
    by(k).value=p[k]
    if(by('v'+k))by('v'+k).textContent=p[k]+u
  }
  for(const k of loading?['wire']:['pool','protect'])by(k).disabled=loading?!p.loader:!!p.isolated
  if(loading)inputView()
  else saveView()
}
let width=0
new ResizeObserver(()=>{
  if(main.clientWidth!==width){width=main.clientWidth;render()}
  if(window.frameElement)window.frameElement.style.height=Math.ceil(main.getBoundingClientRect().height+3)+'px'
}).observe(main)
render()
