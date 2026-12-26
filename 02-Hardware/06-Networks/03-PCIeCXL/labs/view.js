const $=s=>document.querySelector(s), seq=n=>Array.from({length:n},(_,i)=>i)
const lab=location.search.slice(1), C=['#11786b','#2f65b0','#ce6819','#8048a3','#ba3d60','#5e727d']
const fmt=(v,d=2)=>Number(v.toFixed(d)).toLocaleString('en-US',{maximumFractionDigits:d})
const stats=rows=>'<div class="stats">'+rows.map(([a,b])=>'<span>'+a+'<strong>'+b+'</strong></span>').join('')+'</div>'
const key=names=>'<div class="key">'+names.map((n,i)=>'<span><i style="background:'+C[i]+'"></i>'+n+'</span>').join('')+'</div>'
const svg=(w,h,body)=>'<svg viewBox="0 0 '+w+' '+h+'" font-size="13">'+body+'</svg>'
const txt=(x,y,s,a='middle')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+a+'">'+s+'</text>'
const line=(x,y,u,v,c='#d6e2e4',w=1)=>'<line x1="'+x+'" y1="'+y+'" x2="'+u+'" y2="'+v+'" stroke="'+c+'" stroke-width="'+w+'"/>'
const sizes=seq(21).map(i=>64*2**i)
const bytes=v=>v<1024?v+' B':v<2**20?v/1024+' KB':v/2**20+' MB'
const trees=['CPU 直连','单级交换','双 CPU','两级交换','Scorpio · 单片 320 Lane','Scorpio · 双片 160 Lane']
const loads=['本地 H2D','CPU 0 供数','GPU 0 → 末卡','全互发','所有 GPU → NIC','所有 GPU → host 0','GPU 0 同发末卡、NIC、host 0',
  'SSD 加载权重 → GPU 0','权重、激活与梯度同入 GPU 0','权重与激活入卡、梯度出网',
  'host 样本与 SSD 权重同入卡','存检查点与梯度同出卡']
const paths=['HBM only','host DDR','A · DDR 中转','C · 原生直访（无 HBM 暂存）','A · 中转预取','B · 映射 DMA']
const bw=[16,32,64,128], contexts=seq(11).map(i=>2**(10+i)), cards=[2,4,8,16]
const specs={
 link:[['事务',['Memory Read','Posted Write'],0],['数据块',sizes,4096,bytes],['固定开销',[0.2,0.5,1,2,4],1,' μs'],['在途请求',seq(129).slice(1),32,''],['MRRS',[128,256,512,1024],512,' B'],['RTT',[0.25,0.5,1,2],0.5,' μs'],['MPS',[128,256,512],256,' B'],
       ['AXI 位宽',[128,256,512,1024],512,' bit'],['时钟',[0.5,1,1.5,2],1,' GHz'],['并行通道',[1,2,4],2,''],
       ['UCIe 有效带宽',[16,32,64,96,128,256],128,' GB/s'],['CXL 外部带宽',bw,64,' GB/s'],
       ['I/O Die',[32,48,64,96,128,160,256],160,' GB/s'],['逐级对照',['Gen4 x16','Gen5 x16','Gen6 x16'],2],
       ['业务图带宽',[28,55,110],55,' GB/s']],
 topo:[['拓扑',trees,3],['流量',loads,3],['GPU 数量',cards,8,' 张'],
       ['逐跳对照消息大小',sizes.slice(0,13),4096,bytes],['每跳转发',[0.05,0.1,0.2],0.1,' μs'],['每跳排队',[0,0.1,0.5,1,2],0,' μs']],
 kv:[['模型',models.map(m=>m.name),1],['路径',paths,4],['上下文',contexts,131072,v=>v/1024+'K · '+fmt(v)+' tokens'],['Batch',seq(33).slice(1),8,''],['CXL 带宽',bw,32,' GB/s']]
}
const mode=specs[lab]?lab:'topo', fields=specs[mode]
// Pair related settings without changing the argument order of the models.
const rows={
  link:[[0,13],[1,3],[2,5],[4,6],[7,8],[9,10],[12,11],[14]],
  topo:[[0,1],[2,3],[4,5]],
  kv:[[0,1],[2,3],[4]]
}
let state,tab
function reset(){
  state=fields.map(a=>a[2]); tab=0
  $('h3').textContent={link:'传输粒度与读窗口',topo:'实验一 · PCIe 拓扑与混合业务流量',kv:'实验二 · HBM/CXL 内存分层与性能边界'}[mode]
  const setting=i=>{
    const [name,list,v,unit]=fields[i]
    return '<label id="field-'+i+'">'+name+(unit===undefined?
    '<select>'+list.map((s,j)=>'<option '+(v===j?'selected':'')+'>'+s+'</option>').join('')+'</select>':
    '<output class="reading"></output><input type="range" min="0" max="'+(list.length-1)+'" value="'+list.indexOf(v)+'">')+'</label>'
  }
  $('#controls').innerHTML=rows[mode].map(pair=>'<div class="settings">'+pair.map(setting).join('')+'</div>').join('')
  fields.forEach(([name,list,v,unit],i)=>{
    const el=control(i)
    el.oninput=()=>{state[i]=unit===undefined?el.selectedIndex:list[+el.value];render()}
  })
  render()
}
const control=i=>$('#field-'+i).lastElementChild
function render(){
  if(mode==='kv'){
    const max=contexts.indexOf(models[state[0]].limit)
    control(2).max=max
    state[2]=Math.min(state[2],contexts[max])
    control(4).disabled=state[1]<2
    control(2).value=contexts.indexOf(state[2])
  }
  if(mode==='topo'){
    // A/B denote leaves, S the separate spine. Vendor examples have eight GPUs.
    control(2).disabled=state[0]>=4
    if(state[0]>=4){state[2]=8;control(2).value=cards.indexOf(8)}
  }
  if(mode==='link') for(let i=3;i<=5;i++)control(i).disabled=!!state[0]
  fields.forEach(([n,l,v,u],i)=>{
    if(u===undefined)return
    const el=control(i), value=typeof u==='function'?u(state[i]):state[i]+u
    el.previousElementSibling.textContent=value
    el.setAttribute('aria-valuetext',value)
  })
  $('#out').innerHTML=({link,topo,kv})[mode](...state)
  document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>{tab=i;render();document.querySelectorAll('nav button')[i].focus({preventScroll:true})})
}
function chart(title,labels,series,mark,names=[],log=false) {
  const vals=series.flat().filter(v=>v!=null), max=Math.max(1,...vals)
  const ceiling=log?Math.ceil(Math.log10(max+1)):max
  const x=i=>58+264*i/(labels.length-1)
  const y=v=>167-148*(log?Math.log10(1+v):v)/ceiling
  let g=''
  for(let i=0;i<=4;i++){
    const v=log?10**(ceiling*i/4)-1:max*i/4
    g+=line(58,y(v),322,y(v))+txt(51,y(v)+4,fmt(v,v>=100?0:1),'end')
  }
  if(mark>=0)g+=line(x(mark),13,x(mark),167,'#9aaab8',2)
  // Short tick labels share the same points as the full values on the controls.
  const last=labels.length-1, stride=Math.ceil(last/5)
  labels.forEach((s,i)=>{
    const show=labels.length===128 ? s===1||s%32===0 : i===last || (i%stride===0 && last-i>=stride)
    if(show)g+=txt(x(i),187,s)
  })
  series.forEach((row,j)=>row.forEach((v,i)=>{
    if(v==null)return
    if(i && row[i-1]!=null)g+=line(x(i-1),y(row[i-1]),x(i),y(v),C[j],2)
    g+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+(i===mark?4:row.length>30?0.9:2.2)+'" fill="'+C[j]+'"><title>'+labels[i]+' · '+fmt(v,3)+'</title></circle>'
  }))
  return '<div><h4>'+title+'</h4>'+svg(350,196,g)+key(names)+'</div>'
}
const grid=(n,html)=>'<div class="grid" style="grid-template-columns:repeat('+n+',1fr)">'+html+'</div>'
function cell(label,z=0,hint=''){
  return '<span title="'+hint+'" style="background:'+(z?'rgba(26,112,166,'+(0.13+0.87*z)+')':'#edf1f5')+';color:'+(z>.55?'white':'#213a50')+'">'+label+'</span>'
}
function bars(items,highlight) {
  const max=Math.max(...items.map(x=>x[1]))
  return items.map(([name,v,label])=>'<div class="meter"><span>'+name+'</span><span><i style="width:'+100*v/max+'%;background:'+(v===highlight?C[2]:C[0])+'"></i></span><b>'+label+'</b></div>').join('')
}
function workloads(rate){
  const names=['随机读','MoE Dispatch','视频 Latent','Activation','权重分块']
  return '<h4>单向传输下限 · '+rate+' GB/s</h4>'+bars(DATA.sizes.map((v,i)=>{
    const us=v/(rate*1000)
    return [names[i]+' · '+(i===2?'13.18 MB':i===4?'1 GB':bytes(v)),Math.log2(v),
      us<1000?fmt(us,3)+' μs':fmt(us/1000,3)+' ms']
  }))+'<small>条长为字节数的以 2 为底的对数。独立带宽对照只计数据量除以带宽，不含启动、往返、排队和同步。</small>'
}
function link(read,s,a,n,q,r,mps,width,f,k,d2d,cxl,io,g,rate){
  const bound=x=>limits(width,f,k,d2d,x,io)
  const {axi,peak}=bound(55)
  const t=(peak,size=s,d=n)=>transfer(size,bound(peak).peak,a,d,q,r,!read)
  const [cap,us,app]=t(55), i=sizes.indexOf(s), ns=seq(128).map(i=>i+1)
  const labels=sizes.map(v=>bytes(v).replace(' ',''))
  const names=['Gen4','Gen5','Gen6']
  const plot=(name,fn,log)=>chart(name,labels,p.rates.map(b=>sizes.map(v=>fn(t(b,v)))),i,names,log)
  const steps=[['AXI',axi],['D2D',d2d],['I/O Die',io],['PCIe 原始',p.raw[g]]]
  const raw=bound(p.raw[g]).peak, eff=t(p.rates[g],p.tensor)
  const rateLabel=steps.filter(x=>x[1]===raw).map(x=>x[0]).join('、')
  const packets=v=>{
    const req=read?v:q, payload=Math.min(req,mps,v), count=Math.ceil(v/payload)
    return bytes(v)+' · '+(read?'':Math.ceil(v/q)+' MRd → ')+count+(read?' MWr':' CplD')+' × '+payload+' B'+
      '<div class="bar">'+seq(Math.min(16,count)).map(()=>'<span style="flex:1"></span>').join('')+'</div>'
  }
  return '<section><h4>64 MB Activation · '+names[g]+' x16 逐级上限 (GB/s)</h4>'+
    bars(steps.map(([n,v])=>[n,v,v+' GB/s']),raw)+
    '<p>橙色瓶颈为 <strong>'+rateLabel+'</strong>。逐段理论上限 '+raw+' GB/s，理想下限 <strong>'+fmt(p.tensor/(raw*1e6),3)+' ms</strong>。'+
    '改用 '+p.rates[g]+' GB/s 的端口有效带宽并计入'+(read?'启动':'读窗口和启动')+'，预计 '+fmt(eff[1]/1000,3)+' ms。</p>'+
    '<small>假设数据经过全部四段且目标无限制。</small></section>'+
    '<section><h4>Gen5 · '+bytes(s)+' 数据块</h4>'+
    stats([['Gen5 稳态',fmt(cap,3)+' GB/s'],['完成时间',fmt(us,3)+' μs'],['应用吞吐',fmt(app,3)+' GB/s'],['半速块长',fmt(a*cap*1000/1024)+' KB']])+
    '<p>AXI 理想上限 <strong>'+axi+'</strong> GB/s。经过 UCIe 后，Gen5 路径最多 '+peak+' GB/s，'+
    (read?'写入不受读窗口限制。':'达到该值至少需 '+Math.ceil(1000*peak*r/q)+' 个满长读请求。')+'</p>'+
    '<p>独立 CXL.mem 路径最多 <strong>'+bound(cxl).peak+'</strong> GB/s。仅比较 AXI、D2D、I/O Die 和外部持续带宽，未套用 PCIe 读窗口。</p></section>'+
    '<section class="plots">'+plot('数据块 → 吞吐 (GB/s)',v=>v[2])+plot('数据块 → 时间 (μs，平移对数轴)',v=>v[1],true)+'</section>'+
    '<section class="plots">'+
    plot('数据块 → 稳态利用率 (%)',v=>100*v[2]/v[0])+
    (read?'':chart('在途请求数 → 读上限 (GB/s)',ns,p.rates.map(b=>ns.map(d=>t(b,s,d)[0])),ns.indexOf(n),names))+'</section>'+
    '<section><h4>数据包分段 · 对齐且按上限装满</h4>'+packets(64)+packets(4096)+([64,4096].includes(s)?'':packets(s))+
    '<small>橙色为包头，绿色为数据。示意最多画前 16 包，宽度不按字节缩放。MPS 只改变分段，三代饱和带宽独立给定。</small></section><section>'+workloads(rate)+'</section>'
}
function topo(k,w,n,size,forward,queue){
  const get=(m=n,t=k,f=w)=>net[m+'/'+t+'/'+f]
  const v=get()
  const round=(m,t)=>roundMetrics(get(m,t),p.tensor)
  const current=round(n,k)
  const pick=w>=6?0:v.routes.findIndex(route=>route.includes(String(n-1)))
  const route=v.routes[pick], rate=v.flows[pick][2]
  const focus=new Set(route.slice(1).map((b,i)=>[route[i],b].sort().join('/')))
  const xy=name=>{const [x,y]=v.pos[name];return [17+5.9*x,19+39*y]}
  let graph='', nodes='', tight=[]
  for(const [a,b,c,f,r] of v.links){
    const u=Math.max(f,r)/c
    if(focus.has(a+'/'+b))graph+=line(...xy(a),...xy(b),'#c4b8ff',12)
    graph+=line(...xy(a),...xy(b),u>.999?'#bd4e17':u>.5?'#168376':u?'#80b9ad':'#d3dce2',u?4:2)
    if(u>.999) tight.push((f>=r?a:b)+(Math.min(f,r)>.999*c?' ↔ ':' → ')+(f>=r?b:a))
  }
  for(const name in v.pos){
    const [x,y]=xy(name)
    nodes+='<circle cx="'+x+'" cy="'+y+'" r="15" fill="#eef5fb" stroke="#6989a6"/>'+txt(x,y+5,name)
  }
  const ports=Object.keys(v.pos).filter(id=>'ABS'.includes(id)).map(id=>{
    const count=v.links.filter(([a,b])=>a===id||b===id).length
    return id+' · '+count+' × x16 = '+16*count+' Lane'
  })
  const hops=[1,2,3], blocks=sizes.slice(0,13)
  const curves=hops.map(h=>blocks.map(s=>latency(s,h,forward,queue)))
  const latencyPlot=chart('独立消息 → 延迟 (μs)',blocks.map(v=>bytes(v).replace(' ','')),
    curves,blocks.indexOf(size),hops.map(h=>h+' 跳'))
  // Use a single numerical scale so the same blue means the same per-flow rate.
  const pair=k>=4?[4,5]:[k===3?1:k,3]
  const flows=pair.map(t=>get(n,t,3).flows)
  const levels=[...new Set(flows.flat().map(f=>f[2]))].sort((a,b)=>a-b)
  const blue=x=>'rgba(32,92,150,'+(.2+.8*(x-levels[0])/(levels.at(-1)-levels[0]||1))+')'
  const matrix=(edges,index)=>{
    const rates=Array.from({length:n},()=>Array(n).fill(0))
    for(const [a,b,x] of edges)rates[a][b]=x
    const axis=i=>'<span>'+i+'</span>'
    let table=axis('')+seq(n).map(axis).join('')
    rates.forEach((row,i)=>{
      table+=axis(i)+row.map((x,j)=>{
        const label=i+' → '+j+' · '+(i===j?'自身':fmt(x,4)+' GB/s')
        return '<span role="img" aria-label="'+label+'" title="'+label+'" style="background:'+
          (i===j?'#e8edef':blue(x))+'"></span>'
      }).join('')
    })
    return '<div class="matrix"><h4>'+trees[pair[index]]+'</h4>'+grid(n+1,table)+'</div>'
  }
  const legend=levels.map(x=>'<span><i style="background:'+blue(x)+'"></i>'+fmt(x)+' GB/s</span>').join('')
  const comparison=pair.map(t=>round(n,t))
  const names=pair.map(i=>trees[i])
  const sweep=k<4?pair.map(t=>cards.map(m=>round(m,t))):null
  const compareMetric=(title,field,unit)=>sweep?
    chart('GPU 数量 → '+title+' ('+unit+')',cards,sweep.map(row=>row.map(x=>x[field])),cards.indexOf(n),names):
    '<div><h4>'+title+' ('+unit+')</h4>'+bars(comparison.map((x,i)=>[i?'双片':'单片',x[field],fmt(x[field],3)]))+'</div>'
  const selected=k>=4?'<p>参照八卡应用拓扑，设两个 host 端口、一张 NIC、一组 SSD 和'+(k===4?'一颗交换芯片。':'两颗以 x16 互连的交换芯片。')+'每口按 55 GB/s 建模，省略其他设备。</p>':''
  const details=w>=6?v.routes.map((path,i)=>{
    const [src,dst,speed]=v.flows[i]
    const label=src==='D'?'权重':dst==='D'?'检查点':src==='N'?'梯度接收':dst==='N'?'梯度发送':
      src==='H'?'样本':dst==='H'?'回传 host':'激活值'
    return label+'　'+path.join(' → ')+'　'+fmt(speed)+' GB/s'
  }).join('<br>'):''
  // Show both directions on every active link, including the return path.
  const heat=v.links.filter(([a,b,c,f,r])=>f||r).map(([a,b,c,f,r])=>{
    const cell=(u,d,x)=>'<span style="background:'+(x>=c-.0001?'#ffe2c6':x?'#d6efea':'#f2f5f7')+'">'+
      u+' → '+d+'　'+fmt(x)+' / '+c+'</span>'
    return cell(a,b,f)+cell(b,a,r)
  }).join('')
  return '<section><h4>'+trees[k]+' · '+loads[w]+' · 每流 64 MB</h4>'+
    stats([['聚合带宽',fmt(current.total)+' GB/s'],['最慢流带宽',fmt(current.min)+' GB/s'],
      ['整轮时间下界',fmt(current.ms,3)+' ms'],['瓶颈方向之一',current.edge]])+
    '<small>'+v.flows.length+' 条并发流中有 '+current.count+' 条经过该方向，共用 '+current.capacity+' GB/s。前两项按持续积压计算，整轮下界只计链路传输。</small>'+
    '</section><section>'+selected+'<h4>'+loads[w]+' · 双向取较高负载</h4><div class="scroll">'+svg(624,196,graph+nodes)+'</div>'+
    '<p>紫色描边　<strong>'+route.join(' → ')+'</strong>　'+fmt(rate,4)+' GB/s。按此稳态份额发送 64 MB 需 '+fmt(p.tensor/(rate*1e6),3)+' ms。</p>'+
    (details?'<p>'+details+'</p>':'')+
    '<small>H / J 为 CPU，A / B 为叶交换机，S 为上层交换机，N 为网卡，D 为 SSD 阵列的 x16 上行，数字为 GPU。灰色空闲，浅绿至深绿表示利用率不超过或超过 50%，橙色满载。</small>'+
    '<p>'+(ports.length?ports.join('　')+(k>=4?'。仅计图中已用端口。':'。按 x16 端口核算，对照 S 50256，每颗最多 16 个 x16 端口。'):'直连共占 '+16*(n+2)+' 条 CPU Lane，含网卡和存储。')+'</p>'+
    '<p>满载方向　'+tight.slice(0,4).join('　')+(tight.length>4?' 等 '+tight.length+' 条':'')+'</p></section>'+
    '<section><h4>活动链路 · 负载 / 容量（GB/s）</h4><div class="directions">'+heat+'</div>'+
    '<small>同一行是同一链路的两个方向。橙色表示该方向满载，灰色表示空闲。</small></section>'+
    '<section><h4>'+n+' 卡全互发 · 行发送，列接收</h4><div class="plots">'+flows.map(matrix).join('')+
    '</div><div class="key scale">'+legend+'<span><i style="background:#e8edef"></i>自身</span></div>'+
    '<small>两图共用色标。矩阵固定为全互发，切换流量会更新上方路径和下方整轮对照。</small></section>'+
    '<section class="round"><h4>'+loads[w]+' · 每流 64 MB · '+n+' 卡</h4>'+
    '<div class="plots">'+compareMetric('最慢流带宽','min','GB/s')+compareMetric('整轮时间下界','ms','ms')+'</div>'+
    '<dl>'+comparison.map((x,i)=>'<div><dt>'+names[i]+'</dt><dd>'+fmt(x.total)+' GB/s 合计 · 最慢 '+fmt(x.min)+' GB/s · 至少 '+fmt(x.ms,3)+' ms</dd></div>').join('')+'</dl>'+
    '<small>各方向分别累计字节数，除以该方向容量，再取最长时间。'+(sweep?'竖线标出当前卡数。':'厂商方案固定八卡。')+'</small></section>'+
    '<section class="plots">'+latencyPlot+'<div><h4>单流对照 · '+bytes(size)+'</h4>'+
    hops.map(h=>'<p>'+h+' 跳　'+fmt(latency(size,h,forward,queue),4)+' μs</p>').join('')+
    '<small>固定 55 GB/s，端点合计 0.5 μs。每过一颗交换芯片计一跳。排队时间为给定值，与上方长流负载独立。</small></div></section>'
}
function timeline(v,label,end){
  if(!v)return '<p>'+label+' · 容量不足</p>'
  let g=txt(0,14,label+' · '+fmt(v.t,3)+' ms','start')+txt(0,41,'I/O','start')+txt(0,68,'GPU','start')
  for(const [i,row] of v.trace.entries())for(let j=0;j<2;j++){
    const a=row[2*j], b=row[2*j+1]
    g+='<rect x="'+(41+300*a/end)+'" y="'+(25+j*27)+'" width="'+300*(b-a)/end+'" height="21" fill="'+C[j?0:2]+'" stroke="white" stroke-width=".6"><title>Group '+i+' · '+fmt(a,3)+'–'+fmt(b,3)+' ms</title></rect>'
  }
  const finish=41+300*v.t/end
  g+=line(finish,21,finish,75,'#405873',1.3)
  return svg(350,99,g+txt(41,94,'0')+txt(191,94,fmt(end/2))+txt(341,94,fmt(end)+' ms','end'))
}
function kv(j,mode,s,b,r){
  const m=models[j], hot=0, at=(l=s,d=mode,a=r,u=hot)=>decode(j,l,b,d,a,u)
  const v=at(), bi=bw.indexOf(r), cap=capacity(j,s,mode,r,hot)
  const ls=contexts.filter(x=>x<=m.limit), label=ls.map(v=>v/1024+'K'), mark=ls.indexOf(s)
  const mem=l=>b*(m.fixed+l*(m.main+m.index))/2**30
  const path=['HBM','DDR → PCIe → HBM','CXL → DDR → PCIe → HBM','CXL → XPU','CXL → DDR → PCIe → HBM','CXL → RC → PCIe → HBM'][mode]
  const tabs=['容量与时间线','延迟与带宽','服务上限']
  // Maximum per-sequence context for the chosen batch; fixed state stays local.
  const limit=(d,deadline)=> {
    let lo=0,hi=m.limit
    while(lo<hi){
      const mid=Math.ceil((lo+hi)/2),sample=at(mid,d)
      if(sample && sample.t<=deadline)lo=mid
      else hi=mid-1
    }
    return fmt(lo)
  }
  let out='<section><p><strong>'+path+'</strong>　'+m.groups+' 组 · 每条序列的上下文上限（token）</p>'+
    '<p>只用 HBM 可放 <strong>'+limit(0,Infinity)+'</strong>，当前路径可放 <strong>'+limit(mode,Infinity)+
    '</strong>，再要求 TPOT ≤ '+p.slo+' ms 可用 <strong>'+limit(mode,p.slo)+'</strong>。均受模型上下文长度限制。</p>'+
    '<small>八卡合计可用 32 GB，HBM 合计 3000 GB/s，PCIe 共享 55 GB/s。路径 C 为支持原生直访且无需 HBM 暂存的理想上限。</small>'+
    stats([['缓存总量',fmt(mem(s))+' GB'],['主 KV 溢出需求',fmt(Math.max(0,mem(s)-32))+' GB'],['每步远端读取',v?fmt(v.cold/2**20)+' MB':'不可行'],['TPOT',v?fmt(v.t)+' ms':'不可行']])+
    '<p>固定状态与索引占 '+fmt(b*(m.fixed+s*m.index)/2**30)+' GB。'+(v?'每步逻辑读 '+fmt(v.read/2**20)+' MB，'+(v.t<=p.slo?'满足':'超过'):'容量不足，无法运行。目标为')+' 20 ms。当前路径最多 <strong>'+cap.maxBatch+'</strong> 条并发序列达标（搜索至 32）。</p>'+
    '<nav>'+tabs.map((s,i)=>'<button aria-pressed="'+(tab===i)+'">'+s+'</button>').join('')+'</nav></section>'
  const modes=[2,4,5,3]
  if(mode<2)modes.push(mode)
  const runs=modes.map(d=>at(s,d))
  const end=Math.max(1,...runs.map(x=>x?.t||0))
  const strips=i=>runs.slice(i,i+2).map((x,j)=>{
    const d=modes[i+j]
    const label=['HBM','DDR','A · 暂存','C · 理想直访','A · 暂存预取','B · 映射 DMA'][d]
    return '<div class="timeline">'+timeline(x,label,end)+'</div>'
  }).join('')
  if(tab===0)out+='<section><div class="plots">'+
    chart('上下文 → 驻留容量 (GB)',label,[ls.map(mem),ls.map(()=>32)],mark,['当前模型','HBM 预算'])+
    chart('上下文 → TPOT (ms，平移对数轴)',label,paths.map((_,d)=>ls.map(l=>at(l,d)?.t)),mark,paths,true)+
    '</div><small>两图竖线标出当前上下文长度。曲线中断表示容量不足。</small></section>'+
    '<section><h4>逐组执行 · 共用时间轴 (ms)</h4><div class="plots">'+strips(0)+'</div></section>'+
    '<section class="plots">'+strips(2)+'</section>'+
    (mode<2?'<section class="plots">'+strips(4)+'</section>':'')+
    '<section><small>橙色为读取，绿色为执行，深线为完成时刻。线前空白为该行空闲，线后为对齐留白。只有 A 预取提前一组，假设已知地址。B 在组内流水，C 假设无需 HBM 暂存。忽略逐出、远端写回和排队。</small></section>'
  if(tab===1){
    const ratios=seq(11).map(x=>x*10)
    out+='<section><div class="plots">'+chart('CXL 带宽 (GB/s) → TPOT (ms)',bw,
      paths.map((_,d)=>bw.map(a=>at(s,d,a)?.t)),bi,paths)+
      chart('远端主 KV 读取占比 (%) → TPOT (ms)',ratios,bw.map(a=>ratios.map(x=>{
        const selected=b*m.main*(m.k?Math.min(s,m.k):s)
        const base=at(s,2,a,0)
        if(!base)return null
        const local=base.read+b*(m.fixed+m.main+m.index)+selected*x/100
        return p.compute+local/(p.local*1e6)+(x?2*p.startup*m.groups+selected*x/100*(1/a+1/p.h2d)/1e6:0)
      })),-1,bw.map(a=>a+' GB/s'))+'</div><small>带宽扫描固定当前 Batch 和上下文，曲线中断表示容量不足。占比扫描固定 CXL 中转、关闭预取，独立改变读流量，不受当前放置比例约束。热点只能减少未命中的已选记录。</small></section>'
  }
  if(tab===2){
    const rates=paths.map((_,d)=>capacity(j,s,d,r,hot).rate), step=Math.max(1,Math.ceil(Math.max(...rates)/4))/2, lambda=seq(13).map(i=>step*i)
    const first=Math.max(0,Math.min(mark-2,ls.length-5)), cols=ls.slice(first,first+5), values=bw.map(a=>cols.map(l=>capacity(j,l,mode,a,hot).maxBatch))
    out+='<section><div class="plots">'+chart('TPOT SLO 下的理想 Goodput 上限 (请求/s)',lambda,rates.map(y=>lambda.map(x=>Math.min(x,y))),-1,paths)+
      '<div><h4>CXL (GB/s) × 上下文 → 最大达标 Batch</h4>'+grid(6,'<span></span>'+cols.map(v=>'<span>'+v/1024+'K</span>').join('')+values.map((row,i)=>'<span>'+(i===bi?'• ':'')+bw[i]+'</span>'+row.map(x=>cell(x,x/32)).join('')).join(''))+
      '<small>越深可服务的序列越多。HBM 和 DDR 路径不使用 CXL。上限为 32。</small></div></div><p>每请求 128 步，最佳达标吞吐 '+fmt(cap.rate)+' 请求/s'+(cap.best?'（Batch '+cap.best+'）':'')+'。横轴为到达率（请求/s）。仅考虑 Decode，允许理想准入，忽略排队和上下文增长。</p></section>'
  }
  return out
}
$('#reset').onclick=reset
reset()
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+4)+'px'
}).observe($('main'))
