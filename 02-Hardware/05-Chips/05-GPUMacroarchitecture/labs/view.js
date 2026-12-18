const $=s=>document.querySelector(s)
const range=(n,start=0)=>Array.from({length:n},(_,i)=>start+i)
const groups=[1,2,4,8,16], percent=x=>(100*x).toFixed(2)+'%'
const cases={
 memory:['在途数据与接口带宽',['在途请求（笔）',range(257).map(i=>125*i),9375],['延迟（ns）',range(15,2).map(i=>50*i),400],['每笔返回（B）',[64,128,256],128]],
 moe:['专家边界与行填充',['转移行数',range(129),32],['行块大小',[32,64,128],128]],
 lru:['分组遍历与缺失读入量',['容量（块）',range(48,1),8],['分组行数',groups,4]],
 video:['四颗 GPU 的 K/V 交换',['窗口（帧）',groups,4],['Head dimension',[64,128,256],128],['连接方式',['对齐窗口','错位窗口','全局'],'对齐窗口']],
 ep:['一个 Token 的跨域分发',['远端域数',range(12,1),3],['同路由 Token 数',[1,8,64,512,4096],1]],
 port:['出口热点与吞吐上界',['热点比例（%）',range(101),50],['端口数',[2,4,8,16],8]],
 die:['本地带宽与跨域流量',['跨域返回（%）',range(101),50],['忙侧读取（%）',range(51,50),50],['跨域能力（%）',range(20,1).map(i=>5*i),40]]
}
const sizes=[1,16,32,64,128,129,256,512,1024,2048,4096]
const opts=['AllGather','ReduceScatter','AllReduce']
const tabs={shape:['shape','moe'],memory:['memory','lru','video','scan'],die:['die','port'],ep:['ep','route'],train:['train','infer','route']}
const names={scan:'批量与带宽',shape:'矩阵形状',moe:'专家填充',cluster:'多播',memory:'在途请求',lru:'遍历顺序',video:'视频窗口',die:'双裸片',port:'端口争用',tp:'张量并行',ep:'域内聚合',route:'专家',train:'训练',infer:'推理'}
const pct=range(11).map(i=>10*i)
Object.assign(cases,{
 scan:['批量与 Decode 带宽边界',['Batch',range(128,1),32],['上下文（Ki Token）',[1,2,4,8,16,32,64,128],8],['GPU',['H100','H200','B200','B300','Rubin'],'B200'],['曲线',['单轮读量（GB）','TPOT（ms）','吞吐（Token/s）'],'单轮读量（GB）']],
 shape:['投影形状与冷读预算',['输入行数 M',sizes,32],['输出宽度 N',[2048,4096,8192],4096]],
 cluster:['第一个簇的多播接收集合',['输入行数 M',sizes.slice(0,-1),2048],['簇的行数',[1,2,4],2],['簇的列数',[1,2,4],2]],
 tp:['Ring 每个 rank 的发送预算',['行数 M',sizes,2048],['TP',[1,2,4,8,16],8],['慢边有效带宽（GB/s）',[25,50,100,200,400,800],400],['集合通信',opts,'AllReduce']],
 train:['梯度归约与 Step 尾部',['TP',[1,2,4,8,16],8],['DP',[1,2,4,8,16,32,64],16],['梯度字节数',[1,2,4],2],['桶容量（MB）',[25,100,500,1000,3125,12500],3125],['有效带宽（GB/s）',[25,50,100,200,400],100],['可重叠反向区间（%）',pct,100],['同步保存（ms）',[0,50,200,500],0]],
 infer:['GQA 批处理与交接',['Batch',[1,2,4,8,16,32,64],1],['上下文（Ki Token）',[1,2,4,8,16,32,64,128],8],['KV 字节数',[1,2,4],2],['目的端前缀命中（%）',pct,0],['P/D 位置',['共置','同域 400 GB/s','跨柜 100 GB/s','拥塞 25 GB/s'],'跨柜 100 GB/s']],
 route:['四柜之间的 Dispatch 与 Combine',['Top-K',[1,2,4,8,16],16],['专家布局',['连续','轮转'],'轮转'],['固定命中 E0 起始组（%）',pct,50],['每域 GPU 数',[2,4,8,16],4],['跨域方式',['按域聚合','逐分支'],'按域聚合']]
})
let id,fields
const group=location.search.slice(1)||'shape'
const pages=tabs[group]||[group]
function mount(key){
  id=key
  const [title,...params]=cases[id]
  fields=params
  $("#handoff").hidden=key!=="infer"
  for(const btn of document.querySelectorAll('nav button'))btn.setAttribute('aria-pressed',String(btn.value===id))
  $('#controls').replaceChildren()
  $('h3').textContent=title

fields.forEach(([name,xs,v])=>{
  const label=document.createElement('label')
  label.innerHTML=name+'<span class="reading"></span><input type="range" min="0" max="'+(xs.length-1)+'" value="'+xs.indexOf(v)+'">'
  if(typeof v==='string'){
    const select=document.createElement('select')
    xs.forEach((t,i)=>select.add(new Option(t,i,false,t===v)))
    label.lastChild.replaceWith(select)
    label.querySelector('span').hidden=true
  }
  $('#controls').append(label)
  label.lastChild.oninput=render
})
  render()
}
if(pages.length>1)for(const key of pages){
  const btn=document.createElement('button')
  btn.textContent=names[key];btn.value=key
  btn.onclick=()=>mount(key)
  $('nav').append(btn)
}
const colors=['#09695e','#b44d13','#4359b0','#883c7b','#526273']
function plot(axes,xs,x0,curves,selected,max,step=false){
  $('#axes').textContent=axes
  $('#keys').replaceChildren()
  const canvas=$('canvas'),w=canvas.clientWidth,h=220,c=canvas.getContext('2d')
  canvas.width=w*2;canvas.height=h*2;c.scale(2,2)
  const X=x=>44+(w-62)*(x-xs[0])/(xs.at(-1)-xs[0]),Y=y=>188-168*y/max
  c.font='12px system-ui';c.textAlign='right';c.fillStyle='#425263'
  for(let i=0;i<=4;i++){
    const y=Y(i*max/4)
    c.fillText(+(i*max/4).toFixed(max>=1000?0:2),39,y+4,38)
    c.fillStyle='#dde6ea';c.fillRect(44,y,w-62,1);c.fillStyle='#425263'
  }
  c.textAlign='center'
  let lastTick=-Infinity
  for(const x of xs.filter((_,i)=>i%Math.ceil((xs.length-1)/5)===0||i===xs.length-1)){
    if(X(xs.at(-1))-X(x)<28&&x!==xs.at(-1)) continue
    if(X(x)-lastTick<30&&x!==xs.at(-1))continue
    lastTick=X(x)
    c.fillText(+x.toFixed(1),X(x),207,36)
  }
  c.setLineDash([4,3]);c.strokeStyle='#566473';c.beginPath();c.moveTo(X(x0),12);c.lineTo(X(x0),188);c.stroke();c.setLineDash([])
  const keys=Object.keys(curves)
  keys.forEach((k,i)=>{
    const s=document.createElement('span');s.textContent=k;s.style.color=colors[i]
    if(k===selected)s.style.fontWeight='bold'
    $('#keys').append(s)
  })
  for(const k of keys.filter(k=>k!==selected).concat(selected)){
    const f=curves[k],col=colors[keys.indexOf(k)]
    c.strokeStyle=col;c.lineWidth=k===selected?3:1.5; c.setLineDash(id==='die'&&k===selected?[5,5]:[]);c.beginPath()
    let last
    for(const x of xs){
      if(step&&last!==undefined)c.lineTo(X(x),last)
      last=Y(f(x));c.lineTo(X(x),last)
    }
    c.stroke()
    if(k===selected){c.fillStyle=col;c.beginPath();c.arc(X(x0),Y(f(x0)),5,0,7);c.fill()}
  }
}
function matrix(label,n,items){
  $('#caption').textContent=label
  const m=$('#matrix');m.style.gridTemplateColumns='repeat('+n+',1fr)'
  m.replaceChildren()
  for(const [v,t='',tip=''] of items){
    const s=document.createElement('span');s.textContent=t;s.title=tip
    s.style.background='hsl(173 48% '+(96-65*v)+'%)';s.style.color=v>.55?'white':'#123a45'
    s.style.minHeight=t?'22px':'10px';m.append(s)
  }
}
const family=(xs,label,f)=>Object.fromEntries(xs.map(i=>[label+i,x=>f(i,x)]))
const scans=new Map()
function note(s){
  const p=document.createElement('small')
  p.textContent=s;$('#extra').append(p)
}
function lane(label,limit,blocks){
  const row=document.createElement('div'),track=document.createElement('div')
  row.className='lane';row.append(label,track)
  for(const [start,end,c] of blocks){
    if(end<=start)continue
    const seg=document.createElement('span')
    seg.style.cssText='left:'+start*100/limit+'%;width:'+(end-start)*100/limit+'%;background:'+colors[c]
    seg.title=start.toFixed(2)+' – '+end.toFixed(2)
    track.append(seg)
  }
  $('#extra').append(row)
}
const extraCases={
 scan(b,n,hw,mode){
   const rates={'H100':3.35,'H200':4.8,'B200':8,'B300':8,'Rubin':22}
   const batch=range(128,1),rate=rates[hw]
   const kv=x=>x*n*1024*128*1024/1e9
   const time=(x,bw)=>(50+kv(x))/bw
   const limit=time(b,rate)
   const curves={
     '单轮读量（GB）':{'权重':()=>50,'历史 KV':kv,'每 Token 权重':x=>50/x},
     'TPOT（ms）':Object.fromEntries(Object.entries(rates).map(([key,bw])=>[key,x=>time(x,bw)])),
     '吞吐（Token/s）':Object.fromEntries(Object.entries(rates).map(([key,bw])=>[key,x=>1000*x/time(x,bw)]))
   }[mode]
   const max=Math.max(...Object.values(curves).flatMap(f=>[f(1),f(128)]))
   matrix('本轮 HBM 服务时间（ms），左为权重，右为历史 KV。',2,[50,kv(b)].map(v=>[v/(50+kv(b)),(v/rate).toFixed(2)]))
   note('每轮每请求生成一个 Token。50 GB 权重读一次，另读 32 层 BF16 GQA 历史，每位置 128 KiB。按峰值计算，忽略容量、缓存、计算、调度与通信。B200 与 B300 的曲线重合。')
   plot('Batch → '+mode,batch,b,curves,mode.startsWith('单轮')?'历史 KV':hw,max)
   return hw+' · 权重 '+(50/b).toFixed(3)+' GB/Token · 历史 KV '+kv(b).toFixed(2)+' GB/批 · TPOT 下界 '+limit.toFixed(2)+' ms · 吞吐上界 '+(1000*b/limit).toFixed(1)+' Token/s'
 },

 shape(m,n){
   const a=projection(m,n), rows=Math.ceil(m/128)
   matrix('每行显示前 16 列 CTA。深色表示 128 行填满，浅色为末块不足。',16,range(16*rows).map(i=>[Math.min(1,(m-128*(i>>4))/128)]))
   plot('M → 算术强度（FLOP/B），K 固定为 4096',sizes,m,family([2048,4096,8192],'N = ',(w,x)=>projection(x,w).intensity),'N = '+n,1800)
   return a.cta+' CTA · 单份权重复用 '+m+' 行 · 读写 '+(a.bytes/2**20).toFixed(2)+' MiB · '+a.intensity.toFixed(2)+' FLOP/B'
 },
 cluster(m,r,c){
   if(r*c>8){
     c=2
     const control=$('#controls').children[2]
     control.lastChild.value=1;control.lastChild.setAttribute('aria-valuetext',c);control.querySelector('span').textContent=c
   }
   const a=multicast(m,r,c)
   matrix('首簇的有效 rank，按列编号。同一行接收 A，同一列接收 B。短横线表示无有效输出。',c,range(r*c).map(i=>{
     const y=Math.floor(i/c),x=i%c
     return y<a.valid?[.45+.5*(x===0),y+r*x]:[0,'–']
   }))
   note('绿色深列为 B0 的接收者。源端与目标端均按 16 KiB 整块计，最多 8 个 CTA，超出时列数回到 2。')
   plot('M → 全网格每个 K 切片的源端 KiB',range(2048,1),Math.min(m,2048),family([1,2,4].filter(i=>i*c<=8),'簇行数 ',(n,x)=>multicast(x,n,c).source),'簇行数 '+r,16384,true)
   return '首簇源端 '+a.first+' KiB → 接收 '+a.copies+' KiB · 全网格 '+a.source+' → '+a.target+' KiB · 少取 '+percent(1-a.source/a.target)
 },
 tp(m,p,bw,op){
   const a=tensor(m,p,bw,op)
   matrix('每格一个 rank，数字为本地输出列数。Ring 中每轮传递完整张量的 1/'+p+'。',Math.min(4,p),range(p).map(i=>[i%2?.5:.9,4096/p]))
   note('下方时间条分为每轮 2 μs 的启动成本（橙）与单向发送时间（绿）。两种单阶段操作字节数相同。')
   lane('通信',a.us||1,[[0,a.rounds*2,1],[a.rounds*2,a.us,0]])
   plot('TP → 通信时间（μs）',[1,2,4,8,16],p,Object.fromEntries(opts.map(k=>[k,x=>tensor(m,x,bw,k).us])),op,tensor(m,16,bw,'AllReduce').us)
   return a.rounds+' 轮 · 每卡发送 '+(a.bytes/2**20).toFixed(3)+' MiB · '+a.us.toFixed(2)+' μs'
 },
 train(t,p,b,cap,bw,o,save){
   const run=(n,v=bw,q=o)=>training(t,n,b,cap,v,q,save)
   const a=run(p),slow=run(p,bw/2),serial=run(p,bw,0),lim=Math.max(serial.ms,slow.ms)
   matrix('通信暴露时间（ms），从左到右为串行、当前分桶、带宽减半。',3,[serial,a,slow].map(x=>[x.tail/lim,x.tail.toFixed(2)]))
   note('共用时间轴 0–'+lim.toFixed(1)+' ms。前向 120 ms，反向 240 ms，示意的 TP 通信已含在内。蓝色为第一桶启动至末桶完成的窗口，含桶间空闲。每桶启动 20 μs。')
   lane('前向 / 反向',lim,[[0,120,0],[120,360,4]])
   lane('NVLink',lim,range(6).map(i=>[55+i*60,60+i*60,1]))
   for(const [label,s] of [['串行 RDMA',serial],['分桶 RDMA',a],['拥塞 RDMA',slow]]){
     lane(label,lim,[[s.first,s.end,2],[360+s.tail,385+s.tail,3],[385+s.tail,s.ms,0]])
   }
   note('各行末尾依次为更新（紫，25 ms）和可选的同步保存（绿）。计算预算固定，改变 TP 仅调整梯度分片。')
   plot('DP → 弱扩展效率（%）',[1,2,4,8,16,32,64],p,{'串行':x=>100*run(x,bw,0).eff,'拥塞':x=>100*run(x,bw/2).eff,'分桶':x=>100*run(x).eff},'分桶',100)
   return '每卡发送 '+Number(a.gb.toFixed(5))+' GB · '+a.n+' 桶 · 尾部 '+a.tail.toFixed(3)+' ms · Step '+a.ms.toFixed(3)+' ms'
 },
 infer(b,n,s,h,path){
   const bw=Number(path.split(' ')[1])||0
   const run=x=>inference(b,x*1024,s,h,bw),a=run(n)
   const gb=v=>(v/1e9).toFixed(3)
   matrix('每批从左到右为权重、历史 KV、交接量（GB）',3,[50e9,a.kv,a.transfer].map(v=>[v/Math.max(a.kv,50e9),gb(v)]))
   note('假设请求同时到达，排队 2 ms，Prefill 每毫秒 1000 个输入 Token，首次采样 1 ms。首 Token 由 Prefill 返回，之后串行交接。')
   lane('首轮与交接',a.ttft+a.handoff,[[0,2,4],[2,a.ttft-1,0],[a.ttft-1,a.ttft,1],[a.ttft,a.ttft+a.handoff,2]])
   lane('稳态单轮',a.tpot,[[0,12.5,0],[12.5,a.tpot-.5,1],[a.tpot-.5,a.tpot,4]])
   note('第二行独立缩放。4 TB/s 依次读 50 GB 权重（绿）和 KV（橙），另加 0.5 ms 调度。按全批总量计，忽略显存容量与计算竞争。')
   plot('上下文（Ki Token） → 每批数据量（GB）',[1,2,4,8,16,32,64,128],n,{'权重读取':()=>50,'KV 读取':x=>run(x).kv/1e9,'KV 交接':x=>run(x).transfer/1e9},'KV 交接',Math.max(55,run(128).kv/1e9))
   return 'TTFT '+a.ttft.toFixed(2)+' ms · 交接 '+(a.transfer/2**30).toFixed(2)+' GiB / '+a.handoff.toFixed(2)+' ms · 稳态 TPOT '+a.tpot.toFixed(2)+' ms'
 },
 route(k,l,h,w,mode){
   const a=routing(k,l,h,w,mode)
   matrix('四柜流量矩阵（KiB）。行发送、列接收，按 0–3 编号。每柜 100 个 Token。',4,a.flow.map(v=>[v/Math.max(...a.flow,1),v]))
   note('64 个候选专家。各柜按编号轮流分给本柜 GPU。E0–E7 对应的柜号/GPU 为 '+a.map.slice(0,8).map(x=>x.join('/')).join('、'))
   note('每柜一个代理 NIC，发送 / 接收（KiB）依次为 '+a.tx.map((v,i)=>v+' / '+a.rx[i]).join('、'))
   const t=2*a.us+a.expert
   lane('一层',t,[[0,a.us,2],[a.us,a.us+a.expert,0],[a.us+a.expert,t,1]])
   note('100 GB/s 全双工。蓝色 Dispatch 和橙色 Combine 各 '+a.us.toFixed(2)+' μs，绿色按最忙 GPU 每分支 0.1 μs 串行估算，共 '+a.expert.toFixed(1)+' μs。忽略柜内转发，返回格式相同。')
   const curves=Object.fromEntries(['按域聚合','逐分支'].map(m=>[m,x=>routing(k,l,x,w,m).peak]))
   plot('固定热点比例（%） → 最忙方向（KiB）',pct,h,curves,mode,Math.max(...Object.values(curves).flatMap(f=>pct.map(f)),1))
   return '最忙 NIC '+[...a.tx,...a.rx].indexOf(a.peak)%4+' · '+a.peak+' KiB · 最忙 GPU '+Math.max(...a.load)+' 条分支 · 串行 '+t.toFixed(2)+' μs'
 }
}


function render(){
  const inputs=fields.map(([,xs],i)=>{
    const l=$('#controls').children[i],v=xs[l.lastChild.value]
    l.querySelector('span').textContent=v;l.lastChild.setAttribute('aria-valuetext',v);return v
  })
  const [x,y,z]=inputs
  $('#extra').replaceChildren()
  let msg
  if(extraCases[id]) msg=extraCases[id](...inputs)
  else if(id==='memory'){
    const a=bandwidth(x,y,z)
    msg='在途 '+x*z+' B · 并发可供 '+a.demand.toFixed(1)+' GB/s · 上界 '+a.limit.toFixed(1)+' GB/s · 饱和需 '+a.knee+' 笔'
    const used=a.limit/a.peak
    matrix('接口预算 3328 GB/s，左为可用比例，右为未利用比例',2,[[used,percent(used)],[1-used,percent(1-used)]])
    plot('在途请求（千笔） → 带宽（GB/s）',range(257).map(i=>i/8),x/1000,family([64,128,256],'B = ',(s,q)=>bandwidth(q*1000,y,s).limit),'B = '+z,4000)
  }else if(id==='moe'){
    const a=expert(y,x)
    msg='512 行 · '+a.cta+' 个 CTA · 填充率 '+percent(a.fill)+' · 每个 K 切片权重请求 '+a.cta*16+' KiB'
    matrix('每行一个专家，依次为有效行、分配行、行块数',3,a.rows.flatMap((r,i)=>[[r/256,r],[a.padded[i]/256,a.padded[i]],[.3,a.padded[i]/y]]))
    plot('转移行数 → 填充率（%）',range(129),x,family([32,64,128],'M = ',(m,t)=>100*expert(m,t).fill),'M = '+y,100,true)
  }else if(id==='lru'){
    const a=cache(y,x)
    msg='A 缺失 '+a.miss[0]+' 次 · B 缺失 '+a.miss[1]+' 次 · 共 '+a.mib+' MiB · 容量 '+16*x+' KiB'
    matrix('输出网格左侧 8 列，数字为全网格访问次序（从 0 起）',8,a.order.filter((_,i)=>i%32<8).map(t=>[1-t/512,t]))
    plot('缓存容量（块） → 缺失读入（MiB）',range(48,1),x,family(groups,'G = ',(g,t)=>{
      const k=g*100+t
      if(!scans.has(k))scans.set(k,cache(g,t).mib)
      return scans.get(k)
    }),'G = '+y,16,true)
  }else if(id==='video'){
    const a=placement(z,x,y)
    const win=$('#controls').firstChild
    win.lastChild.disabled=z==='全局'
    if(win.lastChild.disabled){
      win.lastChild.setAttribute('aria-valuetext','16')
      win.querySelector('span').textContent='16'
    }
    win.lastChild.hidden=win.lastChild.disabled
    msg=a.links+' 帧对 · 完整 K/V '+a.size+' MiB · 每个 Q 块可见 '+a.visible+' MiB · 逻辑读取 '+a.total+' MiB · 每卡接收 '+a.remote[0]+' MiB · 四卡合计 '+a.received+' MiB'
    matrix('行 Q、列 K/V，每四帧一张 GPU（0 至 3）。绿色本地，橙色跨卡，灰色不可见。',16,a.cells.map((v,i)=>[0,'','GPU '+(i>>6)+' ← GPU '+((i%16)>>2)]))
    Array.from($('#matrix').children).forEach((s,i)=>{
      s.style.background=['#edf1f2','#198379','#db792e'][a.cells[i]]
      if(i%4===3)s.style.borderRight='2px solid #253746'
      if((i>>4)%4===3)s.style.borderBottom='2px solid #253746'
    })
    const modes=['对齐窗口','错位窗口','全局']
    plot('窗口（帧） → 四卡接收量（MiB），全局为固定基线',groups,z==='全局'?16:x,Object.fromEntries(modes.map(m=>[m,w=>placement(m,w,y).received])),z,3*a.size)
  }else if(id==='ep'){
    const a=dispatch(x,y)
    msg='逐分支 '+a.direct+' KiB · 去重后跨域 '+a.network+' KiB · 域内转发 '+a.local+' KiB · 跨域节省 '+percent(1-x/12)
    matrix('每行一个远端域。深色 GPU 接收跨域副本，浅色 GPU 通过 NVLink 取数。数字为消费者序号。',12,a.fanout.flatMap((n,i)=>range(12).map(j=>[j===0?1:j<n ? .36 : 0,j<n?String(j+1):'','域 '+(i+1)])))
    plot('远端域数 → Dispatch 有效负载（KiB）',range(12,1),x,{'逐分支':()=>a.direct,'域内转发':n=>dispatch(n,y).local,'跨域去重':n=>dispatch(n,y).network},'跨域去重',a.direct)
  }else if(id==='port'){
    const a=ports(y,x/100)
    msg='最热端口 '+percent(a.peak)+' · 吞吐上界 '+percent(a.eta)+' · 保持半速要求热点比例 ≤ '+percent(1/(y-1))
    matrix('源 × 目标，等量注入。颜色表示每个源分给该列的比例',y,range(y*y).map(i=>{
      const p=i%y?(1-x/100)/y:a.peak
      return [Math.sqrt(p),'',percent(p)]
    }))
    plot('热点比例（%） → 总吞吐上界（%）',range(101),x,family([2,4,8,16],'n = ',(n,h)=>100*ports(n,h/100).eta),'n = '+y,100)
  }else{
    const a=dies(y/100,x/100,z/100)
    msg='总吞吐上界 '+percent(a.eta)+' · '+(a.link<a.memory?'跨域受限':'HBM 受限或持平')+' · 两界相交于 '+percent(a.knee)+(a.knee>1?'（超出可调范围）':'')
    matrix('达到上界时的带宽占用率，依次为忙侧 HBM、另一侧 HBM、跨域链路',3,[a.eta*y/50,a.eta*(100-y)/50,a.eta*x/z].map(v=>[v,percent(v)]))
    plot('跨域比例（%） → 归一化吞吐（%）',range(101),x,{'HBM 上界':()=>100*a.memory,'链路上界（截到 100%）':r=>100*Math.min(1,r?z/r:Infinity),'联合上界':r=>100*dies(y/100,r/100,z/100).eta},'联合上界',100)
  }
  $('output').textContent=msg
}
mount(pages[0])
new ResizeObserver(()=>{if(window.frameElement)frameElement.style.height=$('main').offsetHeight+6+'px'}).observe($('main'))
window.onresize=render
