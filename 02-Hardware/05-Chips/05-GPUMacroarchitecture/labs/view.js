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
const id=location.search.slice(1)||'lru'
const [title,...fields]=cases[id]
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
    c.fillText(+(i*max/4).toFixed(2),39,y+4)
    c.fillStyle='#dde6ea';c.fillRect(44,y,w-62,1);c.fillStyle='#425263'
  }
  c.textAlign='center'
  for(const x of xs.filter((_,i)=>i%Math.ceil((xs.length-1)/5)===0||i===xs.length-1)){
    if(X(xs.at(-1))-X(x)<28&&x!==xs.at(-1)) continue
    c.fillText(+x.toFixed(1),X(x),207)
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
function render(){
  const [x,y,z]=fields.map(([,xs],i)=>{
    const l=$('#controls').children[i],v=xs[l.lastChild.value]
    l.querySelector('span').textContent=v;l.lastChild.setAttribute('aria-valuetext',v);return v
  })
  let msg
  if(id==='memory'){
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
render()
new ResizeObserver(()=>{if(window.frameElement)frameElement.style.height=$('main').offsetHeight+6+'px'}).observe($('main'))
window.onresize=render
