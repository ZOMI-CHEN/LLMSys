const $=q=>document.querySelector(q), plots=$('#plots'), controls=$('#controls')
const labs={
 tile:['分块与波次',['输入行 M',256,1,768],['行块',64,[32,64,128]],['路由',1,['Dense','MoE · 129/63/48/16','MoE · 均分','MoE · 253/1/1/1']],['SM 数',132,64,144]],
 occ:['驻留资源',['寄存器 / 线程',96,32,224,32],['SMEM / CTA (KiB)',64,0,224,32],['线程 / CTA',256,[128,256,512]]],
 stride:['Warp 地址与 Bank',['步长 (FP32)',32,1,64],['起点偏移 (字)',0,0,7]],
 pipe:['缓冲槽与执行时间',['缓冲级数',2,1,8],['搬运延迟',3,1,12],['计算时间',4,1,10],['分块数',8,2,16],['归约块宽',64,[32,64,128]],['传输发起间隔',0,['等于搬运延迟','每单位时间一次']]],
 video:['视频 Patch 与工作量',['时间 Patch',1,[1,2,4,8]],['潜空间帧数',16,8,64,8]]
}
const mode=location.search.slice(1) in labs?location.search.slice(1):'tile'
const [title,...spec]=labs[mode]
$('h3').textContent=document.title=title
const blue='#2869ad',green='#147769',orange='#b65813',ink='#304352'
const pct=x=>(x*100).toFixed(1)+'%'
const seq=n=>Array.from({length:n},(_,i)=>i+1)
function add(tag,txt=''){
  const node=document.createElement(tag)
  node.textContent=txt
  plots.append(node)
  return node
}
function reset(){
  controls.replaceChildren()
  for(const [label,val,min,max,step=1] of spec){
    const el=document.createElement('label')
    el.append(label)
    let field
    if(typeof min[0]==='string'){
      field=document.createElement('select')
      min.forEach((t,i)=>field.add(new Option(t,i)))
      field.value=val
    }else{
      field=document.createElement('input')
      const list=Array.isArray(min)
      Object.assign(field,{type:'range',min:list?0:min,max:list?min.length-1:max,step,value:list?min.indexOf(val):val})
      const out=document.createElement('span')
      out.className='reading'
      el.append(out)
    }
    el.append(field)
    controls.append(el)
  }
  draw()
}
function cells(cols,items){
  const row=add('div')
  row.className='grid'
  row.style.gridTemplateColumns='repeat('+cols+',1fr)'
  for(const [txt,bg,marked] of items){
    const el=document.createElement('span')
    el.textContent=txt
    el.style.background=bg||'#f0f4f7'
    if(marked)el.style.boxShadow='inset 0 0 0 2px '+orange
    row.append(el)
  }
}
function canvas(h){
  const el=add('canvas'),w=plots.clientWidth,d=devicePixelRatio
  el.width=w*d;el.height=h*d;el.style.height=h+'px'
  const ctx=el.getContext('2d')
  ctx.scale(d,d);ctx.font='12px system-ui';ctx.textAlign='center'
  return [ctx,w]
}
function lines(label,xs,series,point,top){
  add('section',label)
  const legend=add('div')
  for(const [name,color] of series){
    const s=document.createElement('span')
    s.textContent='● '+name+'　';s.style.color=color
    legend.append(s)
  }
  const [p,w]=canvas(186), X=x=>40+(w-62)*(x-xs[0])/(xs.at(-1)-xs[0]),Y=y=>158-142*y/top
  p.textAlign='right'
  for(const y of [0,top/2,top]){
    p.fillStyle=ink;p.fillText(y,35,Y(y)+4)
    p.fillStyle='#dbe4ea';p.fillRect(40,Y(y),w-62,1)
  }
  p.textAlign='center'
  for(const i of xs.length<=8?xs.map((_,j)=>j):new Set([0,1,2,3,4].map(i=>Math.round((xs.length-1)*i/4)))){
    p.fillStyle=ink;p.fillText(xs[i],X(xs[i]),178)
  }
  p.fillStyle='#8897a7';p.fillRect(X(point),10,1,148)
  for(const [,color,f] of series){
    p.strokeStyle=p.fillStyle=color;p.lineWidth=2;p.beginPath()
    let open=false
    for(const x of xs){
      const v=f(x)
      if(v==null){open=false;continue}
      if(open)p.lineTo(X(x),Y(v));else p.moveTo(X(x),Y(v))
      open=true
    }
    p.stroke()
    if(f(point)!=null){p.beginPath();p.arc(X(point),Y(f(point)),4,0,7);p.fill()}
  }
}
function draw(){
  const args=[...controls.children].map((l,i)=>{
    const field=l.lastChild,list=spec[i][2]
    const v=+field.value
    if(field.tagName==='SELECT')return v
    const actual=Array.isArray(list)?list[v]:v
    l.querySelector('span').textContent=actual
    field.setAttribute('aria-valuetext',actual)
    return actual
  })
  plots.replaceChildren()
  const show=t=>$('output').textContent=t
  if(mode==='tile'){
    const [m,b,r,s]=args,g=grid(...args),at=(x,k=r)=>grid(x,b,k,s)
    show(g.blocks+' 行块 × 32 列块 = '+g.cta+' CTA · '+g.waves+' 波 ｜ 有效行 '+pct(g.tile)+' · 波次填充 '+pct(g.wave))
    add('section','行块分配 · 蓝色有效，灰色填充')
    const [p,w]=canvas(g.rows.length*31)
    const unit=(w-76)/Math.ceil(Math.max(...g.rows)/b)
    g.rows.forEach((n,i)=>{
      p.fillStyle=ink;p.fillText((r?'E'+i:'X')+' · '+n,33,i*31+18)
      for(let j=0;j<Math.ceil(n/b);j++){
        p.fillStyle='#e1e7ee';p.fillRect(74+j*unit,i*31,unit-2,25)
        p.fillStyle=blue;p.fillRect(74+j*unit,i*31,(unit-2)*Math.min(1,n/b-j),25)
      }
    })
    lines('横轴 M · 纵轴填充率 (%)',seq(768),[['有效行',blue,x=>at(x).tile*100],['波次',orange,x=>at(x).wave*100],['二者乘积',green,x=>at(x).tile*at(x).wave*100]],m,100)
    lines('横轴 M · 纵轴执行波数',seq(768),[['当前路由',blue,x=>at(x).waves],['Dense',orange,x=>at(x,0).waves]],m,Math.ceil((768/b+3)*32/s))
    add('small','按累计比例四舍五入分行。每 SM 一块，等时执行，所有专家共用一个 Grid。')
  }else if(mode==='occ'){
    const [r,s,t]=args,a=resident(...args)
    show('各上限（CTA / SM） · 硬件 '+a.limits[0]+'，Warp '+a.limits[1]+'，寄存器 '+a.limits[2]+'，SMEM '+a.limits[3]+'。驻留 '+a.blocks+' CTA，Occupancy '+pct(a.occ))
    add('section','纵轴 KiB / CTA ↓　横轴寄存器 / 线程 →')
    const rs=seq(7).map(i=>32*i),items=[['%'],...rs.map(v=>[v])]
    for(const y of seq(8).map(i=>32*(i-1))){
      items.push([y])
      for(const x of rs){
        const o=resident(x,y,t).occ
        items.push([o?+(100*o).toFixed(2):'×','hsl(166 49% '+(98-42*o)+'%)',x===r&&y===s])
      }
    }
    cells(8,items)
    add('small','橙框为当前配置，× 表示无法驻留。按每块额外保留 1 KiB 估算，忽略资源分配粒度。')
  }else if(mode==='stride'){
    const [s,o]=args,a=access(s,o)
    show(a.sectors+' 个扇区 · '+32*a.sectors+' B 覆盖 · 有效 '+pct(4/a.sectors)+' ｜ '+a.conflict+' 路访问')
    add('section','Bank 0–31 · 每格为不同字的数量，按行递增')
    cells(8,a.banks.map(n=>[n,n>1?'#ffd5ac':n?'#b6e4d9':'']))
    lines('横轴步长 · 纵轴计数',seq(64),[['扇区数',blue,x=>access(x,o).sectors],['Bank 冲突度',orange,x=>access(x,o).conflict]],s,32)
    add('small','32 个线程各取 4 B。扇区从 32 B 对齐边界计数。冲突度为 1 时无冲突。')
  }else if(mode==='pipe'){
    const [d,l,c,n,k,fast]=args,gap=fast?1:l,at=x=>pipe(x,l,c,n,k,gap),a=at(d)
    const limit=Math.floor(227/(k/2))
    show('每 CTA '+a.mem+' KiB · '+a.cap.blocks+' CTA / SM ｜ '+(a.cap.blocks?'耗时 '+a.time+'，相对串行 '+(n*(l+c)/a.time).toFixed(2)+' 倍':'不可驻留，以下时序仅作假设')+'。容量上限 '+limit+' 级。')
    add('section','逐块时序 · 蓝色搬运，橙色计算，灰色等待')
    const [p,w]=canvas(26*n+28),scale=(w-68)/a.time
    a.events.forEach(({start,ready,run,end},i)=>{
      p.fillStyle=ink;p.fillText('S'+i%d,16,26*i+16)
      for(const [x,y,color] of [[start,ready,blue],[ready,run,'#dce5ec'],[run,end,orange]]){
        p.fillStyle=color;p.fillRect(40+scale*x,i*26+2,scale*(y-x),20)
      }
    })
    for(const x of [0,Math.floor(a.time/2),a.time]){p.fillStyle=ink;p.fillText(x,40+x*scale,26*n+18)}
    lines('横轴缓冲级数 · 纵轴抽象时间',seq(8),[['总时间',blue,x=>x<=limit?at(x).time:null],['无限缓冲下界',green,()=>l+c+(n-1)*Math.max(c,gap)]],d,n*(l+c))
    lines('横轴缓冲级数 · 纵轴驻留块数',seq(8),[['CTA / SM',orange,x=>at(x).cap.blocks]],d,4)
    add('small','S 为循环槽号。每块 256 线程，每线程 64 个寄存器。曲线仅预测单 CTA 时间，不计跨 CTA 竞争。')
  }else{
    const [p,t]=args,a=video(p,t)
    show(a.tokens+' tokens · '+a.cta+' 投影 CTA · '+a.scores.toLocaleString()+' scores / head · BF16 '+a.scores/524288+' MiB')
    add('section','时间轴 · 每个色块覆盖 '+p+' 帧')
    cells(Math.min(t/p,8),seq(t/p).map(i=>[i,i%2?'#ade0d3':'#b9d8f3']))
    lines('横轴时间 Patch · 纵轴相对工作量 (%)',[1,2,4,8],[['投影 CTA',blue,x=>100*video(x,t).cta/video(1,t).cta],['全局分数',orange,x=>100*video(x,t).scores/video(1,t).scores]],p,100)
    add('small','固定空间 Patch 为 2 × 2。每个时间块含 256 个空间 token。连线只连接合法档位。')
  }
}
controls.oninput=draw
$('#reset').onclick=reset
reset()
let width
new ResizeObserver(()=>{
  if(width!==plots.clientWidth){width=plots.clientWidth;draw()}
  if(window.frameElement)frameElement.style.height=$('main').offsetHeight+8+'px'
}).observe($('main'))
