const $=q=>document.querySelector(q), plots=$('#plots'), controls=$('#controls')
const labs={
 ilp:['FFMA 依赖链',['独立链数',4,1,8],['依赖延迟（拍）',4,1,16],['发射间隔（拍）',1,1,4],['基础寄存器 / 线程',60,16,128]],
 lane:['MMA · 输出追踪',['输出行 i',9,0,15],['输出列 j',5,0,7],['归约下标 k',12,0,15]],
 mma:['MMA · ILP 与 Warp',['累加组数',2,1,8],['Warp 数',4,[1,2,3,4,6,8,12,16,24,32]],['依赖延迟（拍）',24,4,48],['分区发射间隔（拍）',8,2,16],['基础寄存器 / 线程',48,16,128],['假设频率 (MHz)',1500,500,2500,100]],
 occ:['驻留资源',['寄存器 / 线程',96,32,224,32],['SMEM / CTA (KiB)',64,0,224,32],['线程 / CTA',256,[128,256,512]]],
 stride:['Warp 地址与 Bank',['步长 (FP32)',32,1,64],['起点偏移 (字)',0,0,7]],
 pipe:['缓冲槽与执行时间',['缓冲级数',2,1,8],['搬运延迟',3,1,12],['计算时间',4,1,10],['分块数',8,2,16],['归约块宽',64,[32,64,128]],['传输发起间隔',0,['等于搬运延迟','每单位时间一次']]],

}
const mode=location.search.slice(1) in labs?location.search.slice(1) :'ilp'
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
    p.fillStyle=ink;p.fillText(+y.toFixed(2),35,Y(y)+4)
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
  if(mode==='lane'){
    const [i,j,k]=args,{a,b,d}=fragment(i,j,k)
    const label=(x,n)=>'L'+x.lane+' '+n+x.reg+(x.half==null?'':x.half?' hi':' lo')
    show('D['+i+','+j+'] → '+label(d,'d')+'，初值 '+label(d,'c')+' ｜ A['+i+','+k+'] '+label(a,'a')+' × B['+k+','+j+'] '+label(b,'b'))
    add('section','C / D · 点击格子选择输出，数字为 lane')
    const mat=add('div')
    mat.className='matrix'
    for(let r=0;r<16;r++)for(let c=0;c<8;c++){
      const btn=document.createElement('button')
      btn.textContent=fragment(r,c,k).d.lane
      btn.setAttribute('aria-label','D['+r+','+c+']')
      btn.setAttribute('aria-pressed',r===i&&c===j)
      btn.onclick=()=>{
        const inputs=controls.querySelectorAll('input')
        inputs[0].value=r;inputs[1].value=c;draw()
        plots.querySelector('[aria-pressed=true]').focus({preventScroll:true})
      }
      mat.append(btn)
    }
    add('section','输入片段 · 色带为整条点积，橙框为当前乘数')
    const panels=add('div')
    panels.className='panels'
    function panel(name,cols,element){
      const region=document.createElement('div')
      region.textContent=name
      const board=document.createElement('div')
      board.className='panel'
      board.style.gridTemplateColumns='repeat('+cols+',1fr)'
      for(let r=0;r<16;r++)for(let c=0;c<cols;c++){
        const [v,active,chosen]=element(r,c)
        const s=document.createElement('span')
        s.textContent=v.lane
        s.title=name[0]+'['+r+','+c+'] '+label(v,name[0].toLowerCase())
        if(active)s.className='band'
        if(chosen)s.classList.add('factor')
        board.append(s)
      }
      region.append(board)
      panels.append(region)
    }
    panel('A · 16 × 16',16,(r,c)=>[fragment(r,j,c).a,r===i,r===i&&c===k])
    panel('B · 16 × 8',8,(r,c)=>[fragment(i,c,r).b,c===j,c===j&&r===k])
    add('section','完整点积 · 橙框为当前 k')
    let items=[['k'],['A 行 '+i],['B 列 '+j]]
    for(let h=0;h<16;h++){
      const v=fragment(i,j,h)
      items.push([h,'',h===k],[label(v.a,'a'),'#d0efe3',h===k],[label(v.b,'b'),'#dbe9fc',h===k])
    }
    cells(3,items)
    add('small','L 为 lane 编号，a、b、c、d 后为寄存器序号。lo / hi 表示 32 位寄存器的低 / 高 16 位。')
  }else if(mode==='ilp'){
    const [p,l,g,base]=args,trace=schedule(64,p,l,g)
    const rate=x=>Math.min(1/g,x/l)
    const res=x=>throughput(x,8,l,g,base,1)
    show('64 条 FFMA · 末条完成于 '+trace.at(-1).end+' 拍 ｜ 稳态 '+rate(p).toFixed(3)+' 条 / 拍 · 饱和需 '+Math.ceil(l/g)+' 条链 ｜ '+res(p).r+' 个寄存器 / 线程')
    add('section','前 24 拍 · 蓝色为在途，深色为发射')
    const [ctx,w]=canvas(30*p+32),dx=(w-38)/24
    for(let id=0;id<p;id++){
      ctx.fillStyle=ink;ctx.fillText('x'+id,14,30*id+17)
    }
    for(const {id,t,end} of trace.filter(v=>v.t<24)){
      ctx.fillStyle='#add3f4';ctx.fillRect(32+t*dx,id*30,(Math.min(24,end)-t)*dx-1,24)
      ctx.fillStyle=blue;ctx.fillRect(32+t*dx,id*30,dx-1,24)
    }
    for(let x=0;x<24;x+=3)ctx.fillText(x,32+(x+.5)*dx,p*30+17)
    lines('横轴独立链数 · 纵轴指令 / 拍',seq(8),[['稳态上限',blue,rate],['64 条含排空',orange,x=>64/schedule(64,x,l,g).at(-1).end]],p,1)
    lines('横轴独立链数 · 纵轴百分比',seq(8),[['发射能力使用率',blue,x=>rate(x)*g*100],['理论驻留率',green,x=>res(x).occ*100],['寄存器预算占比',orange,x=>res(x).r/256*100]],p,100)
    add('small','单 Warp 发射。驻留对照假设每块 8 Warp、无额外 SMEM，每链增加一个寄存器，预算按 65536 / 256 线程折算。')
  }else if(mode==='mma'){
    const [p,w,l,g,base,mhz]=args,at=(x,y=w)=>throughput(x,y,l,g,base,4)
    const a=at(p),rate=x=>x.ipc*mhz,tf=x=>rate(x)*4096/1e6
    show('单 SM · '+a.r+' 个寄存器 / 线程 · '+a.blocks+' CTA 可驻留 ｜ '+(a.blocks?rate(a).toFixed(1)+' M MMA/s · '+tf(a).toFixed(3)+' TFLOP/s · 上限利用率 '+pct(a.util):'该 CTA 超出预算'))
    lines('横轴独立累加组 · 纵轴百万条 MMA/s',seq(8),[['当前 Warp 数',blue,x=>at(x).blocks?rate(at(x)):null],['单 Warp',orange,x=>rate(at(x,1))]],p,4*mhz/g)
    lines('横轴 Warp 数 · 纵轴 TFLOP/s / SM',seq(32),[['当前 ILP',blue,x=>at(p,x).blocks?tf(at(p,x)):null],['单链',orange,x=>at(1,x).blocks?tf(at(1,x)):null]],w,+(4*mhz/g*4096/1e6).toFixed(3))
    lines('横轴独立累加组 · 纵轴百分比',seq(8),[['执行上限利用率',blue,x=>at(x).blocks?100*at(x).util:null],['理论驻留率',green,x=>100*at(x).occ],['单 CTA 寄存器占比',orange,x=>100*at(x).r*w/2048]],p,Math.max(100,Math.ceil(100*at(8).r*w/2048)))
    add('section','横轴 ILP →　纵轴 Warp ↓　利用率 (%)')
    const items=[['W'],...seq(8).map(x=>[x])]
    for(const y of [1,2,3,4,6,8,12,16,24,32]){
      items.push([y])
      for(const x of seq(8)){
        const v=at(x,y)
        items.push([v.blocks?Math.round(v.util*100):'×',v.blocks?'hsl(166 49% '+(98-42*v.util)+'%)':'#eee',x===p&&y===w])
      }
    }
    cells(9,items)
    add('small','教学上限，非实测。只调度一个 CTA 的 Warp，均分到四个分区。驻留率另按最大可放块数计算。× 为超预算。每组增加 4 个 FP32 寄存器。')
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
