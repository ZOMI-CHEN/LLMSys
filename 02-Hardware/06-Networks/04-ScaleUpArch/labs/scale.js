// Graph and capacity data come from simulate.py, shared with the workload viewer.
function scaleView({network,compare,p,budget}, host){
  const names=[network,compare], rows=names.map(k=>DATA.architecture[k])
  const xs=rows[0].map(r=>r.p), index=xs.indexOf(p)
  const picked=rows.map(rr=>rr[index])
  function diagram(r,i){
    const net=names[i], rate=r[budget]
    const shape=['Mesh','Torus'].includes(net)?' · '+p/r.cols+' × '+r.cols:''
    const sw=r.switches? r.switches+' 颗交换芯片，最大 '+r.radix+' 口':'无独立交换芯片'
    const degree=r.low===r.high?r.high:r.low+'–'+r.high
    return '<section class="wiring"><h4 style="color:'+colors[i]+'">'+'AB'[i]+'　'+net+shape+'</h4>'+
      '<canvas width="900" height="630" role="img" aria-label="'+net+'，'+p+' 卡，'+r.links+' 条链路，'+r.cut+' 条跨边"></canvas>'+
      '<div class="capacity">'+f(rate.bisect)+' <small>GB/s</small></div>'+
      '<p>'+f(r.cut)+' 条跨边 × '+f(rate.rate,3)+' GB/s</p>'+
      '<p>每卡 '+degree+' 口 · '+f(r.links)+' 条双工链路<br>'+sw+'<br>平均 '+f(r.mean)+' 跳 · 最远 '+r.diameter+' 跳</p></section>'
  }
  const special=names.includes('Torus')&&p<=8?'长度为 2 的维度只接一条边，同一对邻居不重复布线。':''
  const note=budget==='inj'?'固定每卡注入和接收上限，各边按 256 除以最小端点度数配置。网格内部端口可转发过境流量。':'每条边每方向 64 GB/s。端口越多，端点总带宽预算也越大。'
  const limits=picked.map(r=>100*r[budget].bisect/(r[budget].injection/2))
  const metrics=[['单向二分带宽 (GB/s)',r=>r[budget].bisect],['每卡最大端口数',r=>r.high],
                 ['全网双工链路数',r=>r.links],['端点间平均跳数',r=>r.mean]]
  const [label,value]=metrics[tab]
  const series=rows.map((rr,i)=>[names[i],rr.map(value)])
  host.innerHTML='<div class="pair designs">'+picked.map(diagram).join('')+'</div>'+
    '<p>圆点为 GPU，方块为交换芯片。每条边都可双向传输。'+special+'</p>'+
    '<div class="verdict"><strong>若一半 GPU 同时满速发往另一半</strong><br>仅看切面，A 最多承接需求的 '+f(limits[0])+'%，B 为 '+f(limits[1])+'%。实际还受路由和目标端口限制。</div>'+
    '<h4>随芯片数变化的资源和路径</h4>'+tabs(metrics.map(x=>x[0]))+
    chart(xs,series,index,'芯片数 · 倍增',label)+
    '<p>竖线标出当前规模，悬停或点按查看其他档位。'+
    (series[0][1].every((v,i)=>v===series[1][1][i])?'两条曲线在所有规模上重合。':'')+note+'</p>'+
    '<p>平均跳数遍历所有不同的有序端点对，每段物理链路算一跳。Switch 为理想单级，Dual-plane 为并行双平面。Leaf-Spine 每两卡接一颗 Leaf，共用两颗 Spine。大规模全互联仅作理论对照。</p>'
  host.querySelectorAll('canvas').forEach((canvas,i)=>drawFabric(canvas,names[i],picked[i]))
}

function drawFabric(canvas,net,r){
  const {p,cols}=r, rows=p/cols, left=new Set(r.left)
  const edges=r.pairs||DATA.topology[net+p].edges.filter(([a,b])=>a<b)
  const grid=net==='Mesh'||net==='Torus', leaf=net==='Leaf-Spine'
  const pos=[]
  for(let j=0;j<p;j++){
    const a=2*Math.PI*(j+.5)/p
    if(grid)pos.push([27+246*(j%cols)/(cols-1),25+160*Math.floor(j/cols)/(rows-1)])
    else if(leaf)pos.push([10+280*((j%(p/2))+.5)/(p/2),j<p/2?13:197])
    else pos.push([150-128*Math.sin(a),105-94*Math.cos(a)])
  }
  if(leaf){
    for(let j=0;j<p/2;j++)pos.push([10+280*((j%(p/4))+.5)/(p/4),j<p/4?55:155])
    pos.push([101,105],[199,105])
  }else if(net==='Switch')pos.push([150,105])
  else if(net==='Dual-plane')pos.push([150,77],[150,133])
  const ctx=canvas.getContext('2d')
  ctx.scale(3,3)
  for(const crossing of [false,true]){
    ctx.strokeStyle=crossing?'#cd6313':'#91a8bd'
    ctx.lineWidth=edges.length>300?.65:crossing?2:1.2
    ctx.globalAlpha=net==='Full Mesh'?Math.min(1,4/p):p>=64?.74:1
    for(const [a,b] of edges){
      if((left.has(a)!==left.has(b))!==crossing)continue
      const [x,y]=pos[a],[u,v]=pos[b]
      ctx.beginPath();ctx.moveTo(x,y)
      if(grid && y===v && b-a>1)ctx.quadraticCurveTo(150,y-28,u,v)
      else if(grid && x===u && b-a>cols)ctx.quadraticCurveTo(x-21,105,u,v)
      else ctx.lineTo(u,v)
      ctx.stroke()
    }
  }
  ctx.globalAlpha=1
  pos.forEach(([x,y],j)=>{
    const sw=j>=p
    const radius=sw?(leaf&&j<p+p/2?Math.min(8,440/p):9):Math.min(8,(grid?540:leaf?216:252)/p)
    ctx.fillStyle=sw?'#6f559e':left.has(j)?'#245ca2':'#138263'
    ctx.strokeStyle='white';ctx.lineWidth=.9
    ctx.beginPath()
    if(sw)ctx.rect(x-radius,y-radius,2*radius,2*radius)
    else ctx.arc(x,y,radius,0,Math.PI*2)
    ctx.fill();ctx.stroke()
  })
}
