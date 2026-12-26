// Route loads use sixteenths of the total batch (quarters of one sender).
function eightBounds(data,pattern,bw,amount){
  const {matrix,networks}=data.eight[pattern]
  const rx=matrix[0].map((_,j)=>matrix.reduce((s,row)=>s+row[j],0))
  const total=4*amount
  const rows=Object.entries(networks).map(([name,{peak,cross}])=>{
    const {low:ports,links,cut}=data.architecture[name].find(r=>r.p===8)
    const rate=bw/ports, capacity=cut*rate
    const bound=Math.min(capacity,4*bw,16*bw/Math.max(...rx),16*rate/peak)
    return {name,ports,links,cut,rate,capacity,bound,cross,us:total/(bound*1000)}
  })
  return {matrix,rx,rows,total}
}
if(typeof module!=='undefined')module.exports=eightBounds

function eightView({bw,amount},index){
  const pattern=['uniform','pair','hot'][index]
  const {matrix,rows,total,rx}=eightBounds(DATA,pattern,bw,amount)
  const [ring,mesh,sw]=rows
  const unit=amount/4
  const explain=[
    `每张源卡给四个目的地各发 ${size(unit)}。全互联的 16 条跨边都在传数据。环上遇到等长路径时先走编号较小的邻居，两条跨边分别承担 ${ring.cross.map(n=>size(n*unit)).join(' 和 ')}。较忙的那条决定了整批时间下界。`,
    `GPU 0 发给 7，1 发给 6，2 发给 5，3 发给 4。全互联只用到 4 条直连边，合计 ${f(mesh.bound)} GB/s。环上两条跨边各传 ${size(total/2)}，合计可用带宽上限反而更高。`,
    `四张卡都发给 GPU 4。交换芯片的 4 个入口可以一起收，但 GPU 4 的接收口只有 ${bw} GB/s。相比均匀分发，交换网络的时间下界从 ${f(total/(4*bw*1000))} μs 增至 ${f(sw.us)} μs。`
  ][index]
  const cell=n=>`<td data-load="${n}">${n?f(n*unit/1048576):'–'}</td>`
  const grid=`<table class="traffic"><caption>每对 GPU 传输量（MB）</caption>
    <thead><tr><th>源 ↓ 目的 →</th>${seq(4).map(j=>'<th scope="col">'+(j+4)+'</th>').join('')}</tr></thead>
    <tbody>${matrix.map((row,i)=>`<tr><th scope="row">${i}</th>${row.map(cell).join('')}</tr>`).join('')}</tbody>
    <tfoot><tr><th scope="row">接收量</th>${rx.map(cell).join('')}</tr></tfoot></table>`
  const compare=rows.map(r=>`<div class="budget-row">
    <div class="budget-head"><b>${r.name==='Switch'?'理想单级 Switch':r.name}</b><span>每卡 ${r.ports} 口 · 共 ${r.links} 条双工链路 · 每口 ${f(r.rate)} GB/s</span></div>
    <div class="tracks" aria-hidden="true"><div style="width:${100*r.capacity/(4*bw)}%"></div><div style="width:${100*r.bound/(4*bw)}%"></div></div>
    <div class="measures"><span>二分带宽 <b>${f(r.capacity)}</b> GB/s</span><span>本批上限 <b>${f(r.bound)}</b> GB/s</span><span>至少 <b>${f(r.us)}</b> μs</span></div>
  </div>`).join('')
  return tabs(['均匀分发','一一配对','汇入 GPU 4'])+
    `<div class="allocation">${grid}<div class="verdict" aria-live="polite"><strong>同样发送 ${size(total)}，哪些链路最忙？</strong><p>${explain}</p></div></div>
    <div class="key"><span><i style="background:#5583bc"></i> 理论单向二分带宽</span><span><i style="background:#11816e"></i> 本批传输带宽上限</span><span>满格 ${f(4*bw)} GB/s</span></div>
    ${compare}
    <p>每卡带宽均分给各端口。用单口带宽乘以跨区链路数，就得到蓝条的长度。环、全互联和交换网络分别有 2、16、4 条跨区链路。理想交换芯片可同时接收 ${f(8*bw)} GB/s，本次只有一半 GPU 发送。</p>
    <p>按单条最短路径转发，假设中间节点具备硬件转发能力。把 ${size(total)} 除以端口、切面和最忙链路共同允许的带宽上限，得到整批时间下界。未计启动、协议与排队开销。1 MB = 1,048,576 B，1 GB/s = 10⁹ B/s。</p>`
}
