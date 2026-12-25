// LLMSys V1.2. One forward event per matrix. Rows are senders, columns receivers.
const cfg=typeof module==='undefined'?spec:require('./spec.js')
const ranks=n=>Array.from({length:n},(_,i)=>i)
const matrix=n=>ranks(n).map(()=>Array(n).fill(0))
const sum=a=>a.reduce((x,y)=>x+y,0)
function traffic({mode,p,b,n,k,route,stripe,group,split=false}) {
  const m=matrix(p), token=[], H=cfg.H, S=n*H*b
  const domain=i=>stripe?i%Math.ceil(p/group):Math.floor(i/group)
  const owner=e=>Math.floor(e*p/256)
  for(let i=0;i<p;i++){
    const next=(i+1)%p
    if(mode==='EP'){
      // Each synthetic router repeats after one candidate pool. Count full
      // periods and the tail exactly, even for million-token stress tests.
      const local=route===2, pool=local?256*Math.min(group,p)/p:256
      const eligible=ranks(p).filter(r=>domain(r)===domain(i))
      for(let t=0;t<Math.min(n,pool);t++){
        const copies=1+Math.floor((n-1-t)/pool)
        const choices=new Set()
        if(route===1)for(let e=0;e<k/2;e++)choices.add(e)
        for(let j=0;choices.size<k;j++){
          let e=(t+(route===0?256/k:17)*j+31*i)%pool
          if(local){
            e=eligible[Math.floor(e*p/256)]*256/p+e%(256/p)
          }
          choices.add(e)
        }
        for(const e of choices){
          if(!t&&!i)token.push(e)
          m[i][owner(e)]+=copies*H*b
        }
      }
    } else if(mode==='PP') {if(i<p-1)m[i][next]=S}
    else if(mode==='CP') m[i][next]=n*cfg.kv/2/cfg.gqa*b*(p-1)/p
    else m[i][next]=2*(p-1)/p*(mode==='DP'?cfg.params*b:S)
  }
  const cuts=matrix(p),rx=Array(p).fill(0),tx=rx.slice()
  let cross=0
  m.forEach((row,i)=>row.forEach((v,j)=>{
    if(!split&&i===j)return
    rx[j]+=v;tx[i]+=v
    if(split||domain(i)!==domain(j)){cross+=v;cuts[domain(i)][domain(j)]+=v}
  }))
  return {tx,rx,cuts,m,domain,token,cross,wire:sum(tx),peak:Math.max(...tx,...rx),
    cut:Math.max(...cuts.map(sum),...ranks(p).map(j=>sum(cuts.map(r=>r[j])))),
    skew:sum(rx)?Math.max(...rx)*p/sum(rx):0}
}
function dense({n,b,batch,step,p,replica=0}){
  const kv=cfg.kv/2*n*b*batch, fixed=cfg.fixed*batch
  const pre=n*batch*cfg.H*2,dec=pre/n
  // One row-sharded FFN output per layer. Count GDN only when its output is sharded.
  const reductions=cfg.layers+cfg.gqa+(replica?0:cfg.gdn)
  return {reductions,kv,fixed,live:fixed+kv*(1+step/n),pre,dec,send:2*(p-1)/p*(pre+step*dec)*reductions}
}
function video({frames,width,patch,steps,axis,mask,grid}){
  const shape=grid||[Math.ceil(frames/4),Math.ceil(width*9/16/8/patch),Math.ceil(width/8/patch)]
  const n=shape.reduce((x,y)=>x*y), d=shape[axis],m=matrix(4)
  const rank=x=>Math.floor(4*x/d)
  // All tokens in one plane have the same set of destination ranks.
  // Union over queries in that rank, with one KV copy per source token.
  const owners=ranks(d).map(rank)
  for(let s=0;s<d;s++){
    const need=new Set()
    for(let q=0;q<d;q++)
      if(mask===0||(mask===1?Math.abs(q-s)<=1:q===s))need.add(rank(q))
    for(const j of need)if(j!==rank(s))m[rank(s)][j]+=n/d*2*cfg.videoH*2
  }
  const layer=sum(m.map(sum))
  return {shape,n,m,owners,layer,total:layer*cfg.depth*steps}
}
// GB/s converts to 1000 bytes per microsecond.
function link(cut,peak,bw,up,alpha,ioBandwidth=Infinity){
  const out=cut/(bw*1000),endpoint=peak/(up*1000)
  const io=cut/(ioBandwidth*1000)
  const transfer=Math.max(out,endpoint,io),start=transfer?alpha:0
  return {out,endpoint,io,transfer,start,time:transfer+start}
}
function handoff(size,rate,efficiency,budget){
  const bw=rate*efficiency/800,ms=size/bw/1e6
  return {bw,ms,required:size/budget/1e6*800/efficiency}
}
// One complete Ring All-Reduce, no overlap. Times in us except stage and budget (ms).
function reduction({decode,batch,n,p,b,bw,alpha,budget,replica}){
  const rows=batch*(decode?1:n),size=rows*cfg.H*b
  const count=cfg.layers+cfg.gqa+(replica?0:cfg.gdn)
  const volume=size*2*(p-1)/p,transfer=volume/(bw*1000)
  const us=alpha+transfer,stage=us*count/1000,window=budget*1000/count
  return {rows,count,size,volume,transfer,us,stage,window,
    required:window>alpha?volume/(window-alpha)/1000:Infinity}
}
// One request, full context, no prefix reuse. Only GQA K/V changes format.
function stateTransfer({n,b,bw,budget=cfg.handoffBudget}){
  const {kv,fixed,live}=dense({n,b,batch:1,step:0,p:cfg.p})
  return {kv,fixed,live,ms:live/(bw*1e6),required:live/(budget*1e6)}
}
// Integer expert copies for 64 tokens from each source. Diagonal copies stay local.
function routes(hot,bytes){
  const copies=hot?[[0,427,86,85],[768,0,85,85],[768,85,0,85],[427,85,86,0]]:
    ranks(4).map(i=>ranks(4).map(j=>i===j?0:256))
  return copies.map(row=>row.map(x=>x*cfg.H*bytes))
}
function distribution({clip,variant,stripe,up,out,alpha,b=2}){
  const vid=clip?video({grid:cfg.shape,steps:cfg.steps,axis:0,mask:variant}):null
  const m=clip?vid.m:routes(variant,b)
  const tx=m.map(sum),rx=ranks(4).map(i=>sum(m.map(row=>row[i])))
  const groups=stripe?[[0,2],[1,3]]:[[0,1],[2,3]]
  const cuts=groups.map((group,k)=>sum(group.map(i=>sum(groups[1-k].map(j=>m[i][j])))))
  const peak=Math.max(...rx,...tx),cut=Math.max(...cuts)
  const cost=link(cut,peak,out,up,alpha)
  return {m,vid,groups,cuts,tx,rx,peak,cut,total:sum(tx),...cost}
}
if(typeof module!=='undefined')module.exports={traffic,dense,video,link,handoff,reduction,distribution,stateTransfer}
