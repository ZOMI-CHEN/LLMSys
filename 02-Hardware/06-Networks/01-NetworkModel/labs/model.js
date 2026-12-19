// LLMSys V1.2. One forward event per matrix. Rows are senders, columns receivers.
const ranks=n=>Array.from({length:n},(_,i)=>i)
const matrix=n=>ranks(n).map(()=>Array(n).fill(0))
const sum=a=>a.reduce((x,y)=>x+y,0)
function traffic({mode,p,b,n,k,route,stripe,group,split=false}) {
  const m=matrix(p), token=[], H=6144, S=n*H*b
  const domain=i=>stripe?i%Math.ceil(p/group):Math.floor(i/group)
  const owner=e=>Math.floor(e*p/256)
  for(let i=0;i<p;i++){
    const next=(i+1)%p
    if(mode==='EP'){
      for(let t=0;t<n;t++){
        // Odd stride is coprime with each power-of-two pool.
        const local=route===2, pool=local?256*Math.min(group,p)/p:256
        const choices=new Set()
        if(route===1)for(let e=0;e<k/2;e++)choices.add(e)
        for(let j=0;choices.size<k;j++){
          let e=(t+(route===0?256/k:17)*j+31*i)%pool
          if(local){
            const eligible=ranks(p).filter(r=>domain(r)===domain(i))
            e=eligible[Math.floor(e*p/256)]*256/p+e%(256/p)
          }
          choices.add(e)
        }
        for(const e of choices){
          if(!t&&!i)token.push(e)
          m[i][owner(e)]+=H*b
        }
      }
    } else if(mode==='PP') {if(i<p-1)m[i][next]=S}
    else if(mode==='CP') m[i][next]=2*n*4*256*b*(p-1)/p
    else m[i][next]=2*(p-1)/p*(mode==='DP'?50416609280*b:S)
  }
  const cuts=matrix(p),rx=Array(p).fill(0),tx=rx.slice()
  let cross=0
  m.forEach((row,i)=>row.forEach((v,j)=>{
    if(!split&&i===j)return
    rx[j]+=v;tx[i]+=v
    if(split||domain(i)!==domain(j)){cross+=v;cuts[domain(i)][domain(j)]+=v}
  }))
  return {m,domain,token,cross,wire:sum(tx),peak:Math.max(...tx,...rx),
    cut:Math.max(...cuts.map(sum),...ranks(p).map(j=>sum(cuts.map(r=>r[j])))),
    skew:sum(rx)?Math.max(...rx)*p/sum(rx):0}
}
function dense({n,b,batch,step,p}){
  const kv=16*2*4*256*n*b*batch, fixed=48*(64*128*128*4+12288*4*2)*batch
  const pre=n*batch*6144*2,dec=pre/n
  return {kv,fixed,live:fixed+kv*(1+step/n),pre,dec,send:2*(p-1)/p*(pre+step*dec)*128}
}
function video({frames,width,patch,steps,axis,mask}){
  const shape=[Math.ceil(frames/4),Math.ceil(width*9/16/8/patch),Math.ceil(width/8/patch)]
  const n=shape.reduce((x,y)=>x*y), d=shape[axis],m=matrix(4)
  const rank=x=>Math.floor(4*x/d)
  // All tokens in one plane have the same set of destination ranks.
  // Union over queries in that rank, with one KV copy per source token.
  const owners=ranks(d).map(rank)
  for(let s=0;s<d;s++){
    const need=new Set()
    for(let q=0;q<d;q++)
      if(mask===0||(mask===1?Math.abs(q-s)<=1:q===s))need.add(rank(q))
    for(const j of need)if(j!==rank(s))m[rank(s)][j]+=n/d*2*6144*2
  }
  const layer=sum(m.map(sum))
  return {shape,n,m,owners,layer,total:layer*40*steps}
}
if(typeof module!=='undefined')module.exports={traffic,dense,video}
