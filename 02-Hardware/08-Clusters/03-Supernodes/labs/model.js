// LLMSys V1.2 · logical bytes, decimal GB/s and milliseconds.
// One EP group is repeated identically. No traffic between replicas.
const SN = (() => {
  const d=6144, k=16, E=256, L=48, X=3*d*2176, vector=d*2
  const sizes=[8,16,32,64,128,256,512], domains=[8,32,64,128], batches=[1,2,4,8,16,32,64]
  const defaults={ep:128,b:16,place:'near',D:32}
  const scaling={b:16,D:256,layout:'packed',stages:2,up:200,out:25,cut:0.5,
    bytes:2,hot:0,fault:'none',slo:25}
  function rng(seed){
    let x=seed
    return n=>{x=(Math.imul(1664525,x)+1013904223)>>>0;return Math.floor(x*n/4294967296)}
  }
  const seq=n=>Array.from({length:n},(_,i)=>i)
  function trace({ep,b,place}){
    const order=seq(E), random=rng(83)
    if(place==='random') for(let i=E-1;i>0;i--){
      const j=random(i+1)
      ;[order[i],order[j]]=[order[j],order[i]]
    }
    const per=E/ep, matrix=seq(ep).map(()=>new Uint32Array(ep))
    // Keep route choices fixed when shuffling expert locations.
    for(let i=0;i<ep;i++){
      const draw=rng(2026+i*7919), start=Math.floor(i/8)*8*per, span=8*per
      for(let t=0;t<b;t++){
        const selected=new Set()
        while(selected.size<8)selected.add(start+draw(span))
        while(selected.size<k){
          const x=draw(E-span)
          selected.add(x<start?x:x+span)
        }
        for(const e of selected)matrix[i][Math.floor(order[e]/per)]++
      }
    }
    return {order,per,matrix}
  }
  function map(o=defaults,t=trace(o)){
    const {D,ep,b}=o, copies=128/ep
    const totals=[0,0,0], peaks=[]
    for(let c=0;c<3;c++){
      const tx=new Float64Array(ep),rx=new Float64Array(ep)
      for(let i=0;i<ep;i++)for(let j=0;j<ep;j++){
        if((i===j?0:(Math.floor(i/D))===(Math.floor(j/D))?1:2)!==c)continue
        const v=t.matrix[i][j]*vector
        tx[i]+=v;rx[j]+=v;totals[c]+=v*copies*2
      }
      peaks.push(Math.max(...tx,...rx))
    }
    const times=peaks.map((v,i)=>v?2*([0,.001,.007][i]+v/([2000,200,25][i]*1e6)):0)
    const ms=times[1]+times[2]
    return {D,totals,peaks,ms,rate:128*b*1000/ms,t}
  }
  // Per-source expected assignments at b=1. A fraction h of tokens selects
  // the same set of 16 distinct experts. The rest draw a uniform top-16.
  const cache=new Map()
  function demand({D,hot,layout}){
    const key=[D,hot,layout].join('/')
    if(cache.has(key))return cache.get(key)
    const tx=seq(3).map(()=>new Float64Array(512)),rx=tx.map(a=>a.slice())
    const leaves=new Float64Array(64), incoming=new Float64Array(64)
    const cuts=new Float64Array(1024/D)
    const phys=(g,i)=>layout==='packed'?g*E+i:i*2+g
    for(let g=0;g<2;g++) for(let i=0;i<E;i++)for(let j=0;j<E;j++){
      const a=phys(g,i),z=phys(g,j),u=Math.floor(a/D),v=Math.floor(z/D)
      const n=(1-hot)*k/E+(j<k?hot:0)
      const c=a===z?0:u===v?1:2
      tx[c][a]+=n;rx[c][z]+=n
      if(c===1 && (a>>3)!==(z>>3)){leaves[a>>3]+=n;incoming[z>>3]+=n}
      if(c===1&&((a%D<D/2)!==(z%D<D/2)))cuts[2*u+Number(a%D>=D/2)]+=n
    }
    const peak=tx.map((a,i)=>Math.max(...a,...rx[i]))
    const data={leaf:Math.max(...leaves,...incoming),peak,port0:Math.max(tx[1][0],rx[1][0]),cut:Math.max(...cuts)}
    cache.set(key,data)
    return data
  }
  function scale(o=scaling){
    const {D,b,up,out,cut,bytes,hot,fault,stages,slo}=o
    const q=demand(o),f=2*L*b*d*bytes/1e6
    const cap=D/2*up*cut*(fault==='switch' ? .75 : 1)
    const inj=Math.max(q.peak[1],q.port0/(fault==='link' ? .75 : 1))
    const local=f*q.peak[0]/2000
    const inside=q.peak[1]?2*L*(stages===1||D===8 ? .001 : .003)+f*inj/up:0
    const outside=q.peak[2]?2*L*.007+f*q.peak[2]/out:0
    const leaf=stages===2?q.leaf/(8*up*cut*(fault==='switch' ? .75 : 1)):0
    const wait=f*Math.max(0,Math.max(q.cut/cap,leaf)-inj/up)
    const expert=L*2*X*b*((1-hot)*k+hot*E)/120e9
    const other=8+.2*b
    const ms=local+inside+outside+wait+expert+other
    const rate=512*b*1000/ms
    return {D,cap,local,inside,outside,wait,expert,other,ms,rate,good:ms<=slo?rate:0}
  }
  return {d,k,E,L,X,vector,sizes,domains,batches,defaults,scaling,trace,map,demand,scale}
})()
if(typeof module!=='undefined')module.exports=SN
