// Counts are per kernel, except residency (per SM) and pipeline (per CTA).
function grid(m,b,mode=0,sm=132){
  const weights=[[256],[129,63,48,16],[64,64,64,64],[253,1,1,1]][mode]
  let end=0
  const rows=weights.map(w=>Math.round((end+=w)*m/256)-Math.round((end-w)*m/256))
  const blocks=rows.reduce((n,x)=>n+Math.ceil(x/b),0)
  const cta=32*blocks, waves=Math.ceil(cta/sm)
  return {rows,blocks,cta,waves,tile:m/(b*blocks),wave:cta/(sm*waves)}
}
// s is user SMEM in KiB. Include the 1 KiB CTA reservation, ignore allocation rounding.
function resident(r,s,t=256){
  const limits=[32,2048/t,Math.floor(65536/(t*r)),Math.floor(228/(s+1))]
  const blocks=Math.min(...limits)
  return {blocks,limits,occ:blocks*t/2048}
}
function access(stride,offset=0){
  const banks=Array(32).fill(0), sectors=new Set()
  for(let i=0;i<32;i++){
    const word=offset+i*stride
    banks[word%32]++
    sectors.add(Math.floor(word/8))
  }
  return {banks,conflict:Math.max(...banks),sectors:sectors.size}
}
// Transfers can be initiated every gap ticks. Slot i is held until compute i completes.
function pipe(stages,l,c,n,k,gap=l){
  const mem=stages*k/2
  const cap=resident(64,mem)
  const events=[]
  let next=0,free=0
  for(let i=0;i<n;i++){
    const start=Math.max(next,events[i-stages]?.end??0)
    const ready=start+l, run=Math.max(free,ready)
    free=run+c
    next=start+gap
    events.push({start,ready,run,end:free})
  }
  return {events,time:free,mem,cap}
}
function video(p,t=16){
  const tokens=256*t/p
  return {tokens,scores:tokens**2,cta:grid(tokens,64).cta}
}
// Single query, pre-scaled scores, arbitrary value dimension. No all-masked rows.
function online(scores,values,size){
  let m=-Infinity,l=0,u=values[0].map(()=>0)
  for(let j=0;j<scores.length;j+=size){
    const block=scores.slice(j,j+size)
    const next=Math.max(m,...block), a=Math.exp(m-next)
    l*=a
    u=u.map(x=>x*a)
    block.forEach((s,i)=>{
      const w=Math.exp(s-next)
      l+=w
      u=u.map((x,k)=>x+w*values[j+i][k])
    })
    m=next
  }
  return u.map(x=>x/l)
}
if(typeof module!=='undefined')module.exports={grid,resident,access,pipe,video,online}
