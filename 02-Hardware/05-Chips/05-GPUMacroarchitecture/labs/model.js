// All cache keys denote whole 16 KiB tiles in one K slice.
function cache(group,capacity){
  let step=0
  const lru=new Set(), order=[], miss=[0,0]
  for(let base=0;base<16;base+=group)
    for(let j=0;j<32;j++)
      for(let i=base;i<base+group;i++){
        order[i*32+j]=step++
        for(const key of [i,16+j]){
          if(!lru.delete(key)) miss[+(key>=16)]++
          lru.add(key)
          if(lru.size>capacity) lru.delete(lru.values().next().value)
        }
      }
  return {order,miss,mib:(miss[0]+miss[1])/64}
}
function expert(tile,delta){
  const rows=[128+delta,128-delta,128,128]
  const padded=rows.map(t=>Math.ceil(t/tile)*tile)
  const slots=padded.reduce((a,b)=>a+b)
  return {rows,padded,cta:slots/tile*17,fill:512/slots}
}
function video(w,d){
  const size=4096*d*4/2**20
  return {size,visible:size*w/16,total:2*w*size,links:w*16}
}
function ports(n,h){
  const peak=h+(1-h)/n
  return {peak,eta:1/(n*peak)}
}
function dies(p,r,d){
  const memory=.5/p, link=r?d/r:Infinity
  return {memory,link,eta:Math.min(memory,link),knee:d/memory}
}
function bandwidth(q,latency,size){
  const demand=q*size/latency, peak=3328
  return {demand,peak,limit:Math.min(demand,peak),knee:Math.ceil(peak*latency/size)}
}
if(typeof module!=='undefined') module.exports={bandwidth,cache,expert,video,ports,dies}
