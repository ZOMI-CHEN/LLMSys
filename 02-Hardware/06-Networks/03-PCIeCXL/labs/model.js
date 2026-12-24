const {param:p,models,net} = DATA
// Payload rates are decimal GB/s. Latencies here are in microseconds.
function limits(width, ghz, channels, d2d, external, io) {
  const axi=width*ghz*channels/8
  return {axi,peak:Math.min(axi,d2d,io,external)}
}
function latency(size,hops,forward,queue) {
  return 0.5+hops*(forward+queue)+size/55000
}
function transfer(size, peak, alpha, depth, request, rtt, read) {
  const rate = read ? Math.min(peak,depth*request/(1000*rtt)) : peak
  const us = alpha + size/(1000*rate)
  return [rate,us,size/(1000*us)]
}
// Steady-state shares describe infinite backlog. For one equal-size round,
// bound completion independently by counting bytes on each directed link.
function roundMetrics({routes,flows,links,total},bytes) {
  const counts=new Map()
  for(const path of routes) for(let i=1;i<path.length;i++){
    const edge=path[i-1]+'/'+path[i]
    counts.set(edge,(counts.get(edge)||0)+1)
  }
  let ms=0, edge='', count=0, capacity=0
  for(const [a,b,c] of links) for(const key of [a+'/'+b,b+'/'+a]){
    const n=counts.get(key)||0, time=n*bytes/(c*1e6)
    if(time>ms){
      ms=time
      edge=key.replace('/',' → ')
      count=n
      capacity=c
    }
  }
  return {total,min:Math.min(...flows.map(f=>f[2])),ms,edge,count,capacity}
}
function decode(j,s,b,mode,bw,hot) {
  const m=models[j], g=m.groups, pin=b*(m.fixed+m.index*s), main=b*m.main*s
  const size=pin+main, spill=Math.max(0,size-p.hbm)
  if(pin>p.hbm || spill>p.remote[mode]*2**30) return null
  const selected=b*m.main*(m.k?Math.min(s,m.k):s)
  const cold=Math.max(selected*spill/main*(1-hot/100),selected-(main-spill))
  const local=pin+selected+b*(m.fixed+m.main+m.index)+(mode===3?-cold:cold)
  const work=(p.compute+local/(p.local*1e6))/g
  const legs=[[],[p.h2d],[bw,p.h2d],[bw],[bw,p.h2d],[Math.min(bw,p.h2d)]][mode]
  const dma=cold?legs.reduce((t,r)=>t+p.startup+cold/(g*r*1e6),0):0
  const trace=[]
  // Preserve the exact boundary instead of recovering it by subtraction.
  let t=0, computeStart=0
  for(let i=0;i<g;i++) {
    const start=mode===4?computeStart:t, ready=start+dma
    computeStart=Math.max(ready,t)
    t=computeStart+work
    trace.push([start,ready,computeStart,t])
  }
  return {size,spill,read:pin+selected,cold,work,dma,t,trace}
}
function capacity(j,s,mode,bw,hot) {
  let maxBatch=0,rate=0,best=0
  for(let b=1;b<=32;b++){
    const v=decode(j,s,b,mode,bw,hot)
    if(v && v.t<=p.slo){
      maxBatch=b
      const next=1000*b/v.t/p.tokens
      if(next>rate){ rate=next; best=b }
    }
  }
  return {maxBatch,rate,best}
}
