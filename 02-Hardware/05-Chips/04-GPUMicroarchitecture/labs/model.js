// p independent chains per warp, w warps on one SM, lanes fully active.
// Even assignment to four partitions. One dependency per chain.
function throughput(p,w,l,interval,base,words){
  const r=base+words*p
  let ipc=0
  for(let i=0;i<4;i++){
    const n=Math.floor((w+3-i)/4)
    ipc+=Math.min(n*p/l,1/interval)
  }
  const blocks=Math.min(32,Math.floor(64/w),Math.floor(65536/(32*r*w)))
  return {r,ipc,util:ipc*interval/4,occ:blocks*w/64,blocks}
}
// n instructions round-robin in a single warp. Report issue and completion.
function schedule(n,p,l,gap){
  const ready=Array(p).fill(0),result=[]
  let next=0
  for(let i=0;i<n;i++){
    const id=i%p,t=Math.max(next,ready[id])
    ready[id]=t+l
    result.push({id,t,end:t+l})
    next=t+gap
  }
  return result
}
// FP16/BF16 m16n8k16; reg is relative to the PTX brace list.
function fragment(i,j,k){
  const pair=(k>>1)%4
  return {
    a:{lane:4*(i%8)+pair,reg:(i>>3)+2*(k>>3),half:k%2},
    b:{lane:4*j+pair,reg:k>>3,half:k%2},
    d:{lane:4*(i%8)+(j>>1),reg:2*(i>>3)+j%2}
  }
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
if(typeof module!=='undefined')module.exports={resident,access,pipe,fragment,schedule,throughput}
