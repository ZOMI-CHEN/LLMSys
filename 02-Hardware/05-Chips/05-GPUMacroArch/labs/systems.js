// Units: bytes and decimal GB/s for transmission, milliseconds for schedules.
// These models count payload only. They do not emulate instructions or routing.
function projection(m,n=4096){
  const bytes=2*(m*4096+4096*n+m*n)
  return {bytes, intensity:2*m*4096*n/bytes,cta:Math.ceil(m/128)*Math.ceil(n/128)}
}
function multicast(m,rows,cols){
  const nr=Math.ceil(m/128), valid=Math.min(rows,nr)
  // One copy of each distinct A and B per cluster. Exclude inactive CTAs.
  return {valid,source:16*(nr*32/cols+32*Math.ceil(nr/rows)),
    target:32*nr*32,first:16*(valid+cols),copies:32*valid*cols}
}
function tensor(m,p,bw,op){
  const full=m*4096*2, rounds=(p-1)*(op==='AllReduce'?2:1)
  const bytes=full*rounds/p
  return {rounds,bytes,us:rounds*2+bytes/(bw*1000)}
}
// One serialized stream. NVLink intervals in the schematic are included
// in, rather than added to, the fixed budgets for forward and backward.
function training(tp,p,precision,mb,bw,overlap,save){
  const g=50000*precision/tp, ratio=2*(p-1)/p, n=Math.ceil(g/mb)
  const base=120+240+25+save
  const windows=[]
  let first=0,end=0
  if(p>1)for(let i=0;i<n;i++){
    const size=Math.min(mb,g-i*mb)
    const ready=360-240*overlap/100*(1-(i*mb+size)/g)
    if(!i)first=ready
    const start=Math.max(end,ready)
    end=start+.02+ratio*size/bw
    if(windows.length && windows.at(-1)[1]===start)windows.at(-1)[1]=end
    else windows.push([start,end,2])
  }
  const tail=Math.max(0,end-360)
  return {gb:g*ratio/1000,n,first,end,windows,tail,ms:base+tail,eff:base/(base+tail)}
}
function inference(batch,len,precision,hit,bw){
  const kv=batch*len*32*2*8*128*precision
  const transfer=bw?kv*(1-hit/100):0
  const handoff=bw?transfer/(bw*1e6):0
  const prefill=batch*len/1000
  return {kv,transfer,handoff,ttft:2+prefill+1,tpot:(50e9+kv)/4e9+.5}
}
// Four racks, each originates 100 tokens. Uniform class rotates through
// expert IDs, hot class routes to the same top-k set beginning with E0.
// A single proxy per rack exchanges one copy per active peer if grouped.
function routing(k,layout,hot,width,mode){
  const map=Array.from({length:64},(_,i)=>{
    const pos=layout==='轮转'?i%4:Math.floor(i/16)
    return [pos,Math.floor((layout==='轮转'?i/4:i%16))%width]
  })
  const load=Array(4*width).fill(0),flow=Array(16).fill(0)
  for(let r=0;r<4;r++)for(let t=0;t<100;t++){
    const seen=new Set()
    for(let j=0;j<k;j++){
      const e=((t<hot?0:(t*17+13*r))+j)%64
      const [dst,g]=map[e]
      load[dst*width+g]++
      if(dst!==r&&(mode==='逐分支'||!seen.has(dst)))flow[4*r+dst]+=12
      seen.add(dst)
    }
  }
  const tx=[0,0,0,0],rx=tx.slice()
  flow.forEach((x,i)=>{tx[i>>2]+=x;rx[i%4]+=x})
  const peak=Math.max(...tx,...rx)
  return {map,load,flow,tx,rx,peak,us:peak*1024/100000,expert:Math.max(...load)*.1}
}
if(typeof module!=='undefined')module.exports={projection,multicast,tensor,training,inference,routing}
