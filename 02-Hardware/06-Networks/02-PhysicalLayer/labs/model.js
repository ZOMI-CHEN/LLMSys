// Run node check.js in this directory. Time in us, net lane rate in Gbit/s.
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i))
function signal({pam=1,tau=.65,snr=20,jitter=.04,ffe=1,ctle=1,dfe=1,relay=0,sample=.75}={}){
  let seed=62
  const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)+.5)/4294967296
  const normal=()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand())
  const bits=seq(16384,()=>+(rand()>.5)), m=pam?4:2, width=pam+1
  const code=[0,1,3,2], level=i=>2*i/(m-1)-1
  const src=seq(bits.length/width,i=>pam?code[bits[2*i]*2+bits[2*i+1]]:bits[i])
  const eyes=[[],[],[]], t=tau/(relay+1), u=t/(1+.6*ctle)
  const a=ffe*.12, gain=1/(1+a), sigma=10**(-snr/20)*Math.sqrt(pam?5/9:1)
  // Use the same 1/24 UI grid for feedback tuning, decisions and eye margins.
  const bin=Math.max(1,Math.min(23,Math.round(sample*24))),nominal=bin/24
  const q=Math.exp(-nominal/u), main=gain*(1-q)
  const post=gain*(q*(1-Math.exp(-1/u))-a*(1-q))
  let miss=null
  function segment(input,show){
    let raw=0,eq=0,last=0,decision=0
    return input.map((s,i)=>{
      const x=level(s),tx=gain*(x-a*last)
      const response=(v,time,rc)=>tx+(v-tx)*Math.exp(-time/rc)
      const noise=sigma*normal(), phase=Math.min(1,Math.max(0,nominal+jitter*normal()))
      const y=z=>(response(eq,z,u)+noise*(1+.25*ctle)-dfe*post*decision)/main
      if(show&&i<202){
        for(let k=0;k<24;k++){
          const z=k/24
          eyes[0].push(tx);eyes[1].push(response(raw,z,t)+noise);eyes[2].push(y(z))
        }
      }
      const r=Math.max(0,Math.min(m-1,Math.round((y(phase)+1)*(m-1)/2)))
      if(show&&!miss&&r!==s){
        // Preserve the actual jittered decision, even outside the displayed windows.
        miss={index:i,phase,value:y(phase),sent:level(s),received:level(r),trace:seq(25,k=>y(k/24))}
      }
      raw=response(raw,1,t);eq=response(eq,1,u);last=x;decision=level(r)
      return r
    })
  }
  const mid=relay?segment(src,false):src
  const out=segment(mid,true), rx=out.flatMap(i=>pam?[code[i]>>1,code[i]&1]:[i])
  const errors=rx.reduce((v,b,i)=>v+(b!==bits[i]),0)
  // First UI of each plotted window. Partition by the input to the last segment.
  const openings=seq(m-1,b=>{
    const threshold=(level(b)+level(b+1))/2
    const gaps=seq(24,k=>{
      let low=-Infinity,high=Infinity
      for(let j=0;j<200;j++){
        const v=eyes[2][24*j+k]
        if(mid[j]<=b)low=Math.max(low,v)
        else high=Math.min(high,v)
      }
      return {height:Math.max(0,high-low),open:low<threshold&&threshold<high}
    })
    // Span between observed phase samples, without extrapolating past the grid.
    let l=bin,r=bin
    if(gaps[bin].open){
      while(l>0&&gaps[l-1].open)l--
      while(r<23&&gaps[r+1].open)r++
    }
    return {height:gaps[bin].height,width:(r-l)/24}
  })
  return {nominal,openings,miss,bits,rx,eyes,errors,ber:errors/bits.length,symbols:out.filter((x,i)=>x!==src[i]).length}
}
// Receive-side design screen. Only the 112G row uses Guo et al.'s area.
// Pitch, channel slope and the packaging budgets are explicit scenarios.
const profiles=[
 {rate:56,pitch:.20,area:.15,loss:6,limit:25},
 {rate:112,pitch:.25,area:.195,loss:10,limit:29.6},
 {rate:224,pitch:.32,area:.26,loss:18,limit:31}
]
function budget({count=16,grade=1,energy=5,edge=5,area=4,power=10,reach=1,eff=90}={}){
 const q=profiles[grade],laneW=q.rate*energy/1000
 const loss=6+reach*q.loss,margin=q.limit-loss
 const limits=[edge/q.pitch,area/q.area,power/laneW].map(v=>Math.floor(v+1e-9))
 const max=margin<0?0:Math.min(...limits)
 const raw=q.rate*count/8,net=raw*eff/100,accepted=Math.min(count,max)*q.rate*eff/800
 return {q,raw,net,usedArea:count*q.area,length:count*q.pitch,watts:laneW*count,
   loss,margin,limits,max,density:accepted/edge,accepted}
}

// One representative source-to-destination path per endpoint, full duplex.
// Distances and fixed delays are per hop. Energy covers both PHYs per wire bit.
function route({path=0,lanes=8,rate=100,span=1,fixed=.5,energy=5,weak=0,extra=0}={}){
 const nic=path===1||path===2
 const switches=path===0?0:1+(nic?extra:0)
 const nodes=['GPU A'],segments=[]
 function hop(name,end,bw,eta,scale=1){
  nodes.push(end)
  segments.push({name,bw:bw*scale,eta})
 }
 const host=path===1?64*128/130:118,eta=path===1?128/130:236/256
 if(nic)hop('PCIe '+(path+4)+'.0','NIC A',host,eta)
 for(let i=0;i<=switches;i++){
  const dest=i<switches?'SW '+(i+1):nic?'NIC B':'GPU B'
  hop(['C2C','网络','网络','Scale-Up'][path],dest,lanes*rate/8,16/17,i===0&&weak ? .5 : 1)
 }
 if(nic)hop('PCIe '+(path+4)+'.0','GPU B',host,eta)
 const bw=Math.min(...segments.map(h=>h.bw))
 const distance=(nic ? .4+10*(1+switches):path===3?4:.2)*span
 const alpha=segments.length*fixed+distance/200
 const perBit=segments.reduce((sum,h)=>sum+energy/h.eta,0)
 return {nodes,segments,bw,distance,alpha,perBit,conversions:nic?2:0}
}

function traffic({kind=0,p=8,n=256,hot=0,layout=0,compute=20,freq=1000,...link}={}){
  const matrix=seq(p,()=>seq(p,()=>0)), vector=6144*2
  const owner=e=>layout?e%p:Math.floor(e*p/256)
  let tx=[],rx=[],experts=[]
  let rounds=1,bytes=0,remote=0,peak=0
  if(!kind){
    // Every token selects 16 unique experts. A hot token targets IDs 0..15.
    experts=seq(p,()=>[])
    for(let e=0;e<256;e++)experts[owner(e)].push(e)
    for(let i=0;i<p;i++)for(let j=0;j<n;j++)for(let k=0;k<16;k++){
      const e=j<n*hot/100?k:(i*32+j*16+k)%256
      matrix[i][owner(e)]++
    }
    tx=matrix.map((row,i)=>row.reduce((a,b)=>a+b)-row[i])
    rx=seq(p,j=>matrix.reduce((v,row,i)=>v+(i===j?0:row[j]),0))
    peak=Math.max(...tx,...rx);remote=tx.reduce((a,b)=>a+b)/(p*n*16)
    bytes=peak*vector;rounds=2
    tx=tx.map(v=>v*vector);rx=rx.map(v=>v*vector)
  }else if(kind===1){bytes=n*vector/p;rounds=2*(p-1)}
  else if(kind===2)bytes=n*2*(48*576+12*128)
  else bytes=n*1024
  const path=route(link),{bw,alpha,perBit}=path
  const serial=bytes*rounds/(bw*1000),time=bytes?serial+alpha*rounds:0
  // Count each directed transfer once at its source, including the return phase.
  const groupBytes=kind===0?2*tx.reduce((a,b)=>a+b,0):bytes*rounds*(kind===1?p:1)
  return {matrix,tx,rx,experts,vector,path,groupBytes,mJ:groupBytes*8*perBit/1e9,
    offered:time*freq/1e6,peak,remote,bytes,rounds,bw,serial,time,cross:alpha*bw*1000,total:time+compute}
}
function lineRate(n,r,p,e){return n*r*(p+1)*e/8}
if(typeof module!=='undefined')module.exports={traffic,signal,lineRate,budget,route}
