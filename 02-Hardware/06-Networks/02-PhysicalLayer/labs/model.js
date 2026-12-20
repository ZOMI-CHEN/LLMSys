// Run node check.js in this directory. Time in us, net lane rate in Gbit/s.
const seq=(n,f)=>Array.from({length:n},(_,i)=>f(i))
function signal({pam=1,tau=.65,snr=20,jitter=.04,ffe=1,ctle=1,dfe=1,relay=0}={}){
  let seed=62
  const rand=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)+.5)/4294967296
  const normal=()=>Math.sqrt(-2*Math.log(rand()))*Math.cos(2*Math.PI*rand())
  const bits=seq(16384,()=>+(rand()>.5)), m=pam?4:2, width=pam+1
  const code=[0,1,3,2], level=i=>2*i/(m-1)-1
  const src=seq(bits.length/width,i=>pam?code[bits[2*i]*2+bits[2*i+1]]:bits[i])
  const eyes=[[],[],[]], t=tau/(relay+1), u=t/(1+.6*ctle)
  const a=ffe*.12, gain=1/(1+a), sigma=10**(-snr/20)*Math.sqrt(pam?5/9:1)
  // At phase 0.75 UI, normalize by main cursor and cancel first postcursor.
  const q=Math.exp(-.75/u), main=gain*(1-q)
  const post=gain*(q*(1-Math.exp(-1/u))-a*(1-q))
  function segment(input,show){
    let raw=0,eq=0,last=0,decision=0
    return input.map((s,i)=>{
      const x=level(s),tx=gain*(x-a*last)
      const response=(v,time,rc)=>tx+(v-tx)*Math.exp(-time/rc)
      const noise=sigma*normal(), phase=Math.min(1,Math.max(0,.75+jitter*normal()))
      const y=z=>(response(eq,z,u)+noise*(1+.25*ctle)-dfe*post*decision)/main
      if(show&&i<202){
        for(let k=0;k<24;k++){
          const z=k/24
          eyes[0].push(tx);eyes[1].push(response(raw,z,t)+noise);eyes[2].push(y(z))
        }
      }
      const r=Math.max(0,Math.min(m-1,Math.round((y(phase)+1)*(m-1)/2)))
      raw=response(raw,1,t);eq=response(eq,1,u);last=x;decision=level(r)
      return r
    })
  }
  const mid=relay?segment(src,false):src
  const out=segment(mid,true), rx=out.flatMap(i=>pam?[code[i]>>1,code[i]&1]:[i])
  const errors=rx.reduce((v,b,i)=>v+(b!==bits[i]),0)
  return {bits,rx,eyes,errors,ber:errors/bits.length,symbols:out.filter((x,i)=>x!==src[i]).length}
}
function traffic({kind=0,p=8,n=256,hot=0,layout=0,lanes=8,rate=100,fixed=.5,distance=2,compute=20}={}){
  const matrix=seq(p,()=>seq(p,()=>0)), vector=6144*2
  let rounds=1,bytes=0,remote=0,peak=0
  if(!kind){
    // Every token selects 16 unique experts. A hot token targets IDs 0..15.
    for(let i=0;i<p;i++)for(let j=0;j<n;j++)for(let k=0;k<16;k++){
      const e=j<n*hot/100?k:(i*32+j*16+k)%256
      matrix[i][layout?e%p:Math.floor(e*p/256)]++
    }
    const tx=matrix.map((row,i)=>row.reduce((a,b)=>a+b)-row[i])
    const rx=seq(p,j=>matrix.reduce((v,row,i)=>v+(i===j?0:row[j]),0))
    peak=Math.max(...tx,...rx);remote=tx.reduce((a,b)=>a+b)/(p*n*16)
    bytes=peak*vector;rounds=2
  }else if(kind===1){bytes=n*vector/p;rounds=2*(p-1)}
  else if(kind===2)bytes=n*2*(48*576+12*128)
  else bytes=n*1024
  const bw=lanes*rate/8,alpha=fixed+distance/200
  const serial=bytes*rounds/(bw*1000), time=bytes?serial+alpha*rounds:0
  return {matrix,peak,remote,bytes,rounds,bw,serial,time,cross:alpha*bw*1000,total:time+compute}
}
function lineRate(n,r,p,e){return n*r*(p+1)*e/8}
if(typeof module!=='undefined')module.exports={traffic,signal,lineRate}
