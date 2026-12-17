// Dimensions are elements. Traffic is in KiB. Inputs BF16, output FP32.
const modes=['OS','WS','IS'], up=Math.ceil
function branch(w,p){return 1/(2-p**w-(1-p)**w)}
function shape(m,n,k,p,q){
 const space=m*n/(up(m/p)*p*up(n/q)*q), time=k/(k+p+q-2)
 return {space,time,use:space*time,cycles:up(m/p)*up(n/q)*(k+p+q-2)}
}
function wave(p,q,k,t){
 return Array.from({length:p*q},(_,i)=>{
  const step=t-Math.floor(i/q)-i%q
  return step>=0&&step<k?step:-1
 })
}
// Keep a rectangular group of tiles and stream one strip of each other tensor.
function traffic(M,N,K,S,swap=false){
 const m=M/32,n=N/32,k=K/32
 return modes.map((mode,i)=>{
  let best={total:Infinity}
  const [x,y]=[[m,n],[k,n],[m,k]][i]
  for(let a=1;a<=x;a++)for(let b=1;b<=y;b++){
   const size=[4*a*b+2*a+2*b,2*a*b+2*a+4*b,2*a*b+4*a+2*b][i]
   if(size>S)break
   const u=up(x/a),v=up(y/b)
   const parts=[[2*m*k*v,2*k*n*u,4*m*n],
     [2*m*k*v,2*k*n,4*m*n*(2*u-1)],
     [2*m*k,2*k*n*u,4*m*n*(2*v-1)]][i]
   const total=parts.reduce((x,y)=>x+y)
   if(total<best.total || (swap && total===best.total && i===0 && a>best.a))best={mode,total,parts,a,b,size}
  }
  return best
 })
}
// Hot routes concentrate on the first top-k experts, other tokens rotate evenly.
function route(T,E,R,h,P){
 const loads=Array(E).fill(0),hot=Math.floor(T*h/100)
 for(let i=0;i<T;i++)for(let j=0;j<R;j++)loads[i<hot?j:((i-hot)*R+j)%E]++
 const rows=loads.reduce((s,x)=>s+up(x/P)*P,0)
 return {loads,rows,use:T*R/rows,peak:Math.max(...loads)}
}
function placement(loads,roundRobin){
 const devices=Array(16).fill(0)
 loads.forEach((count,e)=>devices[roundRobin?e%16:Math.floor(e/16)]+=count)
 const mean=devices.reduce((a,b)=>a+b)/16
 return {devices,ratio:Math.max(...devices)/mean}
}
function masks(w,interleaved){
 const values=Array.from({length:2*w},(_,i)=>interleaved?i%2===0:i<w)
 const groups=[values.slice(0,w),values.slice(w)]
 const cycles=groups.reduce((n,g)=>n+new Set(g).size,0)
 return {groups,cycles,use:2/cycles}
}
function supply(p,budget){return Math.min(1,budget/(p+16384/p))}
function ports(plan,A,B){
 const [x,y,z]=plan.parts
 return Math.max(x/A,y/B,z/64)
}
if(typeof module!=='undefined')module.exports={placement,masks,supply,ports,branch,shape,wave,traffic,route}
