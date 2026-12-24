'use strict';
// Bytes, seconds and directed payload bytes/s throughout.
const Mi = 2 ** 20, GBps = 1e9;
const sizes = [16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,100000,131072,262144,524288];
const fabrics = ['Clos','Rail-Optimized','Rail-Only'];
const traffic = ['Dense · DP Ring','MoE · Dispatch','P/D · Dense','P/D · MoE DSA'];
const topology = ['自动选层','单层','两层','三层'];
const base = {n:16384,k:64,rate:400,r:1,t:0,eff:90};
const mix = {work:0,fab:1,r:2,inj:100,skew:0,rotate:0,local:150,len:32768,burst:1};
function build({k,n,rate,r,t,eff}) {
  // Whole uplinks, no fractional ports. Wire all aggregation/core positions
  // required by an active pod, even when its last leaf is partially filled.
  const u=Math.floor(k/(r+1)), d=r*u, a=k/2, limits=[0,k,k*d,k*a*d];
  const tier=t || (n<=k?1:n<=k*d?2:3), max=limits[tier];
  if(n>max) return {max,tier,ok:false};
  const leaf=tier===1?1:Math.ceil(n/d), pods=tier===3?Math.ceil(leaf/a):1;
  const spine=tier===1?0:pods*u, core=tier===3?a*u:0;
  const ls=tier===1?0:leaf*u, sc=tier===3?spine*a:0;
  const links=n+ls+sc, switches=leaf+spine+core;
  // Ordered endpoint pairs in each complete block and the partial tail.
  const pairs=m=>Math.floor(n/m)*m*(m-1)+(n%m)*((n%m)-1);
  const all=n*(n-1), same=tier===1?all:pairs(d), inside=tier===3?pairs(a*d):all;
  const avg=(same+3*(inside-same)+5*(all-inside))/all;
  return {ok:true,max,tier,u,d,leaf,pods,spine,core,ls,sc,switches,links,
    used:n+2*(ls+sc),avg,worst:inside<all?5:same<all?3:1,
    wire:rate/8, payload:rate/8*eff/100, remote:rate/8*eff/100/r};
}
function kvBytes(work,len){
  if(work===2) return 16*2*4*256*2*len + 48*64*128*128*4 + 48*12288*4*2;
  return (48*576+12*128)*2*len;
}
// Endpoint i = 4 * node + rail. Only the inter-node portion enters D.
function demands({work,skew,rotate,len,burst}){
  const D=Array.from({length:16},()=>Array(16).fill(0));
  for(let i=0;i<16;i++){
    const node=i>>2, rail=i%4;
    if(work===0) D[i][(i+4)%16]=48*Mi*1.5;
    else if(work===1){
      const volume=256*16*6144*2/4; // one of four destination domains
      for(let j=0;j<16;j++) if((j>>2)!==node)
        D[i][j]=volume*((1-skew/100)/4+(j%4===0?skew/100:0));
    } else if(node<2){
      const bytes=burst*kvBytes(work,len)/4;
      D[i][i+8]=bytes*(1-rotate/100);
      D[i][(node+2)*4+(rail+1)%4]=bytes*rotate/100;
    }
  }
  return D;
}
function simulate(cfg,D=demands(cfg)){
  const {fab,r,local,inj}=cfg, c=45*GBps, u=fab===2?0:4/r;
  const groups={tx:16,rx:16,up:4*u,down:4*u,send:16,recv:16};
  const edges={};
  for(const [key,n] of Object.entries(groups)){
    const cap=key==='send'||key==='recv'?local*GBps:key==='tx'?c*inj/100:c;
    edges[key]=Array.from({length:n},()=>({bytes:0,cap}));
  }
  const leaf=i=>fab?i%4:i>>2;
  let volume=0, upper=0, cross=0, example;
  for(let i=0;i<16;i++) for(let j=0;j<16;j++){
    const b=D[i][j]; if(!b) continue;
    const dest=fab===2?4*(j>>2)+i%4:j;
    const a=leaf(i),z=leaf(dest);
    volume+=b;
    if(i%4!==j%4) cross+=b;
    edges.tx[i].bytes+=b;
    edges.rx[dest].bytes+=b;
    if(a!==z){
      upper+=b;
      for(let s=0;s<u;s++){
        edges.up[a*u+s].bytes+=b/u; edges.down[z*u+s].bytes+=b/u;
      }
    }
    if(dest!==j){
      edges.send[dest].bytes+=b; edges.recv[j].bytes+=b;
    }
    if(!example || (i%4!==j%4 && !example.cross)){
      const path=['G'+i,'N'+i,'L'+a];
      if(a!==z) path.push('S0','L'+z);
      path.push('N'+dest,'G'+dest);
      if(dest!==j) path.push('Scale-Up','G'+j);
      example={path,cross:i%4!==j%4,i,j,b,split:a===z?1:u};
    }
  }
  let wan=0, relay=0, hot='',hotLocal='';
  for(const [key,list] of Object.entries(edges)) list.forEach(({bytes,cap},i)=>{
    const sec=bytes/cap;
    if(['send','recv'].includes(key)){
      if(sec>relay){relay=sec;hotLocal=key+i;}
    } else if(sec>wan){wan=sec;hot=key+i;}
  });
  const time=wan+relay;
  const txMax=Math.max(...edges.tx.map(e=>e.bytes));
  // Injection fraction at which the first other WAN resource saturates.
  const other=Math.max(...['rx','up','down'].flatMap(k=>edges[k].map(e=>e.bytes/e.cap)));
  const knee=100*txMax/(c*other);
  return {D,edges,volume,upper,cross,hot,hotLocal,example,wan,relay,time,
    bound:Math.max(wan,relay),bw:volume/time/GBps,knee,
    switches:4+u,links:16+4*u,ports:16+8*u,u};
}
// Two synchronized P/D queues, one request per source node per wave.
// The network serializes waves, compute has reserved parallel slots.
function service(cfg,time){
  const {burst}=cfg, step=time/burst;
  const pre=0.040, decode=0.010, slo=0.080, period=0.100;
  const finish=Array.from({length:burst},(_,i)=>pre+(i+1)*step+decode);
  return {finish,good:2*finish.filter(t=>t<=slo).length,stable:time<=period,period};
}
if(typeof module!=='undefined') module.exports={build,simulate,demands,kvBytes,service,base,mix,sizes};
