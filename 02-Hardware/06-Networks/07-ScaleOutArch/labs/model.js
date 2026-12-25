'use strict';
// Bytes, seconds and directed payload bytes/s throughout.
const Mi = 2 ** 20, GBps = 1e9;
const sizes = [16,32,64,128,256,512,1024,2048,4096,8192,16384,32768,65536,100000,131072,262144,524288];
const fabrics = ['Clos','Rail-Optimized','Rail-Only'];
const traffic = ['Dense · DP Ring','MoE · Dispatch','P/D · Dense','P/D · MoE DSA'];
const topology = ['Clos · 自动选层','Star · 单层','Leaf-Spine · 两层','Fat-Tree · 三层','Mesh','Torus','Dragonfly'];
const base = {n:16384,k:64,rate:400,r:1,t:0,eff:90,dim:3,group:16,chipRate:200,groupRate:400};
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
// Uniform graph metric: physical full-duplex links on the shortest path.
// A balanced cut counts one directed channel of each crossing link.
function closCut(b,n){
  if(b.tier===1)return n/2;
  // With fixed leaf labels all spine positions have identical subproblems.
  // For one position, each pod has <=a leaves and redundant uplinks to a
  // interchangeable cores. Assign its cores, then its aggregators, alike.
  // Thus only the minority leaf count and the last leaf's side matter.
  let best=n/2;
  const missing=b.leaf*b.d-n;
  for(let m=1;m<=Math.floor(b.leaf/2);m++){
    const diff=m*b.d-n/2;
    best=Math.min(best,m*b.u+Math.min(Math.abs(diff),Math.abs(diff-missing)));
  }
  return best;
}
function meshShape(n,dim){
  if(n===100000)return dim===2?[400,250]:[50,50,40];
  const bits=Math.log2(n);
  return Array.from({length:dim},(_,i)=>2**Math.floor((bits+dim-1-i)/dim));
}
const distanceCache=new Map();
function dragonDistance(a,g){
  const key=a+':'+g;
  if(distanceCache.has(key))return distanceCache.get(key);
  const p=a/2,n=a*g*p, adj=Array.from({length:a*g},()=>[]);
  const connect=(i,j)=>{adj[i].push(j);adj[j].push(i);};
  for(let i=0;i<g;i++){
    for(let r=0;r<a;r++)for(let t=0;t<r;t++)connect(i*a+r,i*a+t);
    // Assign the other groups, in cyclic order, round-robin to the routers.
    for(let j=i+1;j<g;j++)connect(i*a+(j-i-1)%a,j*a+(g+i-j-1)%a);
  }
  // Any pair is at most three router links apart. By rotational symmetry
  // sample every router in group zero. Deduplicate 2-hop alternatives.
  let sum=0,diameter=0;
  for(let src=0;src<a;src++){
    const near=new Set([src,...adj[src]]);
    for(const v of adj[src])for(const w of adj[v])near.add(w);
    const one=adj[src].length,two=near.size-1-one,three=a*g-near.size;
    sum+=p*(one+2*two+3*three);
    diameter=Math.max(diameter,three?3:two?2:1);
  }
  const result={avgLinks:2+sum/(a*(n-1)),diameter:2+diameter};
  distanceCache.set(key,result);
  return result;
}
function physical(config){
  const cfg={...base,...config};
  const {n,t,rate,chipRate,groupRate,dim,group:a,k}=cfg;
  if(!sizes.includes(n))throw RangeError('Unsupported endpoint count');
  let v;
  if(t<=3){
    const b=build(cfg);
    if(!b.ok)return {...b,reason:b.tier+' 层最多接入 '+b.max+' 个端点'};
    v={...b,devices:b.switches,ports:b.used,cut:closCut(b,n),speed:rate,
      avgLinks:b.avg+1,diameter:b.worst+1,radix:k,kind:'交换机'};
  }else if(t===4||t===5){
    const torus=t===5, shape=meshShape(n,dim);
    if(torus&&shape.at(-1)<4)return {ok:false,reason:'环面每维至少 4 个端点'};
    let links=0,total=0,diameter=0;
    for(const side of shape){
      links+=torus?n:n-n/side;
      total+=torus?side/4:(side*side-1)/(3*side);
      diameter+=torus?side/2:side-1;
    }
    v={ok:true,tier:t,shape,links,ports:2*links,devices:n,radix:2*dim,kind:'计算芯片',
      avgLinks:total*n/(n-1),diameter,cut:(torus?2:1)*n/shape[0],speed:chipRate};
  }else{
    const p=a/2,h=p,g=n/(a*p), maxGroups=a*h; // even group counts only
    if(g<2||g%2||g>maxGroups)return {ok:false,reason:'本配置要求 2 至 '+maxGroups+' 个完整偶数组，每组 '+a*p+' 个端点'};
    const devices=g*a, local=devices*(a-1)/2,global=g*(g-1)/2;
    // One cable per group pair. h<=a/2 and h<=p guarantee the balanced
    // whole-group cut is optimal. See README for the rounding argument.
    v={ok:true,tier:t,a,p,h,g,devices,local,global,radix:p+a-1+h,kind:'路由器',
      links:n+local+global,ports:n+2*(local+global),cut:g*g/4,speed:groupRate,...dragonDistance(a,g)};
  }
  return {...v,portsPer:v.ports/n,linksPer:v.links/n,cutTb:v.cut*v.speed/1000};
}

function stateParts(work,len){
  return work===2 ? {'GQA':16*2*4*256*2*len, 'GDN 递归':48*64*128*128*4, '卷积':48*12288*4*2}
                 : {'DSA 主缓存':48*576*2*len,'Indexer':12*128*2*len};
}
function kvBytes(work,len){
  return Object.values(stateParts(work,len)).reduce((a,b)=>a+b,0);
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
// Strong scaling at fixed batch. Both rates use 1,024 GPUs at 45 GB/s as baseline.
function training(n,rate){
  const p=n/4, compute=2048/n, bytes=2*(p-1)/p*50416609280*2/4;
  const step=compute+Math.max(0,bytes/(rate*1e9)-.8*compute);
  return {step,efficiency:compute/step};
}
if(typeof module!=='undefined') module.exports={physical,topology,training,build,simulate,demands,kvBytes,service,base,mix,sizes};
