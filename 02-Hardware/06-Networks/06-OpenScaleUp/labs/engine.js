// The browser and node check.js use the same units: B, ns for reads, µs for MoE.
'use strict';
const Scale = (() => {
  const m = typeof module === 'undefined' ? model : require('./model.js');
  const remote = {s:256, q:1, h:32, n:16, hops:1, base:500, noc:40, hbm:50};
  const moe = {mode:'strong', budget:'expand', ep:32, kind:3, hotspot:0, interval:2000, meta:8, rate:100};
  const sizes=[8,16,32,64,128];
  const names=['单层','双平面','两层 1∶1','两层 4∶1'];
  const samples=2048, warm=256, bank=48, seed=6606;

  // One tag per request. A full group occupies q tags through its last byte.
  function read(p,trace=false) {
    const q=Math.min(p.q,4096/p.s,p.n), slots=Math.floor(p.n/q);
    const payload=q*p.s, wire=payload+p.h, eta=payload/wire;
    const delay=p.base+2*(p.hops-1)*100;
    const caps=[25*eta,p.noc,p.hbm], cap=Math.min(...caps);
    const step=payload/cap, rtt=delay+step, window=slots*payload/rtt;
    const min=q*Math.ceil(rtt/step-1e-12), bw=Math.min(window,cap);
    const events=[];
    if(trace) {
      // Fixed round-trip delay followed by a work-conserving response server.
      let last=0;
      for(let j=0;j<4096/payload;j++){
        const issue=j<slots?0:events[j-slots].end;
        const start=Math.max(issue+delay,last);
        last=start+step;
        events.push({issue,start,end:last});
      }
    }
    return {q,slots,payload,wire,eta,delay,step,rtt,window,cap,min,bw,events,
      bound:window<cap-1e-9?'Tags':['Link','NoC','HBM'][caps.indexOf(cap)]};
  }
  // Each XPU has one port per plane. Four downlinks per leaf, symmetric spines.
  function fabric(P,k,rate,budget='expand') {
    // Fixed SerDes budget splits the available lanes across two ports.
    const portRate=k===1 && budget==='fixed'?rate/2:rate;
    const planes=k===1?2:1, leaves=k>=2?P/4:0, up=k===2?4:k===3?1:0;
    const ports=leaves?leaves*(4+up)+up*leaves:P*planes;
    return {planes,leaves,up,ports,portRate,capacity:ports*portRate,inject:planes*portRate,
            cut:portRate*(leaves?leaves*up/2:P*planes/2),latency:leaves?1.5:0.5};
  }
  function rng(s) {
    return () => {
      s=(Math.imul(s,1664525)+1013904223)>>>0;
      return (s+0.5)/4294967296;
    };
  }
  // Draw K distinct routed experts. With probability hotspot, force expert 0 first.
  // Count branch copies before aggregating by peer. Combine transposes the matrix.
  function route(P,T,hotspot,rand,detail=false) {
    const sent=new Uint32Array(P),recv=new Uint32Array(P),total=new Uint32Array(P);
    const out=new Uint32Array(P/4),inc=new Uint32Array(P/4);
    const mark=new Uint32Array(m.E), matrix=detail?new Uint32Array(P*P):null;
    let remote=0,cross=0;
    for(let i=0;i<T;i++){
      const a=Math.floor(i*P/T),hot=rand()<hotspot;
      for(let j=0;j<m.K;j++){
        let e;
        do {e=hot && j===0 ? 0 : Math.floor(rand()*m.E);} while(mark[e]===i+1);
        mark[e]=i+1;
        const b=Math.floor(e*P/m.E);
        total[b]++;
        if(detail) matrix[a*P+b]++;
        if(b===a) continue;
        remote++;sent[a]++;recv[b]++;
        if((a>>2)!==(b>>2)){out[a>>2]++;inc[b>>2]++;cross++;}
      }
    }
    return {P,T,remote,cross,peak:Math.max(...sent,...recv),leaf:Math.max(...out,...inc),
            busiest:Math.max(...total),matrix,total:detail?total:null};
  }
  // Fluid resource bound per phase, with hot receivers and directed cuts.
  function service(r,f,p) {
    const bytes=m.H*m.bf16+p.meta;
    const port=r.peak*bytes/(800*f.inject);
    const trunk=f.up?r.leaf*bytes/(800*f.up*f.portRate):0;
    const phase=f.latency+Math.max(port,trunk);
    const compute=6*m.H*m.D*(r.busiest+m.shared*r.T/r.P)/2e8;
    return {port,trunk,phase,compute,layer:2*phase+compute,remote:r.remote,
      load:r.busiest/(m.K*r.T/r.P),need:r.leaf*f.inject/r.peak};
  }
  // Network FCFS visits D and R share a server. Compute is a second FCFS server.
  // Both external arrivals and compute completions are monotone streams.
  function queue(jobs,arrivals,discard) {
    const ready=[],waitAndDispatch=[],latencies=[];
    let a=0,b=0,link=0,core=0;
    while(b<jobs.length) {
      if(a<jobs.length && (b>=ready.length || arrivals[a]<ready[b])) {
        link=Math.max(link,arrivals[a])+jobs[a].phase;
        waitAndDispatch.push(link-arrivals[a]);
        core=Math.max(core,link)+jobs[a].compute;
        ready.push(core);a++;
      } else {
        link=Math.max(link,ready[b])+jobs[b].phase;
        if(b>=discard) latencies.push(waitAndDispatch[b]+(link-ready[b]));
        b++;
      }
    }
    latencies.sort((x,y)=>x-y);
    return latencies[Math.ceil(.99*latencies.length)-1];
  }
  const cache=new Map();
  function routes(P,T,h) {
    const key=[P,T,h].join('/');
    if(!cache.has(key)) {
      const rand=rng(seed+P);
      cache.set(key,Array.from({length:bank},(_,i)=>route(P,T,h,rand,i===0)));
    }
    return cache.get(key);
  }
  function run(p) {
    const data=names.map(()=>[]);
    const rand=rng(seed),pick=rng(seed+1);
    let t=0;
    const at=Array.from({length:samples+warm},()=>t-=Math.log(rand())*p.interval);
    const ids=at.map(()=>Math.floor(pick()*bank));
    sizes.forEach(P=>{
      const T=p.mode==='strong'?1024:128*P, rs=routes(P,T,p.hotspot);
      data.forEach((line,k)=>{
        const f=fabric(P,k,p.rate,p.budget), jobs=rs.map(r=>service(r,f,p));
        const avg=key=>jobs.reduce((s,v)=>s+v[key],0)/bank;
        const comm=2*avg('phase'), compute=avg('compute'), layer=comm+compute;
        const util=200*avg('remote')*m.H*m.bf16/(P*f.inject*1000*comm);
        const throughput=T*1e6/layer, rho=Math.max(comm,compute)/p.interval;
        const tail=rho>=1?null:queue(ids.map(i=>jobs[i]),at,warm);
        const efficiency=line.length?100*throughput/line[0].throughput*8/P:100;
        line.push({P,T,f,comm,compute,layer,util,throughput,efficiency,tail,rho,
          need:avg('need'),load:avg('load'),vol:2*avg('remote')*m.H*m.bf16/P/2**20,
          first:rs[0],example:jobs[0],port:avg('port'),trunk:avg('trunk')});
      });
    });
    return data;
  }
  return {remote,moe,names,sizes,read,fabric,route,service,run,queue,rng,samples,warm,bank,seed};
})();
if(typeof module!=='undefined') module.exports=Scale;
