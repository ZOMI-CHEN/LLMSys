'use strict';
// Decimal GB and GB/s. The two experiments share the same ideal payload sizes.
const bytes = {BF16:2, FP8:1, INT4:0.5};
const sizes=[128,256,512,1024,2048,4096,8192,16384];
const methods=['shared','cache','gds','plain','p2p'];
const policies=['full','ep','hot','off'];
// One DGX contains two disjoint four-GPU replicas. An operation either
// starts n nodes or expands from n live nodes by k fresh nodes.
function distribution(p,method,expand=false){
  const w=models[p.model].total*bytes[p.dtype]/1e9;
  const n=p.cards/8, k=expand?Math.ceil(n*p.growth/100):n;
  const warm=method==='cache', peer=method==='p2p'||method==='plain';
  const sf=warm?0:peer?(expand?0:w):2*k*w;
  const so=peer?(expand?k:k-1)*w:0, su=warm||peer?k*w:0;
  const rounds=peer?Math.ceil(Math.log2(expand?1+k/n:k)):0;
  const ts=sf/Math.min(p.storage,(peer?1:k)*p.dpu);
  // Expansion uses local senders within each existing domain. During
  // bootstrap, core transfers contend in parallel with endpoint traffic.
  const plan=peer&&!expand?coreTraffic(w,method==='p2p',n):null;
  const endpoint=w/(p.out*(1-p.busy/100));
  const crossGB=plan?plan.gb:0;
  const extra=plan?plan.rounds.reduce((sum,r)=>
    sum+Math.max(0,r.cross*w/p.core-endpoint),0):0;
  const to=rounds*endpoint+extra, tu=su/k/p.up;
  // For staged reads, 8 equal chunks, each scheduled on two independent engines.
  const io=warm?w/p.local:0;
  const dma=warm?w/p.copy:method==='shared'?2*w/p.copy:0;
  const t=Math.max(ts,io,dma)+(Math.min(ts+io,dma))/8+to+tu;
  return {crossGB,extra,sf,so,su,ts,to,tu,io,dma,t,k,w,rounds,ok:w/4<=p.hbm-10};
}
// Deterministic sampling without replacement. Reject repeated IDs within each token.
function generator(seed) {
  return ()=>{
    let z=seed=(seed+0x6d2b79f5)>>>0;
    z=Math.imul(z^(z>>>15),z|1);
    z^=z+Math.imul(z^(z>>>7),z|61);
    return ((z^(z>>>14))>>>0)/4294967296;
  };
}
function routes(mode,batch) {
  const {E,k}=models.moe, cumulative=[];
  let sum=0;
  for(let e=0;e<E;e++) cumulative.push(sum+=mode==='zipf'?1/(e+1):1);
  return Array.from({length:64},(_,t)=>Array.from({length:batch},(_,r)=>{
    const rng=generator(7501+Math.imul(t+1,0x9e3779b9)+Math.imul(r+1,0x85ebca6b));
    for(let i=0;i<4;i++) rng();
    const chosen=new Set();
    while(chosen.size<k) {
      const u=rng()*sum;
      let lo=0,hi=E-1;
      while(lo<hi) {
        const mid=(lo+hi)>>1;
        if(u<cumulative[mid]) hi=mid; else lo=mid+1;
      }
      chosen.add(lo);
    }
    return [...chosen];
  }));
}
// Each step has a synchronized dispatch and combine. A remote assignment
// bypasses NVSwitch in this direct NIC model. Count each direction once.
function placement(p,policy){
  const P=8*p.nodes, E=models.moe.E;
  const map=Array.from({length:P},()=>new Uint8Array(E));
  for(let e=0;e<E;e++){
    const owner=e%P;
    map[owner][e]=policy==='off'&&e>=p.keep?3:1;
    if(policy==='full'||(policy==='hot'&&e<p.hot))
      for(let r=e%8;r<P;r+=8) if(r!==owner)map[r][e]=2;
  }
  return map;
}
function expert(p,policy,steps){
  const m=models.moe,P=8*p.nodes,L=m.layers,u=m.expert*bytes[p.dtype]/1e9;
  const map=placement(p,policy);
  const slots=map.map(row=>row.filter(v=>v===1||v===2).length);
  const peak=Math.max(...slots)*L*u;
  const capacity=p.hbm-10-(m.total-m.expert*L*m.E)*bytes[p.dtype]/8e9;
  const stored=slots.reduce((x,y)=>x+y)*L*u;
  const z={sf:0,so:0,su:0,ts:0,to:0,tu:0,local:0,tl:0,compute:0,self:0,away:0,near:0,miss:0};
  const a=6144*2/1e9, remote=p.source==='remote';
  const latency=[];
  let working=0,largest=0;
  for(const row of steps){
    const distinct=new Set();
    const count=new Uint32Array(P),miss=new Set();
    // Separate send/receive counters for both networks, in dispatch order.
    const links=Array.from({length:4},()=>new Uint32Array(P));
    row.forEach((ids,j)=>{
      const src=j%P, node=Math.floor(src/8);
      for(const e of ids){
        const local=node*8+e%8;
        const dst=map[local][e]?local:e%P;
        if(map[dst][e]===3)miss.add(e);
        count[dst]++;distinct.add(e);
        if(dst===src){z.self++;continue;}
        const cross=Math.floor(dst/8)!==node, i=cross?0:2;
        links[i][src]++;links[i+1][dst]++;
        if(cross)z.away++;else z.near++;
      }
    });
    const jobs=new Uint32Array(p.nodes);
    miss.forEach(e=>jobs[Math.floor((e%P)/8)]++);
    z.miss+=miss.size;
    const slowest=Math.max(...jobs)*u;
    const fetch=remote?Math.max(slowest/p.dpu,miss.size*u/p.storage):slowest/p.link;
    const net=2*a*Math.max(...links[0],...links[1])/p.out;
    const fabric=2*a*Math.max(...links[2],...links[3])/p.up;
    const busiest=Math.max(...count), compute=busiest*p.us/1e6;
    z[remote?'ts':'tl']+=fetch;
    z.to+=net;z.tu+=fabric;z.compute+=compute;
    // The same layer sample is extrapolated over L layers within this step.
    working+=distinct.size;
    largest+=busiest;
    latency.push(p.base+1000*L*(fetch+net+fabric+compute));
  }
  for(const k of Object.keys(z))z[k]*=L/steps.length;
  z.so=z.away*2*a; z.su=z.near*2*a;
  z[remote?'sf':'local']=z.miss*u;
  for(const k of ['ts','to','tu','tl','compute'])z[k]*=1000;
  z.t=p.base+z.compute+z.ts+z.to+z.tu+z.tl;
  const batch=steps[0].length, ok=peak<=capacity;
  const active=working/steps.length;
  const skew=largest/steps.length/(batch*m.k/P);
  const passed=latency.filter(ms=>ms<=p.goal).length;
  const goodput=ok?1000*batch*passed/latency.reduce((a,b)=>a+b,0):0;
  return {...z,map,stored,peak,capacity,ok,util:100*stored/(P*capacity),
          active,workingGB:active*L*u,skew,passed,goodput,latency};
}

// Up to 8 domains of 256 nodes. Each mask denotes one dimension of the
// binomial tree. Use 111, 010, 100 as an independent basis for the
// three domain bits: the seed sends from G1 to G8 in the first cross step.
function coreTraffic(w,domainsFirst,n=2048){
  const depth=Math.log2(n);
  const low=Array.from({length:Math.min(8,depth)},(_,i)=>i);
  const high=[8,9,10].slice(0,Math.max(0,depth-8));
  const order=domainsFirst?high.concat(low):low.concat(high);
  const ready=[0], rounds=[];
  for(const bit of order){
    const senders=ready.length;
    let cross=0;
    for(let j=0;j<senders;j++){
      const src=ready[j], dst=src^(bit===8?(n-256):1<<bit);
      if((src>>8)!==(dst>>8))cross++;
      ready.push(dst);
    }
    rounds.push({cross,local:senders-cross});
  }
  const copies=rounds.reduce((n,r)=>n+r.cross,0);
  return {rounds,copies,gb:w*copies,unique:new Set(ready).size};
}
