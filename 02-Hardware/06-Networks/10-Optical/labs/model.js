'use strict';
// Rates are decimal. All volumes are per sender, one direction, one dispatch phase.
const optics = (() => {
  const powerDefaults = {ports:128, rate:0.8, edge:160, budget:800, dsp:15, lpo:10, npo:8, cpo:5,
    base:500, laser:64, cooling:10, focus:0};
  const names = ['DSP','LPO','NPO','CPO'];
  function power(p) {
    const capacity = p.ports * p.rate;
    return names.map(name => {
      const energy = p[name.toLowerCase()];
      const io = capacity * energy;
      const heat = (p.base + p.laser + io) * p.cooling / 100;
      const maxPorts = Math.min(256, Math.floor((p.budget + 1e-9) / (p.rate * energy)));
      return {name, energy, capacity, density:capacity/p.edge, io, heat, total:p.base+p.laser+io+heat,
        maxPorts, usable:maxPorts*p.rate, margin:p.budget-io};
    });
  }

  const defaults = {phase:2, layout:0, tokens:4096, rounds:1, hot:16, mode:0, setup:10, cut:800};
  // A cyclic permutation across two groups of four. Replies use the inverse map.
  function pair(i,s) {return i<4 ? 4+(i+s)%4 : (i-s+4)%4;}
  // Select the same expert IDs under both placements. A cyclic shift of the
  // within-block indices changes individual experts but not the traffic counts.
  function choices(p,spec,i,rotation=0,shift=0){
    const block=spec.ffn.routed_experts/8, main=pair(i,p.phase);
    const group=i<4?4:0;
    return Array.from({length:spec.ffn.top_k},(_,t)=>{
      const delta=t<p.hot?0:1+(t-p.hot+rotation)%3;
      const bucket=group+(main+delta)%4;
      const expert=bucket*block+(t+shift)%block;
      const rank=p.layout===1?group+expert%4:bucket;
      return {expert,rank};
    });
  }
  function matrix(p,spec){
    const bytes=spec.hidden_size*(p.mode===2?1:2)*p.tokens*p.rounds;
    return Array.from({length:8},(_,i)=>{
      const counts=Array(8).fill(0);
      // Expected copies per token over the three rotations of spare slots.
      for(let r=0;r<3;r++){
        const ranks=choices(p,spec,i,r).map(x=>x.rank);
        for(const j of p.mode===1?new Set(ranks):ranks)counts[j]++;
      }
      return counts.map(c=>c*bytes/3);
    });
  }
  const delay = (gb,bw,setup=0) => setup + gb*8000/bw;
  function critical(eps,hybrid,setup) {
    return hybrid>eps ? setup/(8000*(1/eps-1/hybrid)) : null;
  }
  function network(p, spec) {
    const demand=matrix(p,spec);
    const total=demand[0].reduce((a,b)=>a+b,0);
    const gb=total/1e9;
    const eps=Math.min(400,p.cut/4), q=Math.min(200,p.cut/4);
    function route(s) {
      const match=s<0?0:demand[0][pair(0,s)]/total;
      const bw=s<0?eps:Math.min(200+q,match===1?Infinity:q/(1-match));
      const setup=s>0?p.setup:0;
      const direct=Math.min(match*bw,200);
      return {match,bw,setup,direct,packet:bw-direct,ms:delay(gb,bw,setup)};
    }
    const paths=[route(-1),route(0),route(p.phase)];
    const [base,fixed,hybrid]=paths;
    const threshold=critical(eps,hybrid.bw,hybrid.setup);
    const bestStatic=Math.max(base.bw,fixed.bw);
    const both=critical(bestStatic,hybrid.bw,hybrid.setup);
    const gain=(n,t)=>{
      const volume=gb*n/p.rounds;
      return delay(volume,eps)/delay(volume,hybrid.bw,p.phase===0?0:t);
    };
    return {example:choices(p,spec,0),demand,gb,paths,threshold,both,gain};
  }
  return {powerDefaults,names,power,defaults,pair,choices,matrix,delay,critical,network};
})();
if(typeof module!=='undefined') module.exports=optics;
