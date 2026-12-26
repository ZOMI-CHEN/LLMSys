'use strict';
// One rank per node for traffic. The failure experiment counts all four GPUs/node.
const fabric = (() => {
  const defaults={n:8,k:2,stride:3,pattern:1,hot:75,setup:5,q:200,tokens:32768,compute:640};
  const sizes=[8,16,32,64];
  // Traffic is circulant. Even ranks send to odd ranks and vice versa.
  function run(p,spec){
    const {n,k,stride,pattern,hot,setup,q,tokens,compute}=p;
    const a=pattern===0?1:hot/100;
    const gb=tokens*spec.hidden_size*2/1e9*(pattern===0?2*(n-1)/n:spec.ffn.top_k/n);
    const cap=spec.ffn.routed_experts/(n*spec.ffn.top_k);
    const peak=pattern===0?1:Math.min(a+(1-a)*2/n,cap);
    const row=Array.from({length:n},(_,j)=>j%2 ? (j===stride?peak:(1-peak)/(n/2-1)) : 0);
    const ideal=compute/n;
    const paths=[0,stride,stride<=k?stride:1].map((offset,i)=>{
      const hit=row[offset], packet=Math.min(q,i?200:400);
      // Equal send and receive loads. Unmatched traffic must fit the EPS cut.
      const bw=Math.min(packet+(i?200:0),hit===1?Infinity:packet/(1-hit));
      const direct=Math.min(200,bw*hit);
      const wire=gb*8000/bw,ms=wire+(i?setup:0);
      return {offset,hit,bw,direct,packet:bw-direct,cut:bw*n/2,wire,ms,eff:100*ideal/(ideal+ms)};
    });
    return {row,gb,paths};
  }
  // A cluster of live vertices can close its two ends via local loopback.
  // Consecutive live vertices can be joined iff their ring distance is <= k.
  function recover(n,k,failed){
    const bad=new Set(failed),live=Array.from({length:n},(_,i)=>i).filter(i=>!bad.has(i));
    if(!live.length)return {best:[],links:[],gpu:[0,0,0]};
    const links=[],groups=[[]];
    for(const i of live){
      const g=groups.at(-1);
      if(g.length && i-g.at(-1)>k)groups.push([]);
      else if(g.length)links.push([g.at(-1),i]);
      groups.at(-1).push(i);
    }
    if(live.length>1 && live[0]+n-live.at(-1)<=k){
      links.push([live.at(-1),live[0]]);
      if(groups.length>1)groups[0]=groups.pop().concat(groups[0]);
    }
    const best=groups.reduce((a,b)=>a.length>=b.length?a:b);
    return {links,best,gpu:[live.length*4,live.length*4,best.length*4]};
  }
  // Common random failure permutations for every k. Each point fixes the failure count.
  function faults(n,k,trials=512){
    let seed=610;
    const avg=Array(n/2+1).fill(0);
    for(let r=0;r<trials;r++){
      const ids=Array.from({length:n},(_,i)=>i);
      for(let i=n-1;i>0;i--){
        seed=(Math.imul(1664525,seed)+1013904223)>>>0;
        const j=Math.floor((seed/4294967296)*(i+1));
        [ids[i],ids[j]]=[ids[j],ids[i]];
      }
      avg.forEach((_,d)=>avg[d]+=recover(n,k,ids.slice(0,d)).gpu[2]/trials);
    }
    return avg.map((v,d)=>[100*d/n,4*(n-d),4*(n-d),v]);
  }
  function sweep(p,spec){
    const scan=(xs,key,metric)=>xs.map(x=>[x,...run({...p,pattern:key==='hot'?1:p.pattern,[key]:x},spec).paths.map(y=>y[metric])]);
    return {cut:scan([0,10,20,30,40,50,60,70,80,90,100],'hot','cut'),
      time:scan([0,5,10,15,20,25,30,35,40],'setup','ms'),
      scale:scan(sizes,'n','eff'),fault:faults(p.n,p.k)};
  }
  return {run,recover,faults,sweep,defaults,sizes};
})();
if(typeof module!=='undefined')module.exports=fabric;
