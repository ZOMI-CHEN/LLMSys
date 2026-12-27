/* Integer byte accounting and a deterministic, closed-loop service model.
 * Shared by the page, the Node CLI and verify.py. No network or npm packages. */
const KV = (() => {
  const KB=1024, MB=KB**2, GB=KB**3;
  const models={
    dense:{name:'50B Dense',main:16*2*4*256*2,index:0,state:48*64*128*128*4,conv:48*12288*4*2},
    moe:{name:'500B-A40',main:48*(512+64)*2,index:12*128*2,state:0,conv:0},
    full:{name:'48 组索引',main:48*(512+64)*2,index:48*128*2,state:0,conv:0}
  };
  const lengths=[1,4,8,16,32,64,128,256], clients=[1,2,4,8,12,16,24,32];
  const rates=[2,4,6,8,12,16,24,32,48,64,96,128];
  const cap={model:'moe',length:32,tail:0,n:1,share:0,block:16,hbm:64,host:128,ssd:256,mirror:0,buffer:0};
  function capacity(p=cap){
    const m=models[p.model], step=m.main+m.index, fixed=m.state+m.conv;
    const s=p.length*KB+p.tail, blocks=Math.ceil(s/p.block);
    const common=Math.floor(s*p.share/(100*p.block)), saved=(p.n-1)*common*p.block*step;
    const logical=p.n*(s*step+fixed), unique=logical-saved;
    const holes=p.n*(blocks*p.block-s)*step, allocated=unique+holes;
    const replica=p.mirror*allocated, buffer=p.buffer*MB;
    // A single foreground session is pinned first. Other sessions can pause.
    const active=blocks*p.block*step+fixed;
    const device=Math.min(p.hbm*GB,allocated);
    const host=Math.min(p.host*GB-buffer,allocated-device);
    const disk=Math.min(p.ssd*GB,allocated-device-host);
    const pool=allocated-device-host-disk+replica;
    return {logical,unique,holes,allocated,saved,replica,buffer,cluster:allocated+replica+buffer,
      device,host:host+buffer,disk,pool,active,common,
      activeLimit:Math.max(0,Math.floor((p.hbm*GB-common*p.block*step)/((blocks-common)*p.block*step+fixed)))};
  }
  const perf={length:32,n:8,bw:24,base:350,fixed:15,slo:600,lanes:4,tpot:8,think:250};
  const routes=['重算','HBM','host DRAM','NVMe','共享池'];
  function cost(p=perf) {
    const bytes=p.length*KB*(models.moe.main+models.moe.index);
    const x=p.length/32, pre=p.base*(0.8*x+0.2*x*x);
    return {bytes,pre,threshold:pre>p.fixed?bytes/1e6/(pre-p.fixed):Infinity,
      restore:p.fixed+bytes/1e6/p.bw};
  }
  // Each lane executes FIFO. Identical service times imply ordered departures.
  // Clients return after decode and an exponential think time. Times in ms.
  function simulate(p=perf,route=4,count=2048) {
    const {bytes,pre}=cost(p);
    const fixed=[0,0.2,2,5,p.fixed][route];
    const work=route===0?pre:route===1?0:bytes/1e6/[0,0,48,12,p.bw][route];
    const lanes=Array(route===0?p.lanes:1).fill(0);
    let seed=7606;
    function wait() {
      seed=(Math.imul(1664525,seed)+1013904223)>>>0;
      return -p.think*Math.log((seed+0.5)/4294967296);
    }
    const ready=Array.from({length:p.n},wait), times=[];
    let good=0,start=0,end=0,queued=0;
    for(let i=0;i<count+256;i++) {
      let id=0;
      for(let j=1;j<p.n;j++) if(ready[j]<ready[id]) id=j;
      const arrival=ready[id], slot=i%lanes.length, submit=arrival+fixed;
      const begin=Math.max(submit,lanes[slot]);
      lanes[slot]=begin+work;
      const first=lanes[slot]+20, ttft=first-arrival;
      end=first+31*p.tpot;
      ready[id]=end+wait();
      if(i===255) start=end;
      if(i>=256) {
        times.push(ttft);
        queued+=begin-submit;
        if(ttft<=p.slo+1e-8 && p.tpot<=10) good++;
      }
    }
    times.sort((a,b)=>a-b);
    return {p50:times[Math.ceil(count*.5)-1],p99:times[Math.ceil(count*.99)-1],
      meanWait:queued/count,good,goodput:good*1000/(end-start),throughput:count*1000/(end-start)};
  }
  function sweep(p) {
    return clients.map(n=>{
      const q={...p,n}, results=routes.map((_,i)=>simulate(q,i));
      const cells=rates.map(bw=>{
        const r=simulate({...q,bw});
        return {delta:r.goodput-results[0].goodput,faster:r.p50<results[0].p50-1e-8};
      });
      return {n,results,cells};
    });
  }
  return {KB,MB,GB,models,lengths,clients,rates,cap,capacity,perf,routes,cost,simulate,sweep};
})();
if(typeof module!=='undefined'){
  module.exports=KV;
  if(require.main===module) {
    const capacities=Object.keys(KV.models).map(model=>KV.capacity({...KV.cap,model}));
    console.log(JSON.stringify({capacities,cost:KV.cost(),grid:KV.sweep(KV.perf)},null,2));
  }
}
