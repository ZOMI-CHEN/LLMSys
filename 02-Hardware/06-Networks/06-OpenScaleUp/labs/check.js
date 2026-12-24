// node check.js [--csv]  -- no dependencies. Null tail means no steady state.
'use strict';
const assert=require('node:assert/strict');
const S=require('./engine.js'), m=require('./model.js');
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-6, a+' vs '+b);
assert.deepEqual([m.E,m.K,m.H,m.D,m.shared,m.bf16],[256,16,6144,2176,1,2]);
const csv=process.argv.includes('--csv');
const emit=row=>{if(csv)console.log(row.join(','));};
emit(['experiment','txn_B','max_group','overhead_B','tags','cap_GBps','bw_GBps','end_ns','sat_tags']);
let ncases=0;
for(const s of [64,128,256,512,1024,2048,4096])
for(const h of [0,16,32,64]) for(const q of [1,2,4,8,16])
for(const n of [1,2,4,8,16,24,32,40,44,45,48,49,52,64,80,96,128,192,256,512]){
  const p={...S.remote,s,h,q,n},v=S.read(p,true),a=v.events;
  assert.equal(a.length*v.payload,4096);
  assert.ok(v.q<=n && v.q<=q && v.bw<=v.cap+1e-8);
  close(S.read({...p,q:v.q,n:v.min}).bw,v.cap);
  // Independent check: count complete groups of W packets plus the remainder.
  const M=a.length;
  close(a[M-1].end,v.delay+M*v.step+
    Math.floor((M-1)/v.slots)*Math.max(0,v.rtt-v.slots*v.step));
  emit(['read',s,q,h,n,v.cap,v.bw,a[M-1].end,v.min]); ncases++;
}
const read=(opts={})=>S.read({...S.remote,...opts},true);
close(read().events.at(-1).end,684.32);
close(read({q:4}).events.at(-1).end,668.96);
assert.equal(read().min,45);assert.equal(read({q:4}).min,52);
assert.equal(read({hops:3}).delay,900);
close(read({q:4,n:52,noc:15}).bw,15);
close(read({n:128,hbm:10}).bw,10);
close(read({s:64,h:32}).eta,2/3);
assert.equal(Math.ceil(25*500/256),49);
// Two simultaneous jobs, equal phases. Order D1, D2, R1, R2. Job 2 finishes at t = 4.
assert.equal(S.queue([{phase:1,compute:0},{phase:1,compute:0}],[0,0],0),4);
assert.equal(S.queue([{phase:2,compute:100}],[0],0),4);
emit(['experiment','mode','budget','port_GBps','inject_GBps','hotspot','topology','ep','tokens','ports','cut_GBps','comm_us','compute_us','payload_util_pct','tokens_s','eff_pct','net_p99_us','rho']);
for(const mode of ['strong','weak']) for(const hotspot of [0,1]) for(const budget of ['expand','fixed']){
  const d=S.run({...S.moe,mode,hotspot,budget});
  for(const [k,line] of d.entries()) for(const [j,v] of line.entries()){
    const {P,T,f,first:r}=v;
    assert.equal(m.E%P,0);assert.equal(T%P,0);
    assert.equal(r.total.reduce((a,b)=>a+b),T*m.K);
    let peers=0,cross=0,peak=0;
    for(let i=0;i<P;i++){
      let incoming=0,outgoing=0;
      for(let l=0;l<P;l++){
        const count=r.matrix[i*P+l];
        outgoing+=count;incoming+=r.matrix[l*P+i];
        if(i!==l)peers+=count;
        if((i>>2)!==(l>>2))cross+=count;
      }
      assert.equal(incoming,r.total[i]);assert.equal(outgoing,T/P*m.K);
      peak=Math.max(peak,incoming-r.matrix[i*P+i],outgoing-r.matrix[i*P+i]);
    }
    assert.equal(peak,r.peak);assert.equal(peers,r.remote);assert.equal(cross,r.cross);
    assert.equal(f.ports,[P,2*P,3*P,1.5*P][k]);
    const split=k===1 && budget==='fixed';
    assert.equal(f.cut,[P/2,P,P/2,P/8][k]*S.moe.rate/(split?2:1));
    assert.equal(f.inject,S.moe.rate*(k===1 && !split?2:1));
    assert.equal(f.capacity,f.ports*S.moe.rate/(split?2:1));
    if(split)for(const field of ['comm','compute','util','throughput','efficiency','tail','rho'])
      assert.equal(v[field],d[0][j][field]);
    assert.ok(v.util>0 && v.util<=80 && v.efficiency>0);
    assert.equal(v.tail===null,v.rho>=1);
    if(!j)close(v.efficiency,100);
    if(hotspot)assert.ok(r.total[0]>=T);
    emit(['moe',mode,budget,f.portRate,f.inject,hotspot,k,P,T,f.ports,f.cut,v.comm,v.compute,v.util,v.throughput,v.efficiency,v.tail,v.rho]);
  }
  const a=d[3][2],b=d[2][2];
  if(!hotspot && mode==='strong'){
    assert.deepEqual([a.first.peak,a.first.leaf,a.first.busiest],[556,1829,580]);
    assert.equal(d[0][2].comm.toFixed(2),'166.88');
    assert.equal(d[1][2].comm.toFixed(2),budget==='fixed'?'166.88':'83.94');
    assert.equal(b.comm.toFixed(2),'168.88');assert.equal(a.comm.toFixed(2),'571.45');
    assert.equal(a.tail.toFixed(2),'1750.99');assert.equal(b.tail.toFixed(2),'247.53');
    assert.equal(a.efficiency.toFixed(2),'67.08');
    assert.equal(a.example.need.toFixed(2),'328.96');
  }
  if(!hotspot && mode==='weak')assert.equal(a.tail,null);
  console.error(mode,budget,hotspot,'EP 32, 4:1',a.comm,a.tail);
}
console.error(ncases,'read configurations and 160 MoE points passed');
