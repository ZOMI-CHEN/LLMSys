"use strict";
// Node.js 18+. Cross-check closed forms with step-by-step accumulation.
const assert = require("node:assert/strict");
const {indexCost,recovery} = require("./model.js");
const p={n:1e7, d:1024, type:"FP32", replicas:1, ram:64, hit:90, latency:100, iops:1e5, visits:20};
const v=indexCost(p);
assert.deepEqual([v.raw,v.logical,v.pages,v.reads,v.qps],[40.96,44.2,2,4,25000]);
assert.ok(Math.abs(v.mean-10.09)<1e-9);
assert.equal(indexCost({...p,type:"FP16"}).qps,50000);
for(const n of [1e6,1e7,1e8,1e9]) for(const d of [768,1024,1536])
for(const [type,b] of Object.entries({FP32:4,FP16:2,INT8:1}))
for(const hit of [0,90,99,100]) for(const replicas of [1,2,3]) {
  const x=indexCost({...p,n,d,type,hit,replicas});
  assert.ok(Math.abs(x.total-(d*b+324)*n*replicas/1e9)<1e-8);
  assert.equal(x.pages, d*b+260>4096?2:1);
  assert.equal(x.qps===Infinity,hit===100);
  assert.ok(Math.abs(x.mean-(0.1*hit+100*(100-hit))/100)<1e-9);
}
const task={fault:73,interval:10,snapshot:1000,event:4,lag:0,load:20,replay:2,step:200};
assert.deepEqual(recovery(task).map(x=>[x.redo,x.time,x.kb]),[[73,14600,0],[3,620,7000],[0,26,7292]]);
for(const interval of [5,10,20,50]) for(let lag=0;lag<=10;lag++) {
  let checkpoint=0, written=0;
  for(let fault=0;fault<=100;fault++) {
    if(fault && fault%interval===0){checkpoint=fault; written+=task.snapshot;}
    const rows=recovery({...task,fault,interval,lag});
    const replayed=Array.from({length:fault},(_,i)=>i+1)
      .filter(i=>i>checkpoint && i<=fault-lag).length;
    assert.deepEqual(rows.map(r=>r.redo),[fault,fault-checkpoint,fault-checkpoint-replayed]);
    assert.deepEqual(rows.map(r=>r.kb),[0,written,written+fault*task.event]);
    for(const r of rows) assert.equal(r.time,r.redo*200+r.applied*2+(r.base?20:0));
  }
}
console.log("432 index configurations and 4444 recovery cases passed");
const {traffic,wave}=require("./model.js");
const load={...p, agents:10000,rate:.2,lookups:2,reuse:80,payload:64,origin:200,burst:16,slo:50};
const sims=[0,1,2].map(i=>traffic(load,i));
assert.deepEqual(sims.map(r=>+r.sourceMB.toFixed(2)),[256,133.12,51.2]);
assert.deepEqual(sims.map(r=>+r.p99.toFixed(2)),[573.30,7.54,4.34]);
assert.deepEqual(sims.map(r=>r.passed),[174,4096,4096]);
for(const agents of [1,100,10000]) {
  const r=traffic({...load,agents},0);
  assert.equal(r.queries,0.4*agents);
  assert.equal(r.logMB,agents*0.0008);
  assert.equal(r.networkMB,r.sourceMB);
}
for(const i of [0,1,2]) {
  assert.equal(traffic({...load,reuse:0},i).misses,8192);
  assert.ok(traffic(load,i).good<=traffic(load,i).throughput);
}
const gpu={jobs:64,hbm:4,kv:256,bw:32,wait:500,rebuild:90,deadline:2000};
assert.deepEqual([0,1,2].map(i=>wave(gpu,i).elapsed),[2750,1074,2300]);
assert.deepEqual([0,1,2].map(i=>wave({...gpu,jobs:1},i).elapsed),[550,558,640]);
for(const updates of [0,100,250,500,750,1000,1200]){
  const x={...load,updates,origin:150};
  const a=traffic(x,1);
  assert.equal(a.readIOPS+8*updates,load.iops);
  assert.ok(Math.abs(a.readMB+updates*32768/1e6-x.origin)<1e-9);
  assert.equal(a.misses,sims[1].misses);
  assert.equal(indexCost(x).qps,a.readIOPS/4);
  if(updates===0 || updates===1000)
    assert.deepEqual([+a.p99.toFixed(2),a.passed],updates?[287.97,1115]:[10.53,4096]);
  assert.ok(traffic({...x,origin:50,iops:20000},0).readMB>0);
}
assert.throws(()=>traffic({...load,updates:2500,iops:20000},0), RangeError);
const remote={...gpu,remoteBW:16,remoteHit:75};
for(const [remoteHit,elapsed,passed,hits] of [[0,2871,46,0],[75,1999,64,48],[100,2137,55,64]]){
  const w=wave({...remote,remoteHit},3);
  assert.deepEqual([w.elapsed,w.passed,w.hits,w.transferred],[elapsed,passed,hits,(64+hits)*256]);
}
let checked=0;
for(const jobs of [1,4,16,32,64,128])for(const hbm of [1,4,32])
for(const kv of [64,256,768])for(const bw of [4,32,64])
for(const wait of [10,500,2000])for(const policy of [0,1,2,3]){
  const r=wave({...remote,jobs,hbm,kv,bw,wait,remoteBW:bw},policy);
  assert.ok(r.peak<=hbm && r.elapsed>=r.transferred/bw);
  let transfers=[],lanes=[];
  for(const trace of r.jobs){
    assert.equal(trace.at(-1)[0],"decode");
    const tool=trace.find(t=>t[0]==="tool");
    assert.ok(trace.at(-1)[1]>=tool[2]);
    if(policy===1)assert.ok(trace.find(t=>t[0]==="in")[1]>=tool[2]);
    if(policy===3){
      const lookup=trace.find(t=>t[0]==="lookup");
      assert.equal(lookup[1],Math.max(tool[2],trace.find(t=>t[0]==="out")[2]));
      assert.equal(lookup[2]-lookup[1],1);
      assert.ok(trace.find(t=>t[0]===(trace.hit?"in":"redo"))[1]>=lookup[2]);
    }
    for(const [kind,a,b] of trace)if(kind!=="tool" && kind!=="lookup"){
      const pool=["in","out"].includes(kind)?transfers:lanes;
      pool.push([a,1],[b,-1]);
    }
  }
  for(const [pool,limit] of [[transfers,1],[lanes,4]]){
    let n=0;
    for(const [,delta] of pool.sort((a,b)=>a[0]-b[0]||a[1]-b[1])){
      n+=delta;assert.ok(n<=limit && n>=0);
    }
    assert.equal(n,0);
  }
  checked++;
}
console.log("Retrieval trace and",checked,"waves passed");
