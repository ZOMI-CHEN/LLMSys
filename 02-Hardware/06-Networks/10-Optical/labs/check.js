'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {spec,payload,file}=require('./replay');
const m=require('./model');
const near=(x,y)=>assert(Math.abs(x-y)<1e-8*Math.max(1,Math.abs(x),Math.abs(y)), x+' != '+y);
assert.equal(fs.readFileSync(file,'utf8'),payload);
assert.deepEqual(spec,{name:'LLMSys-500B-A40',hidden_size:6144,layers:48,ffn:{top_k:16,routed_experts:256,shared_experts:1}});
const rows=m.power(m.powerDefaults);
assert.deepEqual(rows.map(r=>Math.round(r.io*10)),[15360,10240,8192,5120]);
assert.deepEqual(rows.map(r=>r.maxPorts),[66,100,125,200]);
for(const rate of [.8,1.6,3.2]) for(let budget=0;budget<=2048;budget+=8)
  for(const r of m.power({...m.powerDefaults,rate,budget})){
    assert(r.usable*r.energy<=budget+1e-8);
    assert(r.maxPorts===256||(r.maxPorts+1)*rate*r.energy>budget-1e-8);
    near(r.total,(r.io+564)*1.1);
  }
const sample=m.network(m.defaults,spec);
near(sample.gb,.805306368);
near(sample.threshold,.5);
assert.equal(m.critical(400,400,0),null);
assert.deepEqual([0,1,2,3].map(i=>m.pair(i,2)),[6,7,4,5]);
let count=0;
for(const phase of [0,1,2]) for(let hot=4;hot<=16;hot++) for(const mode of [0,1,2])
 for(const cut of [400,800,1200,1600]) for(const setup of [0,1,10,40]) for(const rounds of [1,4,64]){
  const p={...m.defaults,phase,hot,mode,cut,setup,rounds}, x=m.network(p,spec);
  const sum=a=>a.reduce((t,v)=>t+v,0);
  const expected=rounds*p.tokens*6144*(mode===2?1:2)*(mode===1?1+Math.min(3,16-hot):16);
  for(let i=0;i<8;i++){
    assert.equal(m.pair(m.pair(i,phase),phase),i);
    near(sum(x.demand[i]),expected);
    near(sum(x.demand.map(row=>row[i])),expected);
    near(x.demand[i][i],0);
  }
  const [base,fixed,dynamic]=x.paths;
  for(const r of x.paths){
    near(r.direct+r.packet,r.bw);
    assert(r.direct<=200 && r.packet*4<=cut+1e-7 && r.bw<=400);
    if(r!==base){
      assert(r.packet<=200+1e-7);
      // Independent lower bounds from total payload and unmatchable bytes.
      const q=Math.min(200,cut/4);
      near(r.ms-r.setup,Math.max(expected*8/(200+q),expected*8*(1-r.match)/q)/1e6);
    }
  }
  if(phase===0)assert.deepEqual(fixed,dynamic);
  if(cut===1600)assert(base.ms<=dynamic.ms+1e-9);
  near(x.gain(rounds,setup),base.ms/dynamic.ms);
  if(x.threshold!==null){
    near(m.delay(x.threshold,base.bw),m.delay(x.threshold,dynamic.bw,dynamic.setup));
    assert(m.delay(x.threshold+1,base.bw)>m.delay(x.threshold+1,dynamic.bw,dynamic.setup));
  }
  count++;
 }
console.log('PASS: V1.2, power bounds, matrix conservation, matching, cut capacity, thresholds, '+count+' network cases');
