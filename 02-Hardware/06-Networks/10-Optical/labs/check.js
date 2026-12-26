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
// Cross-check non-network examples from the text.
near(8*64*100/1000,51.2);
near(144*.8,4*28.8);
near(400e9*2*100*5e-9/8,50000);
near(6-1.5-1-1-1.8,.7);
assert(6-1.5-1-1-1.8-.9<0);
assert.equal(64*6-2*3*16*3,96);
assert.equal(64*96,48*128);
for(const phase of [0,1,2]) for(let hot=4;hot<=16;hot++) for(let i=0;i<8;i++)
 for(let rotation=0;rotation<3;rotation++) for(const shift of [0,11,29]){
   const a=m.choices({hot,phase,layout:0},spec,i,rotation,shift);
   const b=m.choices({hot,phase,layout:1},spec,i,rotation,shift);
   assert.equal(new Set(a.map(x=>x.expert)).size,16);
   assert.deepEqual(a.map(x=>x.expert),b.map(x=>x.expert));
   assert(a.every(x=>x.rank===Math.floor(x.expert/32)&&x.expert>=0&&x.expert<256));
   assert.equal(a.filter(x=>x.rank===m.pair(i,phase)).length,hot);
   for(let j=0;j<8;j++)assert.equal(b.filter(x=>x.rank===j).length,(i<4)===(j<4)?0:4);
 }
let count=0;
for(const phase of [0,1,2]) for(let hot=4;hot<=16;hot++) for(const mode of [0,1,2])
 for(const layout of [0,1]) for(const cut of [400,800,1200,1600]) for(const setup of [0,1,10,40]) for(const rounds of [1,4,64]){
  const p={...m.defaults,phase,hot,layout,mode,cut,setup,rounds}, x=m.network(p,spec);
  const sum=a=>a.reduce((t,v)=>t+v,0);
  const expected=rounds*p.tokens*6144*(mode===2?1:2)*(mode===1?(layout===1?4:1+Math.min(3,16-hot)):16);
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

const f=require('./topology');
near(rows[0].density,.64);
near(m.power({...m.powerDefaults,edge:80})[2].density,1.28);
const top=f.run(f.defaults,spec);
near(top.gb,.805306368);
top.paths.forEach((p,j)=>{
  near(p.bw,[200,400,640/3][j]);
  near(p.ms,[32.21225472,21.10612736,35.1989888][j]);
  near(p.eff,[71.29346095,79.12477917,69.44505402][j]);
});
let cases=0;
for(const n of f.sizes)for(const k of [1,2,3])for(const stride of [1,3])
 for(const pattern of [0,1])for(const hot of [0,25,50,75,100])
  for(const q of [100,200,300,400])for(const setup of [0,5,40]){
    const {row,gb,paths}=f.run({...f.defaults,n,k,stride,pattern,hot,q,setup},spec);
    near(row.reduce((a,b)=>a+b),1);
    assert(row.every((v,i)=>i%2||!v));
    if(pattern)assert(row.every(v=>v*spec.ffn.top_k<=spec.ffn.routed_experts/n+1e-9));
    paths.forEach(({offset,hit,bw,direct,packet,cut,wire,ms,eff},j)=>{
      if(j===2)assert(offset<=k);
      near(packet+direct,bw);
      assert(direct<=Math.min(200,bw*hit)+1e-9 && packet<=Math.min(j?200:400,q)+1e-9);
      near(cut,n/2*bw);
      near(wire*bw,8000*gb);
      near(ms,wire+(j?setup:0));
      assert(eff>0 && eff<=100);
    });
    assert(paths[2].bw<=paths[1].bw);
    if(stride<=k)near(paths[1].bw,paths[2].bw);
    cases++;
  }
// Independent graph traversal for every failure subset on 8 nodes.
for(let mask=0;mask<256;mask++)for(const k of [1,2,3]){
  const live=new Set(),bad=[];
  for(let i=0;i<8;i++)if(mask&(1<<i))bad.push(i);else live.add(i);
  let largest=0;
  while(live.size){
    const work=[live.values().next().value];
    live.delete(work[0]);
    for(const v of work)for(let d=-k;d<=k;d++){
      const j=(v+d+8)%8;
      if(live.delete(j))work.push(j);
    }
    largest=Math.max(largest,work.length);
  }
  const r=f.recover(8,k,bad);
  assert.deepEqual(r.gpu,[4*(8-bad.length),4*(8-bad.length),4*largest]);
  for(const [i,j] of r.links)assert(!bad.includes(i)&&!bad.includes(j)&&(j-i+8)%8<=k);
}
for(const n of f.sizes){
  const scans=[1,2,3].map(k=>f.faults(n,k));
  assert.deepEqual(scans[1],f.faults(n,2));
  scans[1].forEach(([x,e,c,v],i)=>{
    near(x,100*i/n);near(e,c);
    assert(scans[0][i][3]<=v && v<=scans[2][i][3] && scans[2][i][3]<=e);
  });
}
console.log('PASS: '+cases+' topology cases, 768 exhaustive failure graphs, seeded scans at 4 scales');
