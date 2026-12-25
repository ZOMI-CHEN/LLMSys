'use strict';
const {readFileSync}=require('node:fs');
const assert=require('node:assert/strict');
const {base,paths,roof,defaults,modes,dispatch,dt,blocks,total}=require('./model');
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-6, [a,b].join(' != '));
const cfg=JSON.parse(readFileSync(__dirname+'/../../../../configs/llmsys-500b-a40.yaml'));
assert.deepEqual([cfg.hidden_size,cfg.ffn.routed_experts,cfg.ffn.top_k],[6144,256,16]);
assert.equal(512*cfg.hidden_size*cfg.ffn.top_k*2,96*2**20);
assert.equal(64*2**20,total*4096);
let roofs=0,rounds=0;
for(const gen of [4,5,6])for(const nic of [400,800])for(const depth of [1,2,32,512])
for(const hbm of [20,180])for(const share of [1,8])for(let i=0;i<3;i++){
  let last=0;
  for(let k=6;k<=23;k++){
    const c={gen,nic,depth,hbm,share,bytes:2**k},a=roof(c,i);
    const {B,latency,perGPU,effective,knee}=a;
    assert(effective>=last-1e-9 && effective<=Math.min(a.link,B)+1e-9);
    assert(effective*1000*latency<=depth*c.bytes+1e-5);
    assert(effective*1000<=paths[i].rate*c.bytes+1e-6);
    near(perGPU*share,effective);
    if(Number.isFinite(knee))near(roof({...c,bytes:knee},i).effective,B);
    else assert(effective<B);
    last=effective;roofs++;
  }
}
near(roof(base,1).effective,46.37272171698);
near(roof(base,2).effective,53.55);
function check(c){
  const a=dispatch(c);
  assert.equal(a.route.flat().reduce((x,y)=>x+y),blocks);
  assert(a.route.flat().every(Number.isInteger));
  assert.equal(a.done,total);assert.equal(a.complete.length,blocks);
  assert.equal(a.sent,a.drops+total);assert.equal(a.retries,a.drops);
  assert.equal(a.bySource.reduce((x,y)=>x+y),a.sent);
  assert(a.peak<=c.buffer && a.p99<=a.end && a.end+1e-7>=a.lower);
  assert.equal(a.p99,a.complete[1013]);
  near(a.end,Math.max(...a.ready));near(a.layer,a.end+294);
  assert(a.series.every(s=>s.q>=0 && s.q<=c.buffer && s.src<=400 && s.out<=400));
  if(!(c.mode&2))assert.equal(a.ce+a.cnps,0);
  if(!(c.mode&1))assert.equal(a.pauses,0);
  if(!c.skew && c.sources===4 && !c.gap)near(a.end,total/4*dt);
  rounds++;return a;
}
for(const skew of [0,1,2,3,4,5,6,7,8])for(const mode of [0,1,2,3]){
  const a=check({...defaults,skew,mode});
  if([0,4,8].includes(skew))console.log(25+9.375*skew,modes[mode],a.peak,a.retries,a.pauses,a.cnps,a.p99.toFixed(2),a.end.toFixed(2));
}
for(const sources of [2,4,8])for(const mode of [0,1,2,3])for(const k of [0,1,2]){
  check({...defaults,sources,mode,skew:[8,7,4][k],delay:[64,1,16][k],
    gap:[0,256,4][k],mark:[1024,32,128][k],buffer:[1024,8192,2048][k]});
}
const a=check(defaults);
assert.equal(a.opening.length,Math.ceil(64/dt));
near(a.end,2069.46304);near(a.p99,2058.81344);
assert.equal(a.peak,1756);assert.equal(a.cnps,60);
assert.equal(check({...defaults,delay:1}).peak,1096);
assert.equal(check({...defaults,buffer:1024}).pauses,0);
console.log('PASS',roofs,'roofline points,',rounds,'rounds');
