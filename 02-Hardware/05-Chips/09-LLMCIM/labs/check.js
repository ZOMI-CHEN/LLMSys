// node check.js (Node >=18). Run in labs/ alongside readout.py.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {timing,sweep} = vm.runInNewContext(["sweep.js","model.js"].map(f=>fs.readFileSync(f,"utf8")).join("\n")+"\n;({timing,sweep})");
const {dense,moe} = sweep;
for (const s of [dense,moe]) {
  for (const m of [1,2,6,7,8,23,24,128,256,4096]) {
    for (const r of [1,4,Infinity]) {
      const t = timing(s,m,r,16,100,0);
      const {k,n} = s;
      const bytes = (k*n+m*(k+n))*2;
      const a = 2e-6+Math.max(bytes/4e12,m*k*n/5e14);
      const b = 6e-6+(bytes-2*k*n)/4e12+Math.max(k*n/8e12,m*k*n/5e13)+k*n/2e12/r;
      assert.ok(Math.abs(a/b-t.speed)<1e-10);
      assert.equal(t.speed>1,Number.isFinite(t.minReuse) && r>=t.minReuse);
      if ([1,8,23,24,128].includes(m)) console.log(n,m,r,t.base,t.pim,t.speed,t.minReuse);
    }
  }
}
const t = timing(dense,1,Infinity,16,100,0);
assert.equal(t.w/(t.x+t.y),5120);
assert.equal(t.w/2/256**2,2880);
assert.equal(24*dense.n*4/t.y,48);
assert.equal(moe.top*128/moe.experts,8);
assert.equal(t.speed.toFixed(2),"3.26");
assert.equal(timing(dense,1,1,16,100,0).speed.toFixed(2),"0.78");
assert.ok(timing(dense,23,Infinity,16,100,0).speed>1);
assert.ok(timing(dense,24,Infinity,16,100,0).speed<1);
assert.equal(Math.min(...sweep.adc[256].error[6]).toFixed(2),"3.27");

// Derive the worked examples independently of the view.
const near = (a,b)=>assert.ok(Math.abs(a-b)<1e-9, a+" vs "+b);
assert.equal(24*dense.n*4/2**20,2.8125);
assert.equal(4*dense.n*4/1024,480);
assert.deepEqual([t.x+t.y,t.x+2*t.y,2*t.x].map(n=>n/1024),[72,132,24]);
for (const [rows,blocks] of [[64,96],[128,48],[256,24],[512,12]]) {
  const data=sweep.adc[rows];
  assert.equal(sweep.outputs,128*256);
  assert.equal(data.count,blocks*sweep.outputs);
  for(const bits of [4,6,8]) {
    for(const series of [data.error[bits],sweep.delayed[bits],data.clip]){
      assert.equal(series.length,sweep.scales.length);
      assert.ok(series.every(v=>Number.isFinite(v)&&v>=0));
    }
  }
}
const defaultIndex=sweep.scales.indexOf(3.3);
near(sweep.delayed[6][defaultIndex],3.24702);
near(sweep.adc[256].error[6][defaultIndex],3.267636);
const expert=(delay,cache=0,r=Infinity)=>timing(moe,8,r,16,100,delay,cache);
near(expert(0).budget,0.54557696);
near(expert(0.55).remaining,-0.00442304);
assert.ok(expert(0.50).speed>1 && expert(0.55).speed<1);
assert.ok(expert(0,10).speed<1);
near(expert(0,100).base,2+expert(0).baseCompute);
near(expert(expert(0).budget).speed,1);
for(const h of [0,1,8,9,75,100]){
  for(const delay of [0,0.05,0.5,0.55,1,40]){
    const v=expert(delay,h);
    near(v.remaining,v.base-v.pim);
    near(v.budget,expert(0,h).remaining);
    if(Number.isFinite(v.minReuse)){
      assert.ok(expert(delay,h,v.minReuse).speed>1);
      if(v.minReuse>1)assert.ok(expert(delay,h,v.minReuse-1).speed<=1);
    }else assert.ok(v.speed<=1);
  }
}
console.log("Verified ADC sweeps, traffic, cache, reduction and reuse boundaries.");
assert.equal(expert(0.5).speed.toFixed(4),"1.0053");
assert.equal(expert(0.55).speed.toFixed(4),"0.9995");
for (const [bits,scale,value] of [[4,2.5,"11.39"],[6,3.3,"3.27"],[8,4,"0.94"]]) {
  const ys=sweep.adc[256].error[bits], best=Math.min(...ys);
  assert.equal(best.toFixed(2),value);
  assert.equal(sweep.scales[ys.indexOf(best)],scale);
}

const {schedule,experts,memory}=vm.runInNewContext(fs.readFileSync('model.js','utf8')+';({schedule,experts,memory})');
const sample={moe:false,hot:false,batch:8,len:4096,chips:1,engine:2,split:false,hit:0,fuse:true,link:64,depth:16};
const evalBlock=(changes={},pre=false)=>schedule({...sample,...changes},pre);
for(const hot of [false,true])for(const batch of [1,8,64,128,4096]){
  const a=experts(batch,hot);
  assert.equal(a.reduce((x,y)=>x+y),16*batch);
  assert.ok(Math.max(...a)<=batch);
  const l=Math.floor(batch/2),b=experts(l,hot),c=experts(batch-l,hot,l);
  assert.ok(a.every((v,i)=>v===b[i]+c[i]));
}
for(const moe of [false,true])for(const pre of [true,false])for(const chips of [1,2,4])
for(const split of [true,false])for(const engine of [0,1,2]){
  const x={moe,split,chips,engine},a=evalBlock(x,pre),end={},chains={};
  for(const e of a.events){
    assert.ok(e.start>=(end[e.unit]||0)&&e.start>=(chains[e.s]||0));
    end[e.unit]=chains[e.s]=e.start+e.dt;
  }
  assert.equal(Math.max(...Object.values(end)),a.us);
  const rows=8*(pre?4096:1);
  assert.equal(a.totals.kv,4096*(8*4096+rows)*16);
  assert.equal(a.totals.wire,2*16*2*(chips-1)/chips*rows*6144*2);
  assert.equal(evalBlock({...x,fuse:false},pre).totals.act-a.totals.act,
    12*rows*16*(moe?17*2176:30720));
  if(moe)assert.ok(evalBlock({...x,hit:100},pre).totals.weight<a.totals.weight);
}
for(const moe of [false,true]){
  const m=memory(moe,4,false,1,32768,48,512,8000,1,200);
  assert.equal(m.active,moe?16:0);
  assert.equal(m.state*1e9,moe?(48*576+12*128)*65536:16*4096*32768+48*(64*128*128*4+12288*4*2));
  near(memory(moe,4,false,1,32768,48,m.knee,8000,1,200).off,Math.max(m.on,m.math));
  console.log(m);
}
for(const changes of [{},{split:true},{chips:4},{chips:4,link:4},{engine:1},{moe:true},{moe:true,hot:true,hit:75}]){
  const t=evalBlock(changes);
  console.log(changes,evalBlock(changes,true).us/1000,t.us/1000,t.tps,t.joule,t.totals);
}
for(const batch of [1,2,8,128]){
  const m=memory(true,4,false,batch,4096,512,512,8000,1,200);
  near(m.math,2*batch*(39340422144-131072*6144)/1e9/200);
  if(batch>1)assert.ok(m.active>16 && m.scan<batch*19.267558);
}
near(evalBlock().us,12987.510784);
near(evalBlock({chips:4}).us,3560.605696);
assert.ok(evalBlock({split:true},true).us<evalBlock({},true).us);
assert.ok(evalBlock({split:true}).us>evalBlock().us);
console.log('Verified capacity, routing, timing, TP traffic and overlap.');

// Independent capacity and traffic identities for the examples in main.md.
near(6*32/8*6.4,153.6);
assert.equal((25/153.6*1000).toFixed(1),'162.8');
assert.equal(3*6144*2176*256/2**30,9.5625);
assert.equal(2*0.75*128*16*6144*2/2**20,36);
assert.equal(1568*30720*2/2**20,91.875);
assert.equal(3*2*30720*2/1024,360);
assert.equal(8+5+2+11*8,103);
assert.equal((256*(1-(15/16)**128)).toFixed(2),'255.93');
const work=memory(false,4,false,1,32768,48,512,8000,1,200);
assert.equal(work.ms.toFixed(2),'45.85');
assert.equal(work.need.toFixed(2),'23.59');
near(evalBlock({chips:4,link:4},true).us/1e6,6.172682557276169);
assert.equal(evalBlock().joule.toFixed(2),'4.40');
console.log('Verified worked examples.');
