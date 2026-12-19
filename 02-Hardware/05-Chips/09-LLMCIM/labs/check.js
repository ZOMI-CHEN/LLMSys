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
