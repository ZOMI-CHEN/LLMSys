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
