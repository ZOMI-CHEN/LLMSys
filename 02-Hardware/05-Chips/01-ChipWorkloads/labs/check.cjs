// node check.cjs
const assert=require('node:assert/strict')
const {base,gemm,grouped,state}=require('./model')
const Mi=2**20
const wide=gemm(32,1024,1024), tall=gemm(1024,32,1024)
for(const o of [wide,tall]){
 assert.equal(o.F,67108864)
 assert.equal(o.ideal,2.125*Mi)
}
assert.deepEqual([wide.fill,tall.fill],[.5,.25])
assert.equal(wide.t,tall.t)
const proj=m=>gemm(m,30720,6144)
assert.equal(proj(1).W,360*Mi)
assert.equal(proj(2048).F,773094113280)
assert.equal(proj(128).Q,369*Mi)
assert.equal(gemm(75600,13824,5120).F,10701766656000)
assert.equal(state(4096,1,false).cache,452.5*Mi)
assert.equal(state(4096,1,true).read,120*Mi)
assert.equal(state(36864,1,true).read,216*Mi)
for(const M of [1,8,16,32,128,2048]){
 for(const skew of [0,25,75,100]){
  const d=grouped(M,skew,base)
  assert.equal(d.counts.reduce((a,b)=>a+b),16*M)
  assert.ok(Math.max(...d.counts)<=M)
 }
 for(const fmt of [0,1,2,3])for(const res of [0,1])for(const l of [1,128])
 for(const u of [16,128])for(const v of [16,128])for(const s of [16,512]){
  const o=gemm(M,30720,6144,{...base,u,v,s,fmt,res,l})
  assert.ok(o.Q>=o.ideal&&o.t>=o.lb&&o.I>0&&o.rate<=base.p)
 }
}
const {phases,pairs,reduceCost,update}=require('./model')
const config={...base,skew:25,alpha:2,net:100,overlap:50,ns:10}
assert.equal(pairs(8192,1)[0],pairs(1024,8)[0])
for(const s of [1,128,2048,2049,8192]){
 let count=0
 for(let t=1;t<=s;t++)count+=Math.min(t,2048)
 assert.equal(pairs(s,1)[2],2*64*320*count)
}
assert.equal(grouped(128,25,base).counts[0],38)
assert.deepEqual(phases(128,{...base,l:128,b:12,s:16}).map(o=>+o.t.toFixed(2)),[53.54,66.42,50.32])
assert.deepEqual(reduceCost(6144,128,config).map(o=>o.traffic/Mi),[14.25,9.75,6.75,3.75])
for(const m of [1,2,4,8,16,32,64,128,256,512,1024,2048,4096,8192]){
 const ops=phases(m,base)
 assert.ok(ops.every(o=>o.F*8192/m===2*8192*6144*30720))
 assert.equal(ops[2].tiles,23040)
 if(m<128)continue
 for(const kind of [0,1]){
  const a=update(m,0,{...config,kind}),b=update(m,1,{...config,kind})
  assert.ok(b.gb<a.gb&&b.ms>a.ms)
  assert.ok(Math.abs(b.ms-a.ms-a.parts[0])<1e-7)
 }
}
const {decode,tpu,compare,projections}=require('./model')
for(const m of [1,128,4096]){
 const hot=gemm(m,30720,6144,{...base,res:1})
 assert.ok(hot.hot>0)
 assert.equal(hot.lb,Math.max(hot.F/1e9,(hot.x+hot.y+hot.W-hot.hot)/4e6))
 assert.equal(hot.cold,(hot.x+hot.y+hot.W)/4e6)
}
assert.deepEqual([1,128,4096].map(m=>+proj(m).t.toFixed(2)),[96.39,98.73,1548.19])
assert.deepEqual([128,512,8192].map(m=>+projections(m,base).toFixed(2)),[18.96,9.37,9.28])
assert.equal(state(32768,1,true).read,204*Mi)
assert.equal(state(32768,1,false).rw,393*Mi)
assert.equal(decode(32768,64).traffic[1],128)
assert.equal(decode(32768,1).active,16)
assert.equal(+decode(32768,128).coverage.toFixed(2),99.97)
assert.deepEqual(tpu(1500),[9.792,10.1])
assert.ok(Math.abs(tpu(10.1/.006528)[0]-10.1)<1e-10)
const speeds=compare({M:512,peak:2000,b:8,s:128,skew:25})
assert.deepEqual(speeds.map(a=>a[1].toFixed(2)),['1.18','1.11','2.00','1.00','1.00','2.00','1.00'])
assert.deepEqual(speeds.map(a=>a[2].toFixed(2)),['1.00','1.00','1.00','1.96','1.96','1.00','1.14'])
console.log('All workload checks passed')
