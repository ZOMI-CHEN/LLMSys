// From labs/: node verify.js  (Node 20+, no dependencies)
const assert=require('node:assert/strict')
const {formats,even,block,low,gemm,roof,seq}=require('./numeric')
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-9, a+' != '+b)
assert.deepEqual([.5,1.5,2.5,3.5].map(even),[0,2,2,4])
assert.deepEqual(Object.values(formats).slice(1,8).map(f=>f.hi),[65504, (2-1/128)*2**127,448,57344,28,7.5,6])
assert.equal(formats.FP16.bits(-6.5),'1 10001 1010000000')
assert.equal(formats.BF16.q(1.001),1)
assert.equal(formats.FP16.q(1-1e-4),1)
assert.equal(formats.FP16.q(2**-25),0)
assert.deepEqual(seq(13,i=>formats.E2M1.q(i/2)),[0,.5,1,1.5,2,2,3,4,4,4,4,6,6])
for(const s of ['E8M0','E4M3']){
 const z=block(seq(128,()=>0),16,'E2M1',s)
 assert.equal(z.error,0)
 assert.ok(z.out.every(x=>x===0))
}
const x=seq(128,i=>i%2?3:6)
assert.equal(block(x,32,'E2M1','E8M0').bits,4.25)
assert.equal(block(x,16,'E2M1','E4M3').bits,4.75)
assert.equal(block(x,16,'E2M1','E4M3').error,0)
close(low(4,1).relative,.048127988821)
close(low(16,1).relative,0)
close(gemm(1024,'BF16','BF16',16384).curve.at(-1)[1],.031434000768)
const get=(m,t,p='Prefill',l=4096)=>roof(m,p,1,l,t,0,undefined,16)
for(const [m,t,b,n] of [['Dense','Decode',96.390272,28.558304],['Dense','Prefill',1548.18822656,388.54705664],['MoE','Prefill',9.749632,4.379776],['DiT','Prefill',10703.766656,2677.441664]]){
 const r=get(m,'BF16',t),v=get(m,'NVFP4',t)
 close(r.time,b);close(v.time,n)
 console.log(m,t,'us',r.time,v.time,'speedup',b/n)
}
close(get('Dense','BF16').boundary,262.83367556468)
close(get('Dense','NVFP4').boundary,339.6393297626652)
close(get('MoE','BF16','Decode',32768).states.kvCache/2**30,1.78125)
close(Object.values(get('Dense','BF16','Training').states).reduce((a,b)=>a+b),18*50416609280)

assert.deepEqual([-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5].map(even),[-4,-2,-2,0,0,2,2,4])
const {updates,peakByFormat}=require('./numeric')
close(updates(.00001,'FP16').at(-1)[2],.8994140625)
for(const b of [4,6,8]){
 const f=formats['MXINT'+b]
 close(f.q(-9),-2)
 close(f.q(9),2-2**(2-b))
 close(f.q(-2.5*2**(2-b)),-2*2**(2-b))
}
for(const order of ['Sequential','Pairwise','Chunked']){
 const row=gemm(1024,'BF16','BF16',32,6,order).curve.at(-1)
 close(row[2],.0028930664624)
 assert.ok(row.every(Number.isFinite))
}
close(get('Dense','BF16','Decode',32768).states.kvCache/2**30,2.19189453125)
close(get('Dense','BF16','Training',32768).states.kvCache,0)
for(const model of ['Dense','MoE','DiT'])for(const phase of ['Training','Prefill','Decode']){
 for(const [t,peak] of Object.entries(peakByFormat)){
  for(const b of [1,16,1024]){
   const z=roof(model,phase,b,32768,t)
   assert.ok(Object.values(z.states).every(Number.isFinite))
   assert.equal(z.states.kvCache===0,model==='DiT'||phase==='Training')
   if(peak)assert.ok(z.perf<=4*Math.min(z.ridge,z.ai))
   else assert.equal(z.perf,undefined)
  }
 }
}
for(const [policy,bpp] of [['替换',17.03125],['按需转换',18],['单方向',19.03125],['双方向',20.0625]]){
 const z=roof('Dense','Training',1,4096,'MXFP8',0,2,16,policy)
 close(sumStates(z)/50416609280,bpp)
}
function sumStates(r){return Object.values(r.states).reduce((a,b)=>a+b,0)}
const dec=x=>roof('Dense','Decode',1,4096,'NVFP4',x).time
const refTime=get('Dense','BF16','Decode').time
assert.ok(dec(67.83)<refTime&&dec(67.84)>refTime)
console.log('All numeric checks passed.')
