// 在本目录执行 node verify.cjs，无外部依赖。
const assert=require('node:assert/strict');
const {macro,vectors,trace,dot,formats,encode,even}=require('./engine.js');
const base={pc:64,k:128,l:16,bx:8,bw:8,p:2,s:2};
const m=macro(base);
assert.deepEqual([m.kib,m.mac,m.peak,m.cycles,m.signed,m.unsigned],[128,2048,2.048,4,23,23]);
assert.equal(macro({...base,p:4}).limited,2.048);
let ni=0,nf=0;
for(const k of [8,16,32,64,128,256])for(const bx of [4,8])for(const bw of [4,8])
for(const p of [1,2,4,8].filter(t=>t<=bx))for(const s of [1,2,4]){
  const cfg={...base,k,bx,bw,p,s},t=macro(cfg);
  const [x,w]=vectors(k,bx,bw);
  for(const fill of [false,true]){
    if(fill){x.fill(-(2**(bx-1)));w.fill(-(2**(bw-1)))}
    const ref=x.reduce((a,b,i)=>a+b*w[i],0);
    const seq=trace(x,w,bx,bw,p,s);
    assert.equal(seq.length,t.cycles);
    assert.equal(seq.at(-1).acc,ref);
    if(fill)assert.equal(ref.toString(2).length+1,t.signed);
    if(!fill && k===128 && bx===8 && bw===8 && p===2 && s===2)
      assert.deepEqual(seq.map(q=>q.acc),[-883,-1771,-23083,-40875]);
    ni++;
  }
}
assert.deepEqual([.5,1.5,-.5,-1.5].map(even),[0,2,0,-2]);
assert.deepEqual(encode([.25,.75,1.25,5,9],"E2M1").values,[0,1,1,4,6]);
assert.deepEqual(encode([2**-10,2**-9,449],"E4M3").values,[0,2**-9,448]);
assert.deepEqual(encode([2**-17,2**-16,65536],"E5M2").values,[0,2**-16,57344]);
assert.deepEqual(encode([0,1,127/64,-127/64],"MXINT8").values,[0,1,127/64,-127/64]);
for(const fmt of Object.keys(formats))for(const B of [8,16,32,64,128])
for(const bits of [10,12,14,16,18,20,22,24])for(const outlier of [1,2,4,8,16,32,64])
for(const pattern of ["spread","uniform","cancel"]){
  const d=dot({fmt,B,bits,outlier,pattern});
  assert.ok(Number.isFinite(d.result));
  assert.equal(d.blocks.length,128/B);
  for(const a of d.blocks){
    assert.ok(Math.abs(a.sum)<2**(bits-1));
    a.products.forEach((v,i)=>assert.ok(Math.abs(a.aligned[i]*a.step-v)<=a.step/2));
  }
  nf++;
}
const f={fmt:"MXFP4",bits:14,B:32,outlier:16,pattern:"spread"};
const d=dot(f);
assert.deepEqual([d.ref,d.result,d.ideal,d.effective],[-17.899824142456055,-25.6986083984375,-25.6986083984375,4.25]);
for(const [fmt,B,bits,expected] of [['MXFP4',32,22,43.57],['MXFP4',8,14,11.10],['E4M3',32,10,.34],['E4M3',32,22,.70]])
  assert.equal(+dot({...f,fmt,B,bits}).rel.toFixed(2),expected);
console.log('Passed',ni,'integer cases and',nf,'floating-point cases');
