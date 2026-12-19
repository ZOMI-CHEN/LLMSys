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

// 《FP8 与 MXINT8》中的编码、有效格点和块尺度恢复。
const {decode,grids,fpCode,e8m0,scaleByte,measure,quantize,compare}=require('./quant.js');
for (const fmt of ["E4M3","E5M2"]) {
  for(let byte=0;byte<256;byte++){
    const x=decode(byte,fmt);
    if(Number.isNaN(x))assert.ok(Number.isNaN(decode(fpCode(x,fmt),fmt)));
    else assert.equal(fpCode(x,fmt),byte);
  }
  const vals=grids[fmt];
  for(let i=1;i<vals.length;i++){
    const mid=(vals[i-1]+vals[i])/2;
    assert.equal(fpCode(mid,fmt,"rne"),i-(i&1));
    assert.equal(fpCode(-mid,fmt,"away"),i+128);
  }
}
assert.deepEqual([decode(1,"E4M3"),decode(1,"E5M2"),decode(126,"E4M3"),decode(123,"E5M2")],
                 [2**-9,2**-16,448,57344]);
assert.equal(decode(252,'E5M2'),-Infinity);
assert.ok(Number.isNaN(decode(127,'E4M3')));
assert.ok(Number.isNaN(decode(125,'E5M2')));
assert.ok(Number.isNaN(e8m0(255)));
assert.equal(e8m0(0),2**-127);
assert.equal(e8m0(254),2**127);
assert.equal(scaleByte(0,448,'ocp'),0);
assert.equal(scaleByte(2**-140,448,'cover'),0);
assert.equal(scaleByte(2**140,1,'cover'),254);
assert.equal(measure([0],[0]).db,null);
const preset={B:32,pattern:'act',outlier:18,policy:'ocp',mode:'mixed',mx:'E4M3',source:'raw',round:'rne',bits:20};
const act=compare(preset);
assert.deepEqual(act.packs[4].blocks.map(z=>z.step),[.25,1/64,.125,1/64]);
assert.deepEqual(act.packs.map(z=>+z.db.toFixed(2)),[33.59,27.64,34.06,42.04,34.45]);
const testPeak=(v,policy)=>quantize([v,-v],"MXINT8",{...preset,policy});
assert.equal(testPeak(31.75,"ocp").sat,0);
assert.equal(testPeak(31.9,"ocp").sat,2);
assert.equal(testPeak(31.9,"cover").sat,0);
assert.equal(testPeak(31.9,"cover").blocks[0].step,.5);
const exact=compare({...preset,source:'fp8',pattern:'exact'});
assert.deepEqual(exact.packs[4].codes.slice(0,4),[96,32,-64,16]);
assert.deepEqual(exact.weights.codes.slice(0,4),[16,-32,48,64]);
assert.deepEqual([exact.rows[0].sum,exact.rows[0].e,exact.y,exact.ref],[-1536,-11,-.75,-.75]);
const tie={...preset,source:'fp8',pattern:'tie'};
assert.deepEqual([compare(tie).ref,compare(tie).y,compare({...tie,round:'away'}).y],[.125,0,.25]);
let nq=0;
for(const pattern of ['normal','act','weight','grad','tie','exact'])
for(const B of [8,16,32,64,128])for(const mx of ['E4M3','E5M2'])
for(const policy of ['ocp','cover'])for(const round of ['rne','away'])
for(const source of ['raw','fp8'])for(const mode of ['mixed','matched']){
  const d=compare({...preset,pattern,B,mx,policy,round,source,mode});
  const a=d.packs[4],b=d.weights;
  assert.equal(d.wide,a.rec.reduce((s,v,i)=>s+v*b.rec[i],0));
  if(mode==='matched'){
    assert.deepEqual(d.packs[2].rec,a.rec);
    assert.deepEqual(d.packs[mx==='E4M3'?0:1].rec,d.packs[3].rec);
  }
  if(B<=32)assert.equal(d.y,d.wide);
  if(policy==='cover')assert.ok(d.packs.every(p=>!p.sat));
  nq++;
}
console.log("Passed FP8 byte and midpoint checks and",nq,"quantization cases");
