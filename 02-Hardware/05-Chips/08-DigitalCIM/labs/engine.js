"use strict";
// 每列存一个补码数。只有最高分片带符号，末片允许不足 width 位。
function digit(v, bits, offset, width) {
  const n = Math.min(width, bits - offset);
  const u = (v >> offset) & ((1 << n) - 1);
  return offset+n === bits && u >= 2**(n-1) ? u - 2**n : u;
}
function trace(x,w,bx,bw,p,s) {
  let acc=0;
  const cycles=[];
  for(let t=0;t<bx;t+=p) {
    const sums=[];
    let q=0;
    for(let j=0;j<bw;j+=s) {
      const sum=x.reduce((a,v,i)=>a+digit(v,bx,t,p)*digit(w[i],bw,j,s),0);
      sums.push(sum);
      q+=sum*2**j;
    }
    acc+=q*2**t;
    cycles.push({t,sums,q,acc});
  }
  return cycles;
}
const budget=131072;
function macro({pc,k,l,bx,bw,p,s}) {
  const cycles=Math.ceil(bx/p), slices=Math.ceil(bw/s);
  const lanes=k*p*bw, active=Math.min(pc,Math.floor(budget/lanes));
  const rate=n=>n*k/cycles/1000; // 500 MHz，2 ops/MAC
  const signed=1+Math.ceil(Math.log2(k*2**(bx+bw-2)+1));
  const unsigned=Math.ceil(Math.log2(k*(2**bx-1)*(2**bw-1)+1));
  return {cycles,slices,active,signed,unsigned,mac:pc*k/cycles,peak:rate(pc),
    limited:rate(active),gates:pc*lanes,units:pc*k*slices,kib:pc*k*l*bw/8192};
}
function vectors(n,bx,bw) {
  let state=58;
  function draw(b) {
    state=(Math.imul(1664525,state)+1013904223)>>>0;
    return (state>>>(32-b))-2**(b-1);
  }
  return [Array.from({length:n},()=>draw(bx)),Array.from({length:n},()=>draw(bw))];
}
const formats={
  E4M3:[8,3,-6,448], E5M2:[8,2,-14,57344], E2M1:[4,1,0,6],
  MXFP4:[4,1,0,6], MXINT8:[8], MXINT6:[6], MXINT4:[4]
};
function even(v) {
  const a=Math.floor(v), r=v-a;
  return r===0.5 ? a+(a&1) : Math.round(v);
}
function encode(data,fmt) {
  const [b,f,emin,max]=formats[fmt], integer=f===undefined;
  const limit=integer ? (2**(b-1)-1)*2**(2-b) : max;
  const peak=Math.max(...data.map(Math.abs));
  const scale=fmt.startsWith('MX') && peak ? 2**Math.ceil(Math.log2(peak/limit)) : 1;
  const values=data.map(v=>{
    const z=Math.min(limit,Math.abs(v)/scale);
    if (!z) return 0;
    const step=2**(integer ? 2-b : Math.max(emin,Math.floor(Math.log2(z)))-f);
    return Math.sign(v)*even(z/step)*step;
  });
  return {scale,values};
}
function sample(outlier,pattern) {
  const [x,w]=vectors(128,10,10);
  for(let i=0;i<x.length;i++) {
    x[i]/=256; w[i]/=256;
    if(pattern==='spread') x[i]*=2**(-Math.floor(i/32)*3);
    if(pattern==='cancel' && i%2) {x[i]=x[i-1]; w[i]=-w[i-1]+1/64;}
  }
  x[0]=outlier; w[0]=0.125;
  return [x,w];
}
function dot({fmt,B,bits,outlier,pattern}) {
  const [x,w]=sample(outlier,pattern);
  const ref=x.reduce((a,v,i)=>Math.fround(a+Math.fround(v*w[i])),0);
  const frac=bits-2-Math.log2(B);
  let ideal=0, result=0;
  const blocks=[];
  for(let i=0;i<x.length;i+=B) {
    const a=encode(x.slice(i,i+B),fmt), b=encode(w.slice(i,i+B),fmt);
    const products=a.values.map((v,j)=>v*b.values[j]);
    const peak=Math.max(...products.map(Math.abs));
    const E=peak ? Math.floor(Math.log2(peak)) : 0;
    const step=2**(E-frac);
    const aligned=products.map(v=>even(v/step));
    const scale=a.scale*b.scale;
    // 定点整数和，再恢复二进制小数点和两路尺度。
    const sum=aligned.reduce((c,v)=>c+v,0);
    if(Math.abs(sum)>=2**(bits-1)) throw Error('accumulator overflow');
    ideal+=products.reduce((s,v)=>s+v,0)*scale;
    result+=sum*step*scale;
    blocks.push({products,aligned,step,E,sx:a.scale,sw:b.scale,scale,sum});
  }
  const err=Math.abs(result-ref);
  return {blocks,ref,ideal,result,frac,err,rel:ref ? 100*err/Math.abs(ref) : null,
    effective:formats[fmt][0]+(fmt.startsWith('MX') ? 8/B : 0)};
}
if(typeof module!=='undefined')module.exports={digit,trace,macro,vectors,formats,even,encode,sample,dot};
