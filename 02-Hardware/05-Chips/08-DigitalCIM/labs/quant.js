"use strict";
// 随机数发生器、四类分布和格点交互取自随稿材料《FP8 与 MXINT8：原理、格点与精度》。
function mulberry32(a) {
  return function() {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}
function gauss(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const kinds=["E4M3","E5M2","INT8","MXFP8","MXINT8"];
function decode(byte,fmt){
  const e4=fmt==="E4M3", mBits=e4?3:2, bias=e4?7:15;
  const sign=(byte&128)?-1:1;
  const exp=(byte&127)>>mBits, m=(byte&((1<<mBits)-1));
  if(e4 && exp===15 && m===7)return NaN;
  if(!e4 && exp===31)return m?NaN:sign*Infinity;
  return sign*((exp?1:0)+m/2**mBits)*2**((exp||1)-bias);
}
const grids={};
for(const fmt of kinds.slice(0,2)){
  grids[fmt]=Array.from({length:128},(_,i)=>decode(i,fmt)).filter(Number.isFinite);
}
function fpCode(v,fmt,round){
  const sign=(v<0||Object.is(v,-0))?128:0;
  if(Number.isNaN(v))return 127;
  if(!Number.isFinite(v))return sign|(fmt==="E5M2"?124:127);
  const a=Math.abs(v), grid=grids[fmt];
  let l=0,h=grid.length-1;
  while(l<h){
    const i=(l+h)>>1;
    if(grid[i]<a)l=i+1;else h=i;
  }
  if(l){
    const mid=(grid[l-1]+grid[l])/2;
    if(a<mid || (a===mid && round!=="away" && l%2))l--;
  }
  return sign|l;
}
function exp2floor(v){
  const e=Math.floor(Math.log2(v));
  return 2**e>v?e-1:e;
}
function e8m0(code){return code===255?NaN:2**(code-127)}
function scaleByte(peak,limit,policy){
  if(!peak)return 0; // 零块取最小有限尺度
  const e=exp2floor(peak)-exp2floor(limit);
  const exponent=e+(policy==="cover" && peak>limit*2**e ? 1:0);
  return Math.min(254,Math.max(0,exponent+127));
}
function measure(x,rec){
  const error=x.map((v,i)=>Math.abs(v-rec[i]));
  const power=x.reduce((a,v)=>a+v*v,0), noise=error.reduce((a,v)=>a+v*v,0);
  return {error,rmse:Math.sqrt(noise/x.length),max:Math.max(...error),
    db:!power?null:noise?10*Math.log10(power/noise):Infinity,
    crest:power?Math.max(...x.map(Math.abs))/Math.sqrt(power/x.length):null};
}
const rne=typeof module==="undefined"?even:require("./engine.js").even;
function quantize(x,fmt,c){
  const integer=fmt.includes("INT"), mx=fmt.startsWith("MX");
  const base=fmt==="MXFP8"?c.mx:fmt;
  const B=mx||c.mode==="matched"?c.B:x.length;
  const power=mx||c.mode==="matched";
  const denom=integer&&power?64:1;
  const limit=integer?127/denom:grids[base].at(-1);
  const blocks=[],rec=[],codes=[];
  let sat=0;
  for(let j=0;j<x.length;j+=B){
    const xs=x.slice(j,j+B), peak=Math.max(...xs.map(Math.abs));
    const byte=power?scaleByte(peak,limit,c.policy):null;
    const scale=power?e8m0(byte):(peak?peak/limit:1);
    const info={scale,byte,peak,step:scale/denom,sat:0};
    for(const v of xs){
      // 统一按舍入前越出有限区间计数。实数 AbsMax 的端点不算饱和。
      if(power && Math.abs(v)>limit*scale){sat++;info.sat++}
      const a=v/scale;
      if(integer){
        const n=c.round==="away"?Math.sign(a)*Math.round(Math.abs(a)*denom):rne(a*denom);
        const q=Math.max(-127,Math.min(127,n));
        codes.push(q);rec.push(q*info.step);
      }else{
        const code=fpCode(a,base,c.round);
        codes.push(code);rec.push(decode(code,base)*scale);
      }
    }
    blocks.push(info);
  }
  return {fmt,base,integer,B,blocks,rec,codes,sat,...measure(x,rec)};
}
function signals(c){
  const rng=mulberry32(({normal:20261013,weight:7,act:11,grad:13})[c.pattern]||11);
  const weight=mulberry32(7);
  let w=Array.from({length:128},()=>gauss(weight)*.02);
  let x=Array.from({length:128},()=>{
    if(c.pattern==="grad"){
      const a=10**(-6+rng()*7);
      return rng()<.5?-a:a;
    }
    return gauss(rng)*(c.pattern==="weight" ? .02 : c.pattern==="act" ? .6 : 1);
  });
  if(c.pattern==="act"){x[20]=c.outlier;x[90]=-12}
  if(c.pattern==="exact"||c.pattern==="tie"){
    const exact=c.pattern==="exact";
    x.fill(0);w.fill(0);
    x.splice(0,4,...(exact?[1.5,.5,-1,.25]:[16,.125,0,0]));
    w.splice(0,4,...(exact?[.5,-1,1.5,2]:[0,1,0,0]));
  }
  if(c.source==="fp8"){
    const cast=v=>decode(fpCode(v,"E4M3",c.round),"E4M3");
    x=x.map(cast);w=w.map(cast);
  }
  return {x,w};
}
function mxDot(a,b,bits){
  const rows=[];
  let y=0,wide=0;
  const hi=2**(bits-1)-1,lo=-hi-1;
  for(let g=0;g<a.blocks.length;g++){
    const start=g*a.B;
    const products=a.codes.slice(start,start+a.B).map((q,i)=>q*b.codes[start+i]);
    const sum=products.reduce((s,v)=>s+v,0);
    const e=a.blocks[g].byte+b.blocks[g].byte-254-12;
    // 先精确归约，仅在写块结果寄存器时限幅一次。
    const stored=Math.min(hi,Math.max(lo,sum)),partial=stored*2**e;
    y+=partial;wide+=sum*2**e;
    rows.push({products,sum,stored,e,partial,y});
  }
  return {rows,y,wide};
}
function compare(options){
  const c={mode:"mixed",mx:"E4M3",source:"raw",bits:20,...options};
  const {x,w}=signals(c);
  const packs=kinds.map(fmt=>quantize(x,fmt,c));
  const weights=quantize(w,"MXINT8",c);
  const ref=x.reduce((s,v,i)=>Math.fround(s+Math.fround(v*w[i])),0);
  return {x,w,packs,weights,ref,...mxDot(packs[4],weights,c.bits)};
}
if(typeof module!=="undefined")module.exports={decode,grids,fpCode,e8m0,scaleByte,measure,signals,quantize,compare,mxDot};
