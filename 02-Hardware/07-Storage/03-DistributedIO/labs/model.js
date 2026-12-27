"use strict";
// Decimal GB and seconds throughout. Requests use 1024-byte KB.
const IO = (() => {
  const models = {
    "MoE 主干（取整）": [500, 0, "48 层 MoE · 每层 256 个路由专家 + 1 个共享专家"],
    "MoE 主干": [501.384950784, 0, "48 层 MoE · 全部专家"],
    "MoE 主干 + 表": [501.384950784, 80, "48 层 MoE · 全部专家 + 4 张 N-gram 表"],
    "Dense 主干 + 表": [50.41660928, 80, "64 层 Dense · 4 张 N-gram 表"]
  };
  const sizes = Array.from({length:13},(_,i)=>4*2**i);
  const nodes = [2,4,8,16,32,64,180,240], gpus = [8,32,64,256,512,1024];
  const nodeDefault = {model:Object.keys(models)[0],dtype:"FP8",g:8,r:24,l:40,p:64,m:40,
                       hit:0,kb:1024,q:32};
  const profiles = {
    "教学节点": [40, "每台有效读带宽假设为 40 GB/s"],
    "DDN AI400X2": [90, "8 × 200 Gb/s · 每台顺序读标称上限 90 GB/s"],
    "DDN AI400X2T": [115, "16 × 200 Gb/s · 每台顺序读标称上限 115 GB/s"],
    "3FS · Fire-Flyer 2": [50, "16 × 15.36 TB · 2 × 200 Gb/s · 端口线速 50 GB/s"],
    "3FS · vnext": [100, "20 × 30.72 TB · 2 × 400 Gb/s · 端口线速 100 GB/s"]
  };
  const clusterDefault = {profile:"教学节点",n:32,g:256,f:800,hot:0,write:0,lag:60};
  function node(a) {
    const [base,table,label] = models[a.model], b = a.dtype==="FP8" ? 1 : 2;
    const w=(base+table)*b, h=a.hit/100, demand=4*a.g;
    const limit=us=>a.q*a.kb*1024/(us*1000);
    const r=Math.min(a.r,limit(80)), l=Math.min(a.l,limit(40));
    const host=Math.min(r,a.m/2,a.p);
    const remote=Math.min(r,a.p), local=Math.min(l,a.p);
    // Simultaneous independent inputs share a single PCIe / GPU ingress.
    const duration = [w*(1-h)/r,w*h/l,w/a.p];
    const t=Math.max(...duration), rate=w/t;
    const low=Math.max(0,1-r/demand), high=Math.min(1,l/demand);
    return {base:base*b,table:table*b,label,w,demand,r,l,host,remote,local,
      times:[w/host,w/local,w/remote,t],duration,t,rate,per:rate/a.g,
      cover:Math.min(1,rate/demand),low,high,possible:a.p>=demand&&low<=high+1e-12,
      optimum:r+l<=a.p ? l/(l+r) : Math.max(0,1-r/a.p),
      bytes:[w*(1-h),w*h]};
  }
  function cluster(a) {
    const [peak,spec]=profiles[a.profile];
    const h=a.hot/100, c=peak*(1-a.write/100);
    const share=h+(1-h)/a.n, disk=c/share;
    const rate=Math.min(a.f,disk), demand=4*a.g;
    const cover=Math.min(1,rate/demand);
    // One 0.1 GB burst per GPU. The eight probes all wait for the bulk phase.
    const bulk=100*a.g/rate;
    const finish=[8,10,6,12,9,8+a.lag,11,7].map(d=>bulk+d);
    const last=Math.max(...finish), exposed=Math.max(0,last-80);
    const threshold=a.f<demand || c<=demand*h ? null :
      Math.max(1,Math.ceil(demand*(1-h)/(c-demand*h)-1e-10));
    return {peak,spec,share,c,disk,rate,demand,cover,bulk,finish,last,exposed,threshold};
  }
  return {node,cluster,nodeDefault,clusterDefault,profiles,models,nodes,gpus,sizes};
})();
if (typeof module!=="undefined") module.exports=IO;
