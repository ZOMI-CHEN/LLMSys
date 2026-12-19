const memoryMode=location.search==="?memory", blockMode=location.search==="?block";
const batches=[1,2,4,8,16,32,64,128], lengths=[128,256,512,1024,2048,4096,8192,16384,32768];
const models=["50B Dense","500B-A40 MoE"];
const profiles=["传统矩阵引擎","2D SRAM-CIM","3D SRAM-CIM","Bank PIM"];
// Common effective rates are arbitrary teaching hypotheses, unrelated to product peaks.
const presets=[[512,4000,0.064,200],[512,8000,1,200],[2048,8000,1,200],[4000,16000,0,50]];
const bandwidths=[64,128,153.6,256,512,1024,1536,2048,3072,4000,6000,8000];
const capacities=[0,0.064,0.25,0.5,1,2,4,8,16,24,32,48,64,128,256,512];
const memorySettings=[
  ["Backbone",models,models[0]],["精度",[4,8,16],4,"bit"],
  ["N-gram 表",["外置","同设备"],"外置"],["可用容量",[16,24,32,48,64,96,128,256,512,1024,2048],48,"GB"],
  ["Batch",batches,1,""],["上下文",lengths,32768,"token"],
  ["教学预设",profiles,profiles[1]],["权重源带宽",bandwidths,512,"GB/s"],
  ["片上带宽",[1000,2000,4000,8000,16000],8000,"GB/s"],
  ["常驻预算",capacities,1,"GB"],["有效算力",[25,50,100,200,400],200,"TOPS"]
];
const mapping=["AI 单引擎","CIM + VPU + AI","CIM + VPU + PIM"];
const blockSettings=[
  ["FFN 结构",["Dense","MoE"],"Dense"],["引擎分工",mapping,mapping[2]],
  ["Batch",batches,8,""],["可见长度",lengths,4096,"token"],
  ["子批",["整批","对半交错"],"整批"],["SwiGLU",["融合","写回"],"融合"],
  ["张量并行",[1,2,4],1,"芯片"],["单向链路",[4,8,16,32,64,128,256],64,"GB/s"],
  ["路由",["轮转","固定四个热专家"],"轮转"],["专家命中",Array.from({length:21},(_,i)=>5*i),0,"%"],
  ["重复层数",[1,4,8,16,32,48,64],16,"层"],["时序视图",["Decode","Prefill"],"Decode"],
  ["迁移边界（独立单行）",["Up","Up + Gate","完整 FFN"],"完整 FFN"]
];
const num=x=>Number(x.toPrecision(4)).toLocaleString("en-US",{maximumFractionDigits:5});
function stack(parts){
  const sum=parts.reduce((s,[,v])=>s+v,0);
  return '<div class="bar">'+parts.map(([,v],i)=>'<span style="width:'+100*v/sum+'%;background:'+palette[i]+'"></span>').join('')+
    '</div><div class="key">'+parts.map(([k,v],i)=>'<span style="border-color:'+palette[i]+'">'+k+' '+num(v)+' GB</span>').join('')+'</div>';
}
function storage(model,bits,table,cap,batch,len,profile,bw,local,sram,peak){
  const moe=model===models[1];
  const run=(w=bw,l=local,r=sram,p=peak)=>memory(moe,bits,table==="同设备",batch,len,cap,w,l,r,p);
  const t=run(), free=t.free, all=t.weights*1000/bw;
  const custom=presets[profiles.indexOf(profile)].some((v,i)=>v!==[bw,local,sram,peak][i]);
  const span=Math.max(1024,1.1*bw,1.15*t.knee);
  const rates=[...new Set(Array.from({length:81},(_,i)=>1+i*span/80).concat(bw,t.knee||1))].sort((a,b)=>a-b);
  const ratios=Array.from({length:51},(_,i)=>2*i);
  const pct=100*t.hit;
  if(!ratios.includes(pct))ratios.push(pct);
  ratios.sort((a,b)=>a-b);
  return '<h4>'+model+' · '+(moe?'48 DSA · 12 Indexer · 256 + 1 专家':'48 GDN · 16 gated GQA')+'</h4>'+
    stack([["权重",t.weights],["查表",t.lookup],["状态",t.state],["余量",Math.max(0,free)]])+
    '<p><b>'+(free<0?'超出 '+num(-free)+' GB，以下仅作带宽外推':'剩余 '+num(free)+' GB')+'</b>。不含元数据、临时缓冲与碎片。整份 Backbone 扫描 '+num(all)+' ms，折合 '+num(1000/all)+' 次/s。</p>'+
    '<h4>'+profile+(custom?' · 已自定义':'')+' · Decode 权重路径</h4>'+
    path('权重源<br>'+num(t.ext)+' GB','常驻 '+num(pct)+'%<br>'+num(t.hit*t.weights)+' GB','本地读取<br>'+num(t.scan)+' GB')+
    '<p>'+(moe?'预计触达 '+num(t.active)+' 个路由专家/层。':'')+'源读取 '+num(t.off)+' ms，片上读取 '+num(t.on)+' ms，矩阵计算 '+num(t.math)+' ms。取最大值 <b>'+num(t.ms)+' ms · '+num(t.tps)+' token/s</b>。源带宽达到 '+num(t.knee)+' GB/s 或常驻预算达到 '+num(t.need)+' GB 后，继续优化源读取不再缩短时间。</p>'+
    plot("吞吐上界 (token/s) / 权重源带宽 (GB/s)",rates,[local,local/2].map(l=>rates.map(w=>run(w,l).tps)),["当前片上带宽","片上减半"],rates.indexOf(bw),{bounds:t.knee?[t.knee]:[]})+
    plot("每步用时 (ms) / 常驻比例 (%)",ratios,[...["ms","off"].map(k=>ratios.map(r=>run(bw,local,t.weights*r/100)[k]))],["总时间下界","源读取"],ratios.indexOf(pct))+
    '<small>红虚线标出当前源带宽收益边界（无需外读时省略）。曲线允许假设更大的常驻预算。下图对比四组固定教学参数，调整单项只改变上方曲线。PIM 的权重源在 Bank 内侧。</small>'+
    profiles.map((p,i)=>{const v=run(...presets[i]);return '<div>'+p+' · '+num(v.ms)+' ms <small>源 / 片上 GB/s，常驻 GB，TOPS　'+presets[i].join(' / ')+'</small><div class="bar"><span style="background:'+palette[i]+';width:'+100*v.ms/Math.max(...presets.map(a=>run(...a).ms))+'%"></span></div></div>'}).join('');
}
function timeline(t){
  const units=[...new Set(t.events.map(e=>e.unit))];
  return units.map(u=>{
    const tasks=t.events.filter(e=>e.unit===u);
    const busy=tasks.reduce((s,e)=>s+e.dt,0);
    return '<div>'+u+' · '+fmt(100*busy/t.us)+'%<div class="track">'+tasks.map(e=>
      '<span title="'+e.name+' · '+num(e.start)+' μs + '+num(e.dt)+' μs" style="left:'+100*e.start/t.us+'%;width:'+100*e.dt/t.us+'%;background:'+palette[e.s]+'"></span>').join('')+'</div></div>';
  }).join('')+'<small>0 → '+num(t.us/1000)+' ms。蓝、绿为子批，灰色为空闲。悬停查看起点和时长。</small>';
}
function blocks(ffn,map,batch,len,sub,fusion,chips,link,route,hit,depth,phase,cut){
  const moe=ffn==="MoE",engine=mapping.indexOf(map),pre=phase==="Prefill";
  const config={moe,engine,batch,len,split:sub==="对半交错",fuse:fusion==="融合",chips,link,hot:route==="固定四个热专家",hit,depth};
  for(const i of [8,9])inputs[i].disabled=!moe;
  inputs[7].disabled=chips===1;
  const run=(changes={},p=false)=>schedule({...config,...changes},p);
  const d=run(),p=run({},true),t=pre?p:d,base=run({chips:1},pre),r=t.routes;
  const matrix=engine?'CIM':'AI', vector=engine?'VPU':'AI', att=engine===2?'PIM':'AI';
  const span=(config.split&&batch>1?batch/2:batch)*(pre?len:1);
  const ledger=t.totals,cutId=blockSettings[12][1].indexOf(cut);
  const curve=(key,xs,at,title,metric,alt,labels)=>plot(title,xs,
    [{},alt].map(a=>xs.map(x=>metric(run({...a,[key]:x})))),labels,xs.indexOf(at));
  const grid=moe?'<section><b>路由专家 · '+r.filter(Boolean).length+' / 256</b>，最大 '+Math.max(...r)+' 行，共享专家 '+batch*(pre?len:1)+' 行。按编号逐行排列，颜色越深行数越多。<div class="experts">'+r.map((v,i)=>'<span title="E'+i+' · '+v+' 行" style="background:'+(v?'rgba(0,128,107,'+(0.2+0.8*v/Math.max(...r))+')':'#e6edf1')+'"></span>').join('')+'</div></section>':'';
  return '<h4>'+phase+' · 每子批 '+span+' 行 · gated GQA × '+depth+'</h4>'+
    path('Norm<br>'+vector,'QKV + gate<br>'+matrix,'Attention<br>'+att,'O + residual<br>'+matrix+' / '+vector)+
    path('Norm<br>'+vector,moe?'Top-16 + shared<br>'+matrix:'Dense<br>'+matrix,'SwiGLU<br>'+fusion+' · '+(moe?2176:30720),'Down + residual<br>'+matrix+' / '+vector)+grid+
    '<section>'+timeline(t)+'</section>'+
    '<details><summary>逐项查看第一层 · 子批 1</summary>'+t.events.filter(e=>e.s===0).slice(0,(t.events.length/(config.split&&batch>1?2:1))/depth).map(e=>
      '<div class="step"><span>'+e.name+' · '+e.unit+'</span><b>'+num(e.dt)+' μs</b></div>').join('')+'</details>'+
    '<section><b>'+phase+' 流量</b> · 芯片合计，链路单列'+stack([['权重',ledger.weight/1e9],['激活',ledger.act/1e9],['KV',ledger.kv/1e9]])+'</section>'+
    '<p>每芯发送 '+num(ledger.wire/1e6)+' MB，'+chips+' 芯加速 '+fmt(base.us/t.us)+'×，并行效率 '+fmt(100*base.us/t.us/chips)+'%。</p>'+
    '<p><b>TTFT ≈ '+num(p.us/1000)+' ms · TPOT ≈ '+num(d.us/1000)+' ms</b><br>Decode '+num(d.tps)+' token/s，'+num(d.joule)+' token/J。仅计重复块，假定 '+(40+chips*100)+' W。以下曲线均为 Decode，假定内存充足。</p>'+
    curve('batch',batches,batch,'能效 (token/J) / Batch',v=>v.joule,{split:!config.split},['当前调度','翻转子批设置'])+
    curve('len',lengths,len,'每步耗时 (ms) / 可见长度 (token)',v=>v.us/1000,{engine:engine===2?1:2},['当前分工',engine===2?'Attention → AI':'Attention → PIM'])+
    (moe?curve('hit',blockSettings[9][1],hit,'能效 (token/J) / 路由专家命中率 (%)',v=>v.joule,{hot:!config.hot},['当前路由','切换热点']):'')+
    curve('chips',[1,2,4],chips,'吞吐 (token/s) / 芯片数',v=>v.tps,{link:link/2},['当前链路','带宽减半'])+
    '<section><h4>独立对照 · Dense 单行迁移 '+cut+'</h4><img style="width:100%" src="../images/fusion'+cutId+'.png" alt="'+cut+'"><small>橙线仅计主机接口 BF16 激活，此选择不修改上方执行计划。</small></section>';
}
