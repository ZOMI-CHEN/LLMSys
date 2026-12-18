'use strict';

const data = REFERENCE_MODEL_DATA;
const titles = {cache:'上下文长度与推理状态容量', routing:'Batch 与 MoE 专家覆盖',
  weights:'Backbone和条件记忆的权重容量', omni:'多模态输入如何形成 Prefill 序列',
  video:'视频时长与 DiT 计算量'};
const byId = id => document.getElementById(id);
const format = (n, digits = 2) => n.toLocaleString('zh-CN', {maximumFractionDigits:digits});
const colors = {blue:'#4c91ee', green:'#58af6c', orange:'#e98556', purple:'#805ac1'};
const gib = n => n / 2 ** 30;
const gb = n => n / 1e9;
const mib = n => n / 2 ** 20;
const contextLabel = s => s >= 2 ** 20 ? format(s/2**20) + 'M' : format(s/1024) + 'K';
const precision = {bf16:'BF16', fp8:'FP8', int4:'INT4'};
const dtypes = Object.entries(precision);
const query = new URLSearchParams(location.search).get('view');
let view = Object.hasOwn(titles,query) ? query : 'cache';
let hover = null;
const state = {
  cache:{budget:80, dtype:'bf16', batch:1, context:data.case.context},
  routing:{pool:data.routing.expert_pool, top:data.routing.standard, batch:data.case.batch, context:data.case.context, remote:87.5},
  weights:{dtype:'bf16', table:'bf16', include:true},
  omni:{space:data.omni.spatial_merge, time:data.omni.temporal_merge, frames:data.omni.default.frames},
  video:{resolution:'720p', fps:data.video.default.fps, steps:data.video.default.steps, seconds:data.video.default.duration_seconds},
};

function selector(key,label,options) {
  const entries = options.map(option => Array.isArray(option) ? option : [option,option]);
  return '<label>'+label+'<select data-key="'+key+'">'+entries.map(([value,name]) =>
    '<option value="'+value+'"'+(String(value)===String(state[view][key])?' selected':'')+'>'+name+'</option>'
  ).join('')+'</select></label>';
}

function cards(items) {
  return '<div class="metrics">'+items.map(([label,value])=>
    '<div class="metric">'+label+'<strong>'+value+'</strong></div>').join('')+'</div>';
}

function dot(color) {
  return '<i class="dot" style="--series:'+color+'"></i>';
}

function legend(lines) {
  return '<div class="legend">'+lines.map(line =>
    '<span class="point-note">'+dot(line.color)+line.name+'</span>').join('')+'</div>';
}

function plot({labels, values, title, unit, lines, key, digits=2}) {
  const W = Math.max(275,byId('output').clientWidth);
  const H = W < 460 ? 221 : 270;
  const left = unit === 'Token' ? 60 : 52, right = 14, top = 13, bottom = 31;
  const highest = Math.max(1,...lines.flatMap(line=>line.points.filter(v=>v!==null)));
  const exponent = 10 ** Math.floor(Math.log10(highest/4));
  const step = [1,2,2.5,5,10].map(v=>v*exponent).find(v=>v>=highest/4);
  const max = Math.ceil(highest/step)*step;
  const x = i => left+(W-left-right)*i/(labels.length-1);
  const y = n => H-bottom-(H-top-bottom)*n/max;
  const active = hover === null ? values.indexOf(state[view][key]) : hover;
  let svg = '<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+title+'">';
  for (let value=0;value<=max+step/10;value+=step) {
    svg+='<path d="M'+left+' '+y(value)+'H'+(W-right)+'" stroke="#e0e5ea" stroke-dasharray="4 4"/>'+
      '<text x="'+(left-8)+'" y="'+(y(value)+4)+'" text-anchor="end">'+format(value,1)+'</text>';
  }
  if (active>=0) svg+='<path d="M'+x(active)+' '+top+'V'+(H-bottom)+'" stroke="#b8c1cb"/>';
  for (const line of lines) {
    const points = line.points.map((n,i)=>n===null ? '' : x(i)+','+y(n)).filter(Boolean);
    svg+='<polyline fill="none" stroke="'+line.color+'" stroke-width="2.6" points="'+points.join(' ')+'"/>';
    line.points.forEach((n,i)=>{
      if (n!==null) svg+='<circle cx="'+x(i)+'" cy="'+y(n)+'" r="'+(i===active ? 5 : 3.5)+
        '" fill="'+line.color+'" stroke="white" stroke-width="1.4"/>';
    });
  }
  labels.forEach((label,i)=>{
    const hit=(W-left-right)/(labels.length-1);
    const show = W > 490 || labels.length < 7 || i%2 === 0 || i===labels.length-1;
    if (show) svg+='<text x="'+x(i)+'" y="'+(H-10)+'" text-anchor="middle">'+label+'</text>';
    svg+='<rect data-point="'+i+'" x="'+Math.max(0,x(i)-hit/2)+'" y="'+top+
      '" width="'+Math.min(hit,W-Math.max(0,x(i)-hit/2))+'" height="'+(H-top-6)+'" fill="transparent" style="cursor:pointer"/>';
  });
  const readout = active<0 ? '' : '<div class="readout" aria-live="off"><strong>'+labels[active]+'</strong>'+
    lines.filter(line=>line.points[active]!==null).map(line =>
      '<span class="point-note">'+dot(line.color)+line.name+' <strong>'+format(line.points[active],digits)+' '+unit+'</strong></span>'
    ).join('')+'</div>';
  return '<div class="plot" data-sample-key="'+key+'"><h2>'+title+' · '+unit+'</h2>'+svg+'</svg>'+
    legend(lines)+readout+'</div>';
}

function showCache() {
  const s=state.cache;
  const values=data.cache.lengths;
  const labels=values.map(contextLabel);
  const series=data.cache.precisions[s.dtype];
  const index=values.indexOf(s.context);
  const sum=record=>Object.values(record).reduce((a,b)=>a+b,0);
  const make=(name,color,key)=>({name,color,points:series[key].map(r=>r&&gib(sum(r)*s.batch))});
  const dense=series.dense[index], moe=series.moe[index], v4=series.v4[index];
  const metrics = (name,record,read) => [
    [name+' · Batch 驻留',record ? format(gib(sum(record)*s.batch),3)+' GiB':'—'],
    [name+' · 每步历史读取',record ? format(gib(read*s.batch),3)+' GiB':'—'],
    [name+' · 并发上限',record ? format(Math.floor(s.budget/gib(sum(record))))+' 条':'—']
  ];
  const details = [
    ...metrics('Dense',dense,series.dense_reads[index]),
    ...metrics('MoE',moe,series.moe_reads[index]),
    ['Dense KV',dense ? format(gib(dense.main_kv_bytes*s.batch),3)+' GiB':'—'],
    ['Dense 递归 + 卷积',dense ? format(gib((dense.recurrent_state_bytes+dense.convolution_state_bytes)*s.batch),3)+' GiB':'—'],
    ['MoE 主 KV',format(gib(moe.main_kv_bytes*s.batch),3)+' GiB'],
    ['MoE 索引键',format(gib(moe.index_key_bytes*s.batch),3)+' GiB'],
    ['V4-style 窗口 + 压缩 KV',format(gib((v4.local_kv_bytes+v4.compressed_kv_bytes)*s.batch),3)+' GiB'],
    ['V4-style CSA 索引键',format(gib(v4.index_key_bytes*s.batch),3)+' GiB'],
  ];
  return plot({labels,values,title:'KV 与 State Cache 逻辑容量',unit:'GiB',digits:3,key:'context',
    lines:[make('Dense 混合层',colors.green,'dense'),make('MoE DSA',colors.blue,'moe'),
      make('Dense 全 Gated GQA 对照',colors.orange,'gqa'),make('V4-style SWA / CSA / HCA',colors.purple,'v4')]}) + cards(details) +
    '<p class="note">并发上限按可用状态预算除以单序列驻留量向下取整。历史读取按整批逻辑字节计，忽略重读、共享与追加写入。横轴档位等距。Dense 曲线止于 256K 的设计上下文。KV 与索引键用所选精度，递归状态维持 FP32，短卷积状态维持 BF16。V4-style 曲线包含各层局部窗口、压缩 KV 和 CSA 索引键，压缩器工作状态另计。</p>';
}

function showRouting() {
  const s=state.routing;
  const r=data.routing;
  const i=r.batches.indexOf(s.batch);
  const c=r.contexts.indexOf(s.context);
  const curves=s.pool===r.expert_pool ? r.curves : r.variants[s.pool];
  const current=curves[s.top][i];
  const lines=Object.entries(curves).map(([k,rows],j)=>({
    name:'Top-'+k+(Number(k)===r.standard && s.pool===r.expert_pool?' · 标准':''),color:[colors.green,colors.blue,colors.orange][j],
    points:rows.map(v=>v.experts)
  }));
  return plot({labels:r.batches,values:r.batches,title:'每层路由专家并集期望',unit:'个',key:'batch',lines})+
    cards([['每层专家数期望',format(current.experts)+' / '+s.pool],
      ['覆盖率',format(100*current.experts/s.pool)+'%'],['涉及的 Backbone 权重',format(gb(current.weights))+' GB'],['历史主 KV + 索引键',
      format(gib(current.main_kv[c]+current.index_keys[c]),3)+' GiB'],
      ['单层远端 Dispatch / Combine 各',format(mib(current.dispatch)*s.remote/100,3)+' MiB']])+
    '<p class="note">仅 256 个专家、Top-16 为参考配置，改变专家数时保持专家宽度不变。Batch 各档位等距排列。均匀独立路由，各 token 无放回选择专家。按 BF16 和唯一权重集合估算，实际设备数据搬运另计。</p>';
}

function showWeights() {
  const s=state.weights;
  const rows=data.weights[s.dtype][s.table];
  const max=rows[1].backbone+(s.include?rows[1].table:0);
  return rows.map((row,i)=>{
    const m=s.include?row.table:0;
    return '<h2>'+['LLMSys-50B','LLMSys-500B-A40'][i]+' · '+format(gb(row.backbone+m),3)+' GB</h2>'+
      '<div class="weight-bar"><span style="background:'+colors.blue+';width:'+(100*row.backbone/max)+'%"></span>'+
      '<span style="background:'+colors.orange+';width:'+(100*m/max)+'%"></span></div>'+
      '<p class="note">Backbone '+format(gb(row.backbone),3)+' GB · 条件记忆表 '+format(gb(m),3)+' GB</p>';
  }).join('')+legend([{name:'Backbone（含融合投影）',color:colors.blue},{name:'N-gram 表',color:colors.orange}])+
    '<p class="note">理想打包容量。量化元数据、运行时缓存和设备复制另计。</p>';
}

function showOmni() {
  const s=state.omni;
  const o=data.omni;
  const rows=o.curves[s.space][s.time];
  const current=rows[o.frames.indexOf(s.frames)];
  return plot({labels:o.frames,values:o.frames,title:'Backbone Prefill 序列随采样帧数变化',unit:'Token',key:'frames',digits:0,
    lines:[{name:'视觉 token',color:colors.green,points:rows.map(r=>r.visual_tokens)},
      {name:'加入文本',color:colors.blue,points:rows.map(r=>r.backbone_input_tokens)}]})+
    cards([['视觉 Encoder 原始 patch',format(current.raw_visual_patch_tokens,0)],
      ['每帧 patch 网格',current.spatial_patch_grid.join(' × ')],['文本 token',format(current.text_tokens,0)]])+
    '<p class="note">合并发生在视觉编码之后，固定输入分辨率时，合并倍率改变进入语言Backbone的长度。</p>';
}

function showVideo() {
  const s=state.video;
  const v=data.video;
  const rows=v.curves[s.resolution][s.fps][s.steps];
  const current=rows[v.durations.indexOf(s.seconds)];
  const make=(name,color,key)=>({name,color,points:rows.map(r=>r[key]/1e15)});
  return plot({labels:v.durations.map(d=>d+' s'),values:v.durations,title:'DiT 理论计算量',unit:'PFLOPs',key:'seconds',
    lines:[make('合计',colors.blue,'total'),make('全局时空配对',colors.green,'attention'),
      make('投影与 FFN',colors.orange,'linear')]})+
    cards([['帧数',current.frames],['时空网格',current.grid.join(' × ')],
      ['视频 token',format(current.video,0)],['联合序列 token',format(current.joint,0)]])+
    '<p class="note">时长按档位等距排列。合计另含 patch 投影、时间步 MLP 和语义条件投影。VAE、语言Backbone和硬件效率另计。</p>';
}

function controls() {
  const pairs=(values,formatter)=>values.map(x=>[x,formatter(x)]);
  switch(view) {
    case 'cache': return selector('context','历史长度',pairs(data.cache.lengths,contextLabel))+
      selector('batch','Batch（序列数）',[1,8,32,128,256])+
      selector('budget','可用状态预算 (GiB)',[40,80,160,320,640])+selector('dtype','KV / Indexer 精度',dtypes.slice(0,2));
    case 'routing': return selector('batch','活跃 token 数',data.routing.batches)+
      selector('pool','每层路由专家数',[data.routing.expert_pool,...Object.keys(data.routing.variants)])+
      selector('top','每 Token Top-k',Object.keys(data.routing.curves))+
      selector('context','历史长度',pairs(data.routing.contexts,contextLabel))+
      selector('remote','远端路由比例 (%)',[0,50,87.5,100]);
    case 'weights': return selector('dtype','Backbone精度',dtypes)+selector('table','表精度',dtypes)+
      '<label class="check"><input type="checkbox" data-key="include" '+(state.weights.include?'checked':'')+'>计入 N-gram 表</label>';
    case 'omni': return selector('frames','采样帧数',data.omni.frames)+
      selector('space','空间合并',['1','2','4'])+selector('time','时间合并',['1','2','4']);
    case 'video': return selector('resolution','分辨率',Object.keys(data.video.curves))+
      selector('fps','FPS',Object.keys(data.video.curves['720p']))+
      selector('seconds','时长（秒）',data.video.durations)+
      selector('steps','DiT 评估次数',Object.keys(data.video.curves['720p'][data.video.default.fps]));
  }
}

const draw={cache:showCache,routing:showRouting,weights:showWeights,omni:showOmni,video:showVideo};
function render() { byId('output').innerHTML=draw[view](); }
function openView() {
  byId('title').textContent=titles[view];
  document.title=titles[view];
  byId('views').hidden=Object.hasOwn(titles,query);
  byId('views').innerHTML=Object.entries(titles).map(([key,name])=>
    '<button type="button" aria-pressed="'+(key===view)+'" data-view="'+key+'">'+name+'</button>').join('');
  byId('controls').innerHTML=controls();
  render();
}
byId('views').addEventListener('click',event=>{
  const key=event.target.dataset.view;
  if(key){view=key;hover=null;openView();}
});
byId('controls').addEventListener('change',event=>{
  const {key}=event.target.dataset;
  const previous=state[view][key];
  state[view][key]=typeof previous==='boolean'?event.target.checked:
    typeof previous==='number'?Number(event.target.value):event.target.value;
  hover=null;
  render();
});
const sampleSets={cache:data.cache.lengths,routing:data.routing.batches,omni:data.omni.frames,video:data.video.durations};
byId('output').addEventListener('pointermove',event=>{
  const point=event.target.dataset.point;
  if(point!==undefined && hover!==Number(point)){hover=Number(point);render();}
});
byId('output').addEventListener('pointerleave',()=>{
  if(hover!==null){hover=null;render();}
});
byId('output').addEventListener('click',event=>{
  const point=event.target.dataset.point;
  if(point!==undefined){
    state[view][event.target.closest('.plot').dataset.sampleKey]=sampleSets[view][Number(point)];
    hover=null;openView();
  }
});
window.addEventListener('resize',render);
openView();
