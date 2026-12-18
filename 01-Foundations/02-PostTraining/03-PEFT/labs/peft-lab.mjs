import {dense, memory, moe, vlm, dit, serving, presets, moeBase, targets, ranks} from "./peft-model.mjs";

const gb = (x) => x/1e9;
const tf = (x) => x/1e12;
const sum = (xs) => xs.reduce((a,b) => a+b,0);
const fmt = x => Number.isFinite(x) ? x.toLocaleString("zh-CN", {maximumSignificantDigits:4}) : "无交点";
const slider = (label, options, initial, suffix="") => ({label,options,initial,suffix});
const category = (label, options, initial) => ({label,options,initial,category:true});
const chart = (x, y, metric, series, log=false) => ({x,y,metric,series,log});
const curve = (name, points) => ({name,points});
const denseConfig = {
  title:"Dense 投影的低秩更新空间与计算",
  controls:{
    rank:slider("Rank",ranks,64), target:category("目标矩阵",targets,targets[3]),
    width:slider("隐藏宽度",[3072,4608,6144,7680,9216],6144,"维")
  },
  evaluate({rank,target,width}) {
    const index = targets.indexOf(target);
    const a = dense(rank,index,width);
    const result = [
      ["可训练参数",fmt(a.train/1e6)+" M"],["Backbone 参数占比",fmt(a.pct)+"%"],
      ["BF16 梯度",fmt(gb(2*a.train))+" GB"],["主权重与双矩",fmt(gb(12*a.train))+" GB"],
      ["Full FT",fmt(a.full/1e9)+" GFLOPs/token"],["LoRA",fmt(a.lora/1e9)+" GFLOPs/token"],
    ];
    return {result, route:"48 层 GDN + 16 层 Gated GQA → 目标矩阵："+target+" → SwiGLU / 残差的原有计算路径保留",
      plots:[
        chart("Rank","可训练参数（M）",rank,targets.map((name,i)=>curve(name,ranks.map(r=>[r,dense(r,i,width).train/1e6])))),
        chart("Rank","主干线性投影（GFLOPs/token）",rank,[
          curve("Full FT",ranks.map(r=>[r,a.full/1e9])),
          curve("LoRA",ranks.map(r=>[r,dense(r,index,width).lora/1e9]))
        ])
      ]};
  }
};

const presetControl=category("模型与适配方案",Object.keys(presets),Object.keys(presets)[0]);
const lengths=[1024,2048,4096,8192,16384,32768,65536,131072,262144];
const memoryConfig = {
  title:"权重、梯度、优化器与长序列激活",
  controls:{
    model:presetControl, sequence:slider("每条序列",lengths,8192,"token"),
    batch:slider("Microbatch",[1,2,4,8,16],1,"条"),
    stride:slider("检查点间隔",[1,2,4,8,16],1,"层"),
    precision:category("冻结基座精度",["NF4 + 双重量化","FP8（理想）","BF16"],"NF4 + 双重量化"),
    workspace:slider("额外工作区假设",[0,2,4,8,16,32],0,"GB"),
    coverage:slider("基座量化覆盖率",[0,25,50,75,90,95,100],100,"%"),
    ratio:slider("扫描时的 Adapter 比例",[0.1,0.25,0.5,1,2],0.5,"%"),
  },
  evaluate({model,sequence,batch,stride,precision,ratio,coverage,workspace}) {
    const preset=presets[model];
    const fraction=preset.ratio ?? ratio/100;
    model=preset.base===moeBase?"500B-A40":"50B";
    const bytes = {"NF4 + 双重量化":0.516,"FP8（理想）":1,"BF16":2}[precision];
    const a = memory(model,sequence,batch,stride,bytes,fraction,coverage/100);
    const pieces=[["冻结基座",gb(a.quant[0]-2*a.train)],["Adapter",gb(2*a.train)],["梯度",gb(2*a.train)],
      ["优化器及主副本",gb(12*a.train)],["边界激活",gb(a.activation)],["工作区",workspace]];
    return {pieces,route:"冻结权重 → GEMM / 输入梯度；检查点之间重算 → 恢复反向所需内部激活",
      result:[["分支训练状态",gb(16*a.train).toFixed(2)+" GB"],["可训练参数",(a.train/1e6).toFixed(2)+" M"],["边界激活",fmt(gb(a.activation))+" GB"],["边界激活估值与权重节省量相等的序列长度",a.crossover ? fmt(a.crossover)+" token/序列" : "冻结权重等量"],
        ["独立 N-gram 表","另计 160 GB（BF16）"]],
      plots:[      chart("每条序列（token，倍增刻度）","边界激活与量化节省（GB）",sequence,[
        curve("边界激活",lengths.map(l=>[l,gb(a.activation*l/sequence)])),
        curve("冻结权重节省",lengths.map(l=>[l,gb(a.lora[0]-a.quant[0])]))
      ],true)]};
  }
};

const tokenSteps=[1,4,16,32,64,128,256,512,1024,2048,4096];
const policies={attn:"Attention-only",shared:"Attention + Shared",select:"选择专家",sharedA:"选择专家并共享 A",all:"全部专家 LoRA",joint:"全部专家 + Router"};
const moeConfig = {
  title:"原生 MoE 的路由、专家适配、同步与流量",
  controls:{
    policy:category("策略",Object.values(policies),"选择专家"), experts:slider("路由专家",[64,128,256,512],256,"个/层"),
    top:slider("Top-k",[1,2,4,8,16,32,64],16,"个/token"), selected:slider("选择的专家",[8,16,32,64,128,256,512],32,"个/层"),
    rank:slider("Rank",ranks,32), tokens:slider("EP 每 rank 输入",tokenSteps,256,"token"),
    skew:slider("固定命中前 K 个专家的比例",[0,10,25,50,75,100],0,"%"), dp:slider("DP 副本",[1,2,4,8,16],4), tp:slider("TP",[1,2,4,8],2), ep:slider("EP",[1,2,4,8,16,32],8),
    bandwidth:slider("抽象有效单向带宽",[25,50,100,200,400],100,"GB/s")
  },
  evaluate(values) {
    const input={...values,skew:values.skew/100,policy:Object.keys(policies).find(k=>policies[k]===values.policy)};
    const a=moe(input);
    const variants=tokenSteps.map(t=>[t,moe({...input,tokens:t})]);
    return {route:"Attention → 共享专家"+(a.shared?"带分支":"冻结")+" + Router 选 "+a.k+" / "+values.experts+" → 命中适配专家均值 "+fmt(a.activeHits)+" 个/token/层",
      result:[["总可训练 / 单 Token LoRA 因子",fmt(a.train/1e6)+" / "+(a.active/1e6).toFixed(2)+" M"],
        ["全量训练的 Router",(a.routerTrain/1e6).toFixed(2)+" M"],["梯度 / Adam 状态（全模型）",fmt(gb(a.train*2))+" / "+fmt(gb(a.train*12))+" GB"],
        ["单 rank DP / EP 逻辑发送量",fmt(gb(a.dpBytes))+" / "+fmt(gb(a.epBytes))+" GB"],
        ["TP Attention / 共享 A 的 EP 梯度",fmt(gb(a.tpBytes))+" / "+fmt(gb(a.sharedGradBytes))+" GB"],
        ["前 K / 其余每专家平均 Token",fmt(a.hotTokens)+" / "+(a.k===values.experts?"—":fmt(a.coldTokens))],
        ["适配专家数 / 层",fmt(a.count)],
        ["EP 数据折算传输时间",fmt(a.linkMS)+" ms"],
        ["EP ≈ DP 字节交点",fmt(a.tokenBoundary)+" token/rank"]],
      plots:[
        chart("每 rank token（对数刻度）","每 rank 发送（GB）",values.tokens,
          [["DP 梯度","dpBytes"],["EP 两轮前反向","epBytes"]].map(([n,k])=>curve(n,variants.map(([t,p])=>[t,gb(p[k])]))),true),
        chart("每 rank token（对数刻度）","每层期望覆盖的选中专家",values.tokens,
          [curve("当前路由分布",variants.map(([t,p])=>[t,p.covered])),curve("所选专家数",variants.map(([t])=>[t,a.count]))],true)
      ]};
  }
};

const resolutions=[224,336,448,560,672,896,1120];
const strategies={projector:"仅 Projector",llm:"仅 LLM LoRA",hybrid:"Projector + LLM LoRA",joint:"Encoder + Projector + LLM"};
const vlmConfig={
  title:"视觉 Token、特征缓存与梯度边界",
  controls:{
    resolution:slider("正方形输入边长",resolutions,448,"px"), frames:slider("帧数",[1,2,4,8,16,32],1,"帧"),
    merge:slider("空间合并边长",[1,2,4],2,"格"), rank:slider("Rank",ranks,64),
    strategy:category("策略",Object.values(strategies),strategies.hybrid)
  },
  evaluate(values) {
    const input={...values,strategy:Object.keys(strategies).find(k=>strategies[k]===values.strategy)};
    const a=vlm(input);
    const variants=resolutions.map(r=>[r,vlm({...input,resolution:r})]);
    return {route:a.patches+" 个视觉 Patch → "+a.media+" 个合并后 Token → 与 1024 文本位置组成 "+a.sequence+" 个位置",
      result:[["可训练参数",fmt(a.train/1e6)+" M"],["相对纯文本序列长度",fmt(a.sequence/1024)+"×"],["检查点边界激活",fmt(gb(a.activation))+" GB"],
        ["预缓存 Encoder 输出",input.strategy==="joint" ? "需逐步重算" : fmt(a.cacheBytes/1e6)+" MB/样本"],
        ["视觉前向 / 视觉额外反向",fmt(tf(a.visionForward))+" / "+fmt(tf(a.encoderExtra))+" TFLOPs"],
        ["Backbone / Projector 线性训练",fmt(tf(a.llmLinear))+" / "+fmt(tf(a.projectorFLOPs))+" TFLOPs"],
        ["每个 GQA 层的因果位置对",fmt(a.llmPairs)]],
      plots:[
        chart("边长（px）","Token",values.resolution,[
          curve("合并前 Patch",variants.map(([r,p])=>[r,p.patches])),curve("进入 Backbone 的视觉 Token",variants.map(([r,p])=>[r,p.media]))
        ]),
        chart("边长（px）","检查点边界激活（GB）",values.resolution,
          [curve("当前策略",variants.map(([r,p])=>[r,gb(p.activation)])),
           curve("冻结 Encoder",resolutions.map(r=>[r,gb(vlm({...input,resolution:r,strategy:"hybrid"}).activation)]))])
      ]};
  }
};

const steps=[1,4,8,16,24,30,50,100];
const ditConfig={
  title:"视频 DiT 的空间结构与生成轨迹",
  controls:{
    resolution:slider("正方形视频边长",[256,384,512,768,1024],512,"px"),
    frames:slider("视频长度",[1,16,32,64,120,240],120,"帧"),
    steps:slider("采样网络评估",steps,30,"次/分支"),
    branches:slider("条件分支",[1,2],1), candidates:slider("每条件候选",[1,2,4,8],1),
    rank:slider("Rank",ranks,64), attention:category("时空注意力",["全局","时空分解"],"全局")
  },
  evaluate(values) {
    const input={...values,attention:values.attention==="全局" ? "global" : "factor"};
    const a=dit(input);
    const res=[256,384,512,768,1024];
    const frames=[1,16,32,64,120,240];
    return {route:fmt(a.latent)+" 个时空 latent patch + 256 个条件位置 → "+values.attention+"注意力 → "+values.steps+" 次网络评估/分支",
      result:[["每层注意力位置对",fmt(a.pairs/1e6)+" M"],["可训练参数",fmt(a.adapter/1e6)+" M"],
        ["单次监督更新",fmt(tf(a.update))+" TFLOPs"],["在线采样",fmt(tf(a.rollout))+" TFLOPs/条件"],
        ["边界隐藏态 / 全部 Ax",fmt(gb(a.boundaries))+" / "+fmt(gb(a.lowRank))+" GB"],
        ["采样 / 一次监督更新",fmt(a.rollout/a.update)+"×"]],
      plots:[
        chart("边长（px）","位置对（百万/层）",values.resolution,["global","factor"].map((k,i)=>
          curve(["全局","时空分解"][i],res.map(r=>[r,dit({...input,resolution:r,attention:k}).pairs/1e6])))),
        chart("视频帧数","BF16 张量（GB）",values.frames,[
          curve("每层入口",frames.map(f=>[f,gb(dit({...input,frames:f}).boundaries)])),
          curve("六个分支的 Ax",frames.map(f=>[f,gb(dit({...input,frames:f}).lowRank)]))
        ]),
        chart("网络评估次数/分支","简化计算量（PFLOPs）",values.steps,[
          curve("在线采样",steps.map(s=>[s,dit({...input,steps:s}).rollout/1e15])),
          curve("一次监督更新",steps.map(s=>[s,a.update/1e15]))
        ])
      ]};
  }
};

const servingConfig = {
  title:"共享基座与独立模型的存储成本",
  controls:{
    count:{label:"独立能力 / Agent 数量",min:1,max:1000,initial:100},
    rank:slider("扫描 Rank（64 对应 0.5%）",ranks,64),
    model:presetControl,
    precision:category("基础权重格式",["BF16","NF4 全覆盖 + 双重量化"],"BF16"),
    bandwidth:slider("有效加载带宽",[5,10,25,50,100],25,"GB/s")
  },
  evaluate({count,rank,model,precision,bandwidth}) {
    const bytes=precision==="BF16"?2:.516;
    const preset=presets[model];
    const at=n=>serving(n,preset.ratio?64:rank,preset.base,bytes,bandwidth,preset.ratio);
    const a=at(count);
    const amount=x=>x>=1e12 ? (x/1e12).toFixed(2)+" TB" : gb(x).toFixed(2)+" GB";
    const sizes=[1,100,250,500,750,1000];
    return {route:"共享 "+amount(a.model)+" 基座 → 独立 Adapter（每个 "+amount(a.adapter)+"） → 请求按版本选择",
      result:[["每个能力独立完整模型",amount(a.independent)],["共享基座 + 独立 Adapter",amount(a.shared)],
        ["存储成本之比",fmt(a.ratio)+"×"],["共享方案严格省空间的最小能力数",fmt(a.minimum)],
        ["单 Adapter 加载量",fmt(a.adapter/1e6)+" MB"],
        ["单 Adapter 理想加载耗时",a.loadMS.toFixed(2)+" ms"]],
      bars:[["独立模型",a.independent],["共享基座",a.shared]],
      plots:[chart("独立能力数","权重存储（TB）",count,[
        curve("独立完整模型",sizes.map(n=>[n,at(n).independent/1e12])),
        curve("共享基座 + Adapter",sizes.map(n=>[n,at(n).shared/1e12]))
      ])]};
  }
};

const labs={dense:denseConfig,memory:memoryConfig,moe:moeConfig,vlm:vlmConfig,dit:ditConfig,serving:servingConfig};
const lab=labs[document.body.dataset.lab];
const state={};
const fields=document.querySelector("#controls");
const output=document.querySelector("#output");
const palette=["#176e66","#376fba","#a85223","#7b4ca2"];
document.querySelector("#lab-title").textContent=lab.title;

const resets=[];
for(const [key, config] of Object.entries(lab.controls)){
  const field=document.createElement("label");
  field.textContent=config.label;
  const input=document.createElement(config.category?"select":"input");
  let read;
  if(config.category){
    for(const choice of config.options) input.add(new Option(choice));
    read=()=>input.value;
  } else {
    input.type="range";
    input.min=config.min ?? 0;
    input.max=config.max ?? config.options.length-1;
    read=()=>config.options ? config.options[Number(input.value)] : Number(input.value);
  }
  input.value=config.options && !config.category ? config.options.indexOf(config.initial) : config.initial;
  const reading=document.createElement("span");
  reading.className="reading";
  const update=()=>{
    state[key]=read();
    if(!config.category){
      const value=state[key]+(config.suffix ? " "+config.suffix : "");
      reading.textContent=value;
      input.setAttribute("aria-valuetext",value);
    }
  };
  const initial=input.value;
  update();
  field.dataset.key=key;
  field.append(input,reading);
  fields.append(field);
  input.addEventListener("input",()=>{update();render();});
  resets.push(()=>{input.value=initial;update();});
}
fields.addEventListener("reset",event=>{
  event.preventDefault();
  resets.forEach(reset=>reset());
  render();
});

function svgPlot({x,y,metric,series,log}){
  // Coordinates use a fixed viewBox and scale with the available column width.
  const X=107,Y=40,W=478,H=145;
  const tx=log ? Math.log2 : n=>n;
  const xs=series.flatMap(s=>s.points.map(p=>tx(p[0])));
  const minX=Math.min(...xs), maxX=Math.max(...xs);
  const maxY=Math.max(1e-6,...series.flatMap(s=>s.points.map(p=>p[1])));
  const px=n=>X+(tx(n)-minX)/(maxX-minX)*W;
  const py=n=>Y+H-n/maxY*H;
  const ticks=Array.from({length:5},(_,i)=>{
    const j=i/4, xx=X+j*W, yy=Y+j*H;
    const numerical=log?2**(minX+j*(maxX-minX)):minX+j*(maxX-minX);
    return `<line x1="${X}" x2="${X+W}" y1="${yy}" y2="${yy}" stroke="#d8e4e1"/>
      <text x="${X-7}" y="${yy+4}" text-anchor="end">${fmt(maxY*(1-j))}</text>
      <text x="${xx}" y="${Y+H+24}" text-anchor="middle">${fmt(numerical)}</text>`;
  }).join("");
  const lines=series.map((s,i)=>{
    const found=s.points.findIndex(p=>p[0]>=metric);
    const right=s.points[Math.max(0,found)];
    const left=s.points[Math.max(0,found-1)];
    const value=left[0]===right[0]?right[1]:
      left[1]+(right[1]-left[1])*(tx(metric)-tx(left[0]))/(tx(right[0])-tx(left[0]));
    const dots=s.points.map(([u,v])=>`<circle tabindex="0" cx="${px(u)}" cy="${py(v)}" r="4" fill="${palette[i]}" data-tip="${s.name} · ${x} ${fmt(u)} · ${y} ${fmt(v)}"><title>${s.name} (${fmt(u)}, ${fmt(v)})</title></circle>`).join("");
    return `<polyline points="${s.points.map(p=>px(p[0])+","+py(p[1])).join(" ")}" fill="none"
      stroke="${palette[i]}" stroke-width="2.8" ${i%2?"stroke-dasharray='6 3'":""}/>
      ${dots}<circle pointer-events="none" cx="${px(metric)}" cy="${py(value)}" r="4" fill="${palette[i]}"/>`;
  }).join("");
  return `<figure><svg viewBox="0 0 650 250" role="img" aria-label="${y}随${x}的变化">
    <text x="${X}" y="23" font-weight="600">${y}</text>${ticks}
    <path d="M${X} ${Y} V${Y+H} H${X+W}" fill="none" stroke="#66827c"/>
    <line x1="${px(metric)}" x2="${px(metric)}" y1="${Y}" y2="${Y+H}" stroke="#526d73" stroke-dasharray="3 3"/>${lines}
    <text x="${X+W/2}" y="242" text-anchor="middle">${x}</text>
    </svg><figcaption>${series.map((s,i)=>`<span style="color:${palette[i]}">● ${s.name}</span>`).join("")}</figcaption><output>悬停或聚焦数据点查看读数</output></figure>`;
}

for(const event of ["focusin","pointerover"]){
  output.addEventListener(event,({target})=>{
    if(target.dataset.tip) target.closest("figure").querySelector("output").textContent=target.dataset.tip;
  });
}

function capacity(pieces){
  const colors=["#215a83","#955dba","#c07125","#448ac2","#08786a","#a9b6c2"];
  const total=sum(pieces.map(([,v])=>v));
  const fixed=total-pieces[4][1], top=fixed+pieces[4][1]*lengths.at(-1)/state.sequence;
  const path=(l,i)=>[48+51*i,165-130*(fixed+pieces[4][1]*l/state.sequence)/top];
  const xy=path(state.sequence,lengths.indexOf(state.sequence));
  let y=165;
  const stack=pieces.map(([,v],i)=>{
    if(i===4)return "";
    const h=130*v/top;y-=h;
    return '<rect x="48" y="'+y+'" width="408" height="'+h+'" fill="'+colors[i]+'"/>';
  }).join("");
  return '<h4>当前配置 · 合计 '+fmt(total)+' GB</h4><div style="display:flex;flex-wrap:wrap;gap:6px 18px">'+
    pieces.map(([n,v],i)=>'<span><b style="color:'+colors[i]+'">■</b> '+n+' '+fmt(v)+'</span>').join("")+
    '</div><svg viewBox="0 0 490 208" width="100%" role="img" aria-label="基座、分支训练状态、工作区与边界激活随长度的堆叠容量">'+stack+
    '<polygon points="48,'+y+' '+lengths.map(path).join(' ')+' 456,'+y+'" fill="#08786a" opacity=".85"/>'+
    '<path d="M'+xy[0]+' 25V165" stroke="#37465a" stroke-dasharray="4 3"/><circle cx="'+xy[0]+'" cy="'+xy[1]+'" fill="#dc7232" r="5"/>'+
    '<g font-size="13" fill="#294754"><text x="4" y="18">GB</text><text x="2" y="40">'+Math.round(top)+'</text><text x="22" y="165">0</text>'+
    lengths.map((n,i)=>i%2?'':'<text x="'+(48+51*i)+'" text-anchor="middle" y="183">'+n/1024+'K</text>').join('')+
    '<text x="246" text-anchor="middle" y="204">每条序列长度（Token，倍增刻度）</text></g></svg>';
}
function render(){
  if(lab===memoryConfig || lab===servingConfig){
    const scan=fields.querySelector(lab===memoryConfig?'[data-key="ratio"]':'[data-key="rank"]');
    scan.style.display=presets[state.model].ratio?"none":"";
    if(lab===memoryConfig) fields.querySelector('[data-key="coverage"]').style.display=state.precision==="BF16"?"none":"";
  }
  const {route,result,plots,table,bars,pieces}=lab.evaluate(state);
  output.innerHTML=(pieces?capacity(pieces):"")+`<p class="path">${route}</p><dl>${result.map(([name,value])=>`<div><dt>${name}</dt><dd>${value}</dd></div>`).join("")}</dl>
    ${table ? `<div class="table"><table><thead><tr>${table.headers.map(x=>`<th scope="col">${x}</th>`).join("")}</tr></thead>
      <tbody>${table.rows.map(([n,...row])=>`<tr><th scope="row">${n}</th>${row.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`:""}
    ${bars ? `<div class="bars">${bars.map(([n,v])=>`<label>${n}<progress value="${v}" max="${bars[0][1]}"></progress></label>`).join("")}</div>`:""}
    <div class="plots">${plots.map(svgPlot).join("")}</div>`;
}
render();

if (window.frameElement) {
  const frame = window.frameElement;
  const content = document.querySelector("main");
  new ResizeObserver(() => {
    frame.style.height = Math.ceil(content.getBoundingClientRect().height + 2) + "px";
  }).observe(content);
}
