/* Teaching models for LLMSys 1.3. Run: node execution-lab.js --check */
"use strict";

function checkpoint(cards, deviceYears, intervalMinutes, writeMinutes, restoreMinutes) {
  const meanHours = deviceYears * 365 * 24 / cards;
  const intervalHours = intervalMinutes / 60;
  return {
    meanHours,
    interruptionsPerDay: 24 / meanHours,
    writeLoss: writeMinutes / intervalMinutes,
    failureLoss: (intervalHours / 2 + restoreMinutes / 60) / meanHours,
    bestMinutes: 60 * Math.sqrt(2 * writeMinutes / 60 * meanHours),
  };
}

function serving(domains, attention, input, output, rates = [2000, 1600, 600]) {
  const cards = [128 * domains, (8 - domains) * attention, (8 - domains) * (128 - attention)];
  const capacities = cards.map((n, i) => n * rates[i] / (i === 0 ? input : output));
  const decode = Math.min(cards[1]*rates[1], cards[2]*rates[2]);
  return {cards, capacities, reqPerSecond: Math.min(...capacities), crossover: decode/capacities[0]};
}

function pipeline(batches, rollout, training) {
  const stages = [];
  let previousEnd = 0;
  for (let i = 0; i < batches; i++) {
    const ready = (i + 1) * rollout;
    const start = Math.max(ready, previousEnd);
    previousEnd = start + training;
    stages.push({ready, start, end: previousEnd});
  }
  return {stages, sync: batches * (rollout + training), async: previousEnd};
}

function rlPool(cards, batches, rolloutBase = 12, trainBase = 8, refit = 2) {
  return pipeline(batches, rolloutBase * 5120 / cards, trainBase * 4096 / (9216 - cards) + refit);
}

function task(modelCalls, tokens, decodeRate, toolCalls, toolSeconds, fixed = 0.5) {
  const model = modelCalls * (fixed + tokens / decodeRate);
  const tool = toolCalls * toolSeconds;
  return {model, tool, total: model + tool};
}

function routing(experts, topK, tokens) {
  return experts * (1 - (1 - topK / experts) ** tokens);
}

function retryTrace(retries, finalPass) {
  const events = [
    ["模型分析与规划", "GPU / NPU"],
    ["读取相关文件", "CPU / Storage"],
    ["生成补丁", "GPU / NPU"],
    ["运行回归测试", "Sandbox"],
  ];
  for (let retry = 0; retry < retries; retry++) {
    events.push(["根据失败结果修订补丁", "GPU / NPU"], ["重新运行回归测试", "Sandbox"]);
  }
  events.push([finalPass ? "保存通过测试的结果" : "达到重试上限，保存失败状态", "Task state"]);
  return events;
}

const lifetimeViews = [
  {steps:["Forward","Backward","Update","Forward","Backward","Update"],
   rows:[["Weight",[1,1,1,1,1,1]],["Activation",[1,1,0,1,1,0]],["Gradient",[0,1,1,0,1,1]],["Optimizer State",[1,1,1,1,1,1]]]},
  {steps:["Prefill","Decode 1","Decode 2","Decode 3","EOS","Release"],
   rows:[["Weight",[1,1,1,1,1,1]],["Activation",[2,2,2,2,0,0]],["KV Cache",[1,1,1,1,1,0]],["Output Tokens",[0,1,1,1,1,1]]]},
  {steps:["Encode","Noise","Step 1","Step 2","Decode","Release"],
   rows:[["Condition",[1,1,1,1,0,0]],["Latent",[0,1,1,1,1,0]],["Activation",[2,0,2,2,2,0]],["Media",[0,0,0,0,1,1]]]},
  {steps:["Plan","Action","Wait","Feedback","Verify","Persist"],
   rows:[["Task State",[1,1,1,1,1,1]],["Model Context",[1,1,0,1,1,0]],["Tool Result",[0,0,0,1,1,1]],["Output Artifact",[0,0,0,0,0,1]]]},
];

function check(assert) {
  const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, [actual, expected]);
  close(checkpoint(10240, 10, 30, 1, 0).meanHours, 8.5546875);
  assert.deepEqual(serving(1, 32, 4096, 512).cards, [128, 224, 672]);
  assert.deepEqual(serving(1, 32, 4096, 512).capacities, [62.5, 700, 787.5]);
  close(serving(1, 32, 4096, 8192).reqPerSecond, 43.75);
  close(serving(1, 32, 4096, 512).crossover, 5734.4);
  assert.equal(128 * 1.78125 / 32, 7.125);
  assert.equal(48 * 2 * 128 * 16 * 6144 * 2 / 2**30, 2.25);
  assert.equal(serving(7, 4, 128, 128).cards.reduce((a, b) => a + b), 1024);
  assert.deepEqual([pipeline(5, 8, 4).sync, pipeline(5, 8, 4).async], [60, 44]);
  assert.deepEqual([pipeline(1, 4, 8).async, pipeline(5, 4, 8).async], [12, 44]);
  assert.ok(rlPool(5120, 6).async < rlPool(5120, 6).sync);
  assert.deepEqual(task(8, 600, 100, 5, 8), {model:52, tool:40, total:92});
  assert.equal(task(8, 600, 200, 5, 8).total, 68);
  assert.equal(task(8, 600, 200, 0, 8).tool, 0);
  close(routing(256, 16, 1), 16);
  close(routing(256, 256, 99), 256);
  assert.equal(retryTrace(1, true).filter(row=>row[1] === "Sandbox").length, 2);
  assert.match(retryTrace(0, false).at(-1)[0], /失败/);
  assert.equal(lifetimeViews[1].rows[2][1].at(-1), 0);
}

if (typeof module !== "undefined") {
  check(require("node:assert/strict"));
  console.log("LLMSys 1.3 simulation checks passed.");
} else {
  startLab();
}

function startLab() {
  const data = globalThis.executionData;
  const palette = ["#466895", "#368276", "#ac711f", "#6c607a"];
  const number = value => new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 2}).format(value);
  const range = (from, to, step) => Array.from({length: Math.floor((to - from) / step) + 1}, (_, i) => from + i * step);
  const series = (name, values) => ({name, values});
  const controls = {
    routing: [["批次 Token 数",1,128,1,32],["每 Token 的专家数",1,32,1,16],["教学路由 Token",0,2,1,0]],
    lifetime: [["计算过程",0,3,1,0]],
    weights: [["权重精度",0,2,1,2]],
    failure: [["设备数",128,32768,128,10240],["单设备故障间隔（年）",1,20,1,10],["Checkpoint 周期（分钟）",5,120,5,30],["写入停顿（分钟）",1,5,1,1],["恢复时间（分钟）",0,20,1,0]],
    cache: [["上下文档位",0,10,1,5],["活跃序列",1,32,1,1]],
    serving: [["Prefill 高速域数",1,7,1,1],["每 Decode 域的 Attention 卡数",4,124,4,32],["输入 Token",1024,32768,1024,4096],["输出 Token",128,8192,128,512],["Prefill 单卡速率（Token/s）",500,4000,100,2000],["Attention 单卡速率（Token/s）",200,3200,100,1600],["FFN 单卡速率（Token/s）",100,1600,100,600]],
    rl: [["Rollout 耗时",1,24,1,8],["Training 耗时",1,24,1,4],["处理批次数量",1,20,1,5]],
    pools: [["Rollout 卡数",512,8704,128,5120],["批次数",1,20,1,6],["重分片与同步时间（秒）",0,10,1,2],["基准 Rollout 耗时（秒）",1,24,1,12],["基准训练耗时（秒）",1,24,1,8]],
    task: [["模型调用",1,20,1,8],["每次输出 Token",100,2000,100,600],["输出速度（Token/s）",20,400,10,100],["工具调用",0,15,1,5],["单次工具耗时（秒）",0,30,1,8]],
    trace: [["测试失败后的重试次数",0,5,1,1],["最后一次测试结果",0,1,1,1]],
  };
  const titles = {
    routing:"批次覆盖了多少专家", lifetime:"数据生命周期", weights:"权重容量与矩阵计算量", failure:"设备规模与 Checkpoint",
    cache:"上下文长度与推理状态", serving:"1,024 卡推理资源配比",
    rl:"同步与异步训练推理执行仿真", pools:"万卡 RL 的资源配比", task:"模型速度与任务时延", trace:"功能回归修复的动态任务图",
  };
  const captions = {
    routing:"均匀独立路由，期望值随批次变化。实际路由倾斜和副本放置另计。",
    lifetime:"切换训练、自回归、Diffusion 和 Agent，观察哪些数据横跨计算步骤。色块表示状态可用区间。",
    weights:"容量只含权重。矩阵计算按单 Token 完整 logits 的基础矩阵项估算，序列相关计算与运行时转换另计。",
    failure:"独立指数故障。损失按一阶近似，模型只在损失较小时适用。",
    cache:"从层组查看需要保留的逻辑状态。假设所有活跃序列等长。分页、预留、设备间副本及压缩器状态另计。",
    serving:"每个超节点含 128 张卡。拖动配比或服务速率，查看各阶段的一阶容量上限。",
    rl:"理想双阶段流水线模型。假设两组独立资源、固定阶段耗时和充足缓冲空间。完成时间含末批训练，权重同步、策略修正和通信开销未计入。",
    pools:"评分池固定 1,024 卡。相对基准阶段耗时按卡数反比变化，权重同步计入训练服务时间。",
    task:"固定非 Decode 开销为每次 0.5 秒。工具全并行假设各调用彼此独立，且在同一个依赖点汇合。",
    trace:"在简化的功能回归中改变重试次数与最终结果，观察任务轨迹和所用资源。",
  };
  const experiments = {
    routing: ([tokens, k, toyToken]) => {
      const xs = range(1, 128, 1);
      const chosen = [[1,4],[2,5],[3,6]][toyToken];
      return {x:xs, axis:"批次 Token 数", unit:"专家数", current:tokens, plots:[
        series("当前 Top-" + k, xs.map(n => routing(256, k, n))),
        series("Top-4", xs.map(n => routing(256, 4, n))),
        series("Top-8", xs.map(n => routing(256, 8, n))),
      ], lead:routeDiagram(chosen)+"<p>上图跟踪一个 Token。批次变大后，不同 Token 选中的专家取并集，覆盖范围随之扩大。</p>", extra:"<p>预计触及 <strong>"+number(routing(256,k,tokens))+"</strong> / 256 个专家。</p>", compact:true};
    },
    lifetime: ([mode]) => {
      const {steps, rows} = lifetimeViews[mode];
      return {extra:lifetimeDiagram(steps, rows)};
    },
    weights: ([format]) => {
      const bytes = [0.5,1,2][format];
      const backing = data.weights.map(m => m.backbone * bytes / 1e9);
      const tables = data.weights.map(m => m.ngram * bytes / 1e9);
      const matrix = data.weights.map(m => 2 * m.matmul / 1e9);
      return {extra:comparisonBars("权重存储容量",backing,"GB",tables)
        +comparisonBars("单 Token 基础矩阵计算量",matrix,"GFLOPs")};
    },
    failure: ([cards, years, interval, write, restore]) => {
      const m = checkpoint(cards, years, interval, write, restore);
      const xs = range(5,120,5);
      const losses = key => xs.map(p => 100 * checkpoint(cards, years, p, write, restore)[key]);
      const wr = losses("writeLoss"), fl = losses("failureLoss");
      return {x:xs, current:interval, axis:"Checkpoint 周期（分钟）", unit:"时间损失（%）",
        plots:[series("总损失", wr.map((v,i) => v+fl[i])), series("写入停顿",wr),series("回滚和恢复",fl)],
        extra:table(["平均中断间隔","每日预期中断","近似最优周期"],[[number(m.meanHours)+" h",number(m.interruptionsPerDay),number(m.bestMinutes)+" min"]]),
      };
    },
    cache: ([index, batch]) => {
      const xs = data.lengths.map(n => n/1024);
      const capacity = state => Object.values(state).reduce((total, bytes) => total + bytes, 0) * batch / 2**30;
      return {x:xs, current:xs[index], axis:"上下文档位（Ki Token）",unit:"GiB", discrete:true, log:true,
        plots:data.cacheModels.map(model => series(model.name, model.states.map(capacity))),
        lead:cacheLayout(data.cacheModels, index, batch)};
    },
    serving: ([domains, a, input, output, ...rates]) => {
      const xs = range(128,8192,128);
      const outputCaps = xs.map(o => serving(domains,a,input,o,rates));
      const point = serving(domains,a,input,output,rates);
      const roles = ["Prefill","Attention","FFN"];
      const limiting = cap => roles.filter((_,i)=>point.capacities[i]===cap).join(" / ");
      const decodeCap = Math.min(...point.capacities.slice(1));
      const next = roles.slice(1).filter((_,i)=>point.capacities[i+1]===decodeCap).join(" / ");
      const decodeColor = next==="FFN" ? palette[2] : next==="Attention" ? palette[1] : palette[3];
      const crossover = point.crossover;
      const visible = crossover>=xs[0] && crossover<=xs.at(-1);
      return {x:xs,current:output,axis:"输出 Token / 请求",unit:"请求/s",log:true,crossover,decodeColor,
        plots:[...roles.map((name,i) => series(name,outputCaps.map(v=>v.capacities[i]))),series("系统上限",outputCaps.map(v=>v.reqPerSecond))],
        lead:clusterMap(domains,a)+"<p>图中的卡组决定各池的容量。随着每个请求的输出长度增加，Decode 两池能完成的请求数会下降。</p>", compact:true,
        extra:"<p>当前瓶颈："+limiting(point.reqPerSecond)+"　·　Prefill → "+next
          +" 切换点："+number(crossover)+" Token"+(visible?"":"（图外）")+"</p>"
          +table(["角色","设备数","当前容量（请求/s）"],roles.map((role,i)=>[role,point.cards[i],number(point.capacities[i])])),
      };
    },
    rl: ([r, t, batches]) => {
      const current = pipeline(batches,r,t);
      return {extra:timeline(current,r,t)+timingSummary(current)};
    },
    pools: ([cards, batches, refit, rolloutBase, trainBase]) => {
      const xs = range(512,8704,128);
      const p = xs.map(n=>rlPool(n,batches,rolloutBase,trainBase,refit));
      const current = rlPool(cards,batches,rolloutBase,trainBase,refit);
      return {x:xs,current:cards,axis:"Rollout 卡数",unit:"秒",
        plots:[series("同步",p.map(v=>v.sync)),series("理想异步",p.map(v=>v.async))],
        lead:rlLayout(cards)+"<p>给采样池加卡会缩短每批采样，同时减少训练池的可用卡数。曲线反映这两个变化对完工时间的共同影响。</p>", compact:true,
        extra:"<p>选中的配比会展开为下面的时间线。采样完成后，训练还要等待上一批交出设备。珊瑚色尾段表示权重同步。</p>"
          + timeline(current,rolloutBase*5120/cards,trainBase*4096/(9216-cards)+refit,refit)
          + timingSummary(current),
      };
    },
    task: ([n,o,rate,k,w]) => {
      const xs = range(20,400,10);
      const p = xs.map(v => task(n,o,v,k,w));
      return {x:xs,current:rate,axis:"Decode 速度（Token/s）",unit:"秒",
        plots:[series("串行任务",p.map(v=>v.total)),series("模型执行",p.map(v=>v.model)),series("串行工具等待",p.map(v=>v.tool)),series("工具全并行",p.map(v=>v.model+(k>0?w:0)))],
        lead:latencyBreakdown(task(n,o,rate,k,w)), compact:true,
        extra:"<p>当前 Decode 速度翻倍时，串行任务约加速 "+number(task(n,o,rate,k,w).total/task(n,o,2*rate,k,w).total)+"×。</p>"};
    },
    trace: ([retries, pass]) => {
      const events = retryTrace(retries,Boolean(pass));
      return {extra:taskDiagram(events,Boolean(pass))};
    },
  };

  const rawView = new URLSearchParams(location.search).get("view");
  const view = Object.hasOwn(experiments, rawView) ? rawView : "cache";
  const form = document.querySelector("form");
  const result = document.querySelector("#result");
  const assumption = document.querySelector("#assumption");
  document.title = titles[view];
  document.querySelector("h1").textContent = titles[view];
  assumption.textContent = captions[view];
  if (view==="rl") {
    document.body.classList.add("rl-sim");
    result.after(assumption);
  }
  const choices = {
    "weights-0":["INT4","FP8","BF16"],
    "routing-2":["Token A","Token B","Token C"],
    "lifetime-0":["训练","自回归","Diffusion","Agent"],
    "trace-1":["失败","通过"],
  };
  controls[view].forEach(([name,min,max,step,value],i) => {
    const options = choices[view+"-"+i];
    if (options) {
      const group = document.createElement("fieldset");
      group.className = "choices";
      group.innerHTML = "<legend>"+name+"</legend>"+options.map((option,j)=>
        '<label><input type="radio" name="knob-'+i+'" data-control="'+i+'" value="'+j+'"'+(j===value?' checked':'')+'><span>'+option+'</span></label>'
      ).join("");
      form.append(group);
      return;
    }
    const label = document.createElement("label");
    label.innerHTML = '<span>'+name+'</span><output for="knob-'+i+'"></output><input id="knob-'+i+'" data-control="'+i+'" type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'">';
    form.append(label);
  });
  form.addEventListener("submit", event => event.preventDefault());
  form.addEventListener("input", render);
  render();

  function render() {
    const values = controls[view].map((_,i) => {
      const input = form.querySelector('input[type="range"][data-control="'+i+'"], input[type="radio"][data-control="'+i+'"]:checked');
      if (input.type==="radio") return Number(input.value);
      const output = input.previousElementSibling;
      output.value = number(input.valueAsNumber);
      if (view==="cache" && i===0) output.value = number(data.lengths[input.value] / 1024)+" Ki";
      if (view==="rl" && i<2) output.value += " s";
      input.setAttribute("aria-valuetext", output.value);
      return input.valueAsNumber;
    });
    const plot = experiments[view](values);
    if (!plot.plots) {
      result.innerHTML = plot.extra;
      return;
    }
    const index = plot.x.indexOf(plot.current);
    const readings = plot.compact ? "" : table(["当前 "+plot.axis, ...plot.plots.map(s=>s.name)],
      [[number(plot.current),...plot.plots.map(s=>number(s.values[index])+" "+plot.unit)]]);
    result.innerHTML = (plot.lead || "") + chart(plot) + readings + (plot.extra || "");
  }

  function table(headers, rows) {
    const head = headers.map(s=>"<th scope='col'>"+s+"</th>").join("");
    return "<table><thead><tr>"+head+"</tr></thead><tbody>"+rows.map(row=>"<tr>"+row.map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("")+"</tbody></table>";
  }

  function cacheLayout(models, index, batch) {
    const labels = {
      main_kv_bytes:"主 KV", index_key_bytes:"索引 Key", recurrent_state_bytes:"递归状态",
      convolution_state_bytes:"卷积状态", local_kv_bytes:"滑动窗口 KV", compressed_kv_bytes:"压缩 KV",
    };
    return "<div class='domains cache-models' aria-label='参考模型的层组与推理状态'>"+models.map((model, i) => {
      const groups = model.layers.map(layer => "<span class='module'>"+layer+"</span>").join("");
      const state = Object.entries(model.states[index]).filter(([, bytes]) => bytes > 0).map(([key, bytes]) =>
        "<li>"+labels[key]+" <strong>"+number(bytes * batch / 2**20)+" MiB</strong></li>").join("");
      return "<section class='domain'><h2><i style='background:"+palette[i]+"'></i>"+model.name+"</h2><div class='cache-layers'>"+groups+"</div><div class='cache-arrow' aria-hidden='true'>↓</div><ul>"+state+"</ul></section>";
    }).join("")+"</div>";
  }

  function chart(plot) {
    const x0=80, x1=718, y0=235, y1=33;
    const values=plot.plots.flatMap(s=>s.values);
    const high=Math.max(...values,1)*1.08;
    const low=plot.log ? Math.min(...values)/1.08 : 0;
    const scale=v=>plot.log ? Math.log(v) : v;
    const lo=plot.x[0], hi=plot.x.at(-1);
    const x=(v,i)=>x0+(x1-x0)*(plot.discrete ? i/(plot.x.length-1) : (v-lo)/(hi-lo));
    const y=v=>y0-(y0-y1)*(scale(v)-scale(low))/(scale(high)-scale(low));
    const ticks=[0, 0.25, 0.5, 0.75, 1];
    const axisY=ticks.map(t=>{
      const v=plot.log ? Math.exp(scale(low)+t*(scale(high)-scale(low))) : t*high;
      return "<path class='grid' d='M"+x0+" "+y(v)+"H"+x1+"'/><text x='72' y='"+(y(v)+4)+"' text-anchor='end'>"+number(v)+"</text>";
    }).join("");
    const axisX=ticks.map(t=>{
      const i=Math.round((plot.x.length-1)*t);
      return "<text x='"+x(plot.x[i],i)+"' y='254' text-anchor='middle'>"+number(plot.x[i])+"</text>";
    }).join("");
    const index=plot.x.indexOf(plot.current);
    const lines=plot.plots.map((s,k)=>{
      const points=s.values.map((v,i)=>x(plot.x[i],i)+","+y(v)).join(" ");
      const current=s.values[index];
      return "<polyline stroke='"+palette[k]+"' points='"+points+"' class='curve'/><circle cx='"+x(plot.current,index)+"' cy='"+y(current)+"' r='4.5' fill='"+palette[k]+"'><title>"+s.name+" "+number(current)+" "+plot.unit+"</title></circle>";
    }).join("");
    let transition="";
    if(plot.crossover!=null){
      const cut=x(Math.max(lo,Math.min(hi,plot.crossover)));
      const band=(left,width,color)=>"<rect x='"+left+"' y='"+y1+"' width='"+width+"' height='"+(y0-y1)+"' fill='"+color+"' opacity='.09'/>";
      transition=band(x0,cut-x0,palette[0])+band(cut,x1-cut,plot.decodeColor);
      if(plot.crossover>=lo && plot.crossover<=hi) transition+="<path d='M"+cut+" "+y1+"V"+y0+"' stroke='#a85c13' stroke-width='2' stroke-dasharray='5 4'/>"
        +"<text x='"+Math.max(250,Math.min(x1-65,cut))+"' y='19' text-anchor='middle'>切换 "+number(plot.crossover)+"</text>";
    }
    const cursor="<path class='grid cursor' d='M"+x(plot.current,index)+" "+y1+"V"+y0+"'/>";
    const legend="<div class='legend'>"+plot.plots.map((s,i)=>"<span><i style='background:"+palette[i]+"'></i>"+s.name+"</span>").join("")+"</div>";
    return legend+"<svg viewBox='0 0 754 288' role='img' aria-label='"+plot.axis+"与"+plot.unit+"的关系'>"
      +"<text x='80' y='19'>"+plot.unit+(plot.log?"（对数刻度）":"")+"</text>"+transition+axisY+axisX+cursor+lines+"<text x='399' y='280' text-anchor='middle'>"+plot.axis+"</text></svg>";
  }

  function clusterMap(domains, attention) {
    const nodes=Array.from({length:8},(_,i)=>{
      const prefill=i<domains;
      const label=prefill ? "128 卡预填充" : attention+" 卡 Attention · "+(128-attention)+" 卡 FFN";
      const tiles=range(0,31,1).map(j=>'<i class="'+(prefill?"prefill":j<attention/4?"attention":"ffn")+'"></i>').join("");
      return '<div class="domain"><strong>超节点 '+(i+1)+' · '+(prefill?"Prefill":"Decode")+'</strong><div class="tiles" aria-hidden="true">'+tiles+'</div><small>'+label+'</small></div>';
    }).join("");
    return '<div class="topology"><div class="module gateway">全局路由 · Request / KV-aware Routing</div><div class="domains">'+nodes+'</div>'
      +'<p class="key"><i class="prefill"></i>Prefill <i class="attention"></i>Attention <i class="ffn"></i>FFN / Expert · 每格 4 卡</p></div>';
  }

  function routeDiagram(chosen) {
    const xs=[16,139,262,385,508,631];
    const box=(x,y,w,h,text,cls="node")=>"<rect class='"+cls+"' x='"+x+"' y='"+y+"' width='"+w+"' height='"+h+"' rx='5'/>"
      +"<text x='"+(x+w/2)+"' y='"+(y+h/2+4)+"' text-anchor='middle'>"+text+"</text>";
    const dense=["输入 Input","Attention","Dense FFN","输出 Output"].map((label,i)=>
      box(16+187*i,29,160,36,label)).join("");
    const denseLinks=Array.from({length:3},(_,i)=>"<path class='flow' d='M"+(176+187*i)+" 47H"+(203+187*i)+"'/>").join("");
    const experts=xs.map((x,i)=>box(x,161,105,44,"专家 "+(i+1),chosen.includes(i+1)?"chosen":"idle")).join("");
    const paths=xs.map((x,i)=>{
      const active=chosen.includes(i+1);
      return "<path class='"+(active?"picked":"muted")+"' d='M376 125V143H"+(x+52)+"V161'/>"
        +(active?"<path class='picked' d='M"+(x+52)+" 205V226H376V245'/>":"");
    }).join("");
    return "<svg class='model-map' viewBox='0 0 754 298' role='img' aria-label='Dense 固定执行路径；MoE 的两条激活路径指向专家 "+chosen.join(" 与 ")+"'>"
      +"<text x='16' y='18'>Dense · 固定计算路径</text>"+denseLinks+dense
      +"<text x='16' y='98'>MoE · 按 Token 选择专家</text>"+paths
      +box(291,97,170,28,"Router · Top-2","control")+experts
      +box(281,245,190,36,"按权重聚合 Combine","chosen")+"</svg>";
  }

  function lifetimeDiagram(steps, rows) {
    const stepList=steps.map(step=>'<div class="step">'+step+'</div>').join("");
    const cells=rows.map(([label,values],i)=>'<div class="state-label">'+label+'</div>'+values.map((v,j)=>
      '<div class="life-cell '+(v?"live tone-"+i:"empty")+(v===2?" transient":"")+'" title="'+label+' · '+steps[j]+' · '+(v===2?"步内读取":v?"可用":"无")+'"><span class="sr-only">'+(v?"可用":"无")+'</span></div>').join("")).join("");
    return '<div class="lifetime" aria-label="按执行步骤显示数据存活区间"><div></div>'+stepList+cells+'</div>'
      +'<p class="key">实色 · 跨步骤保留　条纹 · 仅步内可用</p>';
  }

  function comparisonBars(title, values, unit, extra) {
    const max=Math.max(...values.map((v,i)=>v+(extra?.[i]||0)));
    const bars=values.map((v,i)=>'<div class="compare-row"><span>'+["Dense","MoE"][i]+'</span><div class="track"><i class="prefill" style="width:'+100*v/max+'%"></i>'
      +(extra?'<i class="attention" style="width:'+100*extra[i]/max+'%"></i>':'')+'</div><strong>'+number(v+(extra?.[i]||0))+' '+unit+'</strong></div>').join("");
    return '<div class="comparison"><strong>'+title+'</strong>'+bars+(extra?'<p class="key"><i class="prefill"></i>Backbone <i class="attention"></i>N-gram 表</p>':'')+'</div>';
  }

  function rlLayout(cards) {
    const pools=[
      ["采样 Rollout",cards,"prefill"],
      ["训练 Training",9216-cards,"attention"],
      ["评分 Reward",1024,"ffn"],
    ];
    const boxes=pools.map(([label,count,color])=>'<div class="module '+color+'">'+label+'<br><strong>'+number(count)+' 卡</strong></div>').join("");
    const segment=pools.map(([label,count,color])=>'<i class="'+color+'" style="width:'+100*count/10240+'%" title="'+label+' '+number(count)+' 卡"></i>').join("");
    return '<div class="rl-layout"><div class="module gateway">全局编排 · RL Orchestrator</div><div class="pool-row">'+boxes+'</div>'
      +'<div class="module gateway">轨迹缓冲 Trajectory Buffer · 权重回传至 Rollout</div>'
      +'<div class="track" aria-label="采样 '+cards+' 卡，训练 '+(9216-cards)+' 卡，评分 1024 卡">'+segment+'</div></div>';
  }

  function timingSummary(p) {
    if (view==="rl") {
      const readings = [
        ["同步完成时间", number(p.sync)+" s"],
        ["理想异步时间", number(p.async)+" s"],
        ["理想加速比", number(p.sync/p.async)+"×"],
      ];
      return '<dl class="rl-readings">'+readings.map(([label,value]) =>
        '<div><dt>'+label+'</dt><dd>'+value+'</dd></div>').join("")+'</dl>';
    }
    return '<p class="timing">同步 <strong>'+number(p.sync)+' s</strong>　理想异步 <strong>'+number(p.async)+' s</strong>　理想加速 <strong>'+number(p.sync/p.async)+'×</strong></p>';
  }

  function taskDiagram(events, pass) {
    const steps=[["用户任务 · 修复回归","Task"],...events];
    const graph=steps.map(([label,role],i)=>'<li><span>'+role+'</span><strong class="module '+(role==="GPU / NPU"?"prefill":role==="Sandbox"?"attention":i===steps.length-1?(pass?"prefill":"error"):"gateway")+'">'+label+'</strong></li>').join("");
    return '<ol class="task-path">'+graph+'</ol><p class="timing">模型调用 '+events.filter(v=>v[1]==="GPU / NPU").length+' 次　测试 '+events.filter(v=>v[1]==="Sandbox").length+' 次　文件读取 1 次</p>';
  }

  function latencyBreakdown(t) {
    return '<div class="track" aria-label="模型 '+number(t.model)+' 秒，工具 '+number(t.tool)+' 秒">'
      +'<i class="prefill" style="width:'+100*t.model/t.total+'%"></i><i class="attention" style="width:'+100*t.tool/t.total+'%"></i></div>'
      +'<p class="key"><i class="prefill"></i>模型 '+number(t.model)+' s <i class="attention"></i>工具 '+number(t.tool)+' s　合计 '+number(t.total)+' s</p>';
  }

  function timeline(p, rollout, training, refit=0) {
    const comparison = view==="rl";
    const [rolloutColor, trainingColor] = comparison ? ["#318675","#506AA4"] : palette;
    const rows = [
      ["同步 Rollout", p.stages.map((_,i)=>[(rollout+training)*i,rollout,"R"+(i+1),rolloutColor])],
      ["同步 Training",p.stages.map((_,i)=>[(rollout+training)*i+rollout,training,"T"+(i+1),trainingColor])],
      ["异步 Rollout",p.stages.map((s,i)=>[s.ready-rollout,rollout,"R"+(i+1),rolloutColor])],
      ["异步 Training",p.stages.map((s,i)=>[s.start,s.end-s.start,"T"+(i+1),trainingColor])],
    ];
    if (refit>0) {
      for (const index of [1,3]) {
        rows[index][1] = rows[index][1].flatMap(([start,duration,name,color])=>[
          [start,duration-refit,name,color],[start+duration-refit,refit,"同步",palette[2]],
        ]);
      }
    }
    const x0 = comparison ? 96 : 130;
    const x1 = comparison ? 740 : 715;
    const x=t=>x0+(x1-x0)*t/p.sync;
    const bars=rows.map(([title,blocks],i)=>{
      const y=comparison ? [35,69,148,182][i] : 10+i*32;
      const lane=comparison ? (i%2===0 ? "Rollout" : "Training") : title;
      return "<text class='rl-lane' x='6' y='"+(y+(comparison?19:16))+"'>"+lane+"</text>"+blocks.map(([start,duration,name,color])=>{
        const width=x(duration)-x(0);
        const rectWidth=comparison ? Math.max(0,width-1) : width;
        return "<rect x='"+x(start)+"' y='"+y+"' width='"+rectWidth+"' height='"+(comparison?27:19)+"' rx='"+(comparison?2:0)+"' fill='"+color+"'><title>"+name+" "+number(start)+"–"+number(start+duration)+" s</title></rect>"
          +(width>(comparison?20:24) ? "<text class='bar-label' x='"+x(start+duration/2)+"' y='"+(y+(comparison?18:14))+"' text-anchor='middle'>"+name+"</text>" : "");
      }).join("");
    }).join("");
    if (comparison) {
      const ticks = [0,1,2,3,4].map(i=>{
        const t = p.sync*i/4;
        return "<text class='rl-axis' x='"+x(t)+"' y='246' text-anchor='middle'>"+t.toFixed(1)+"s</text>";
      }).join("");
      return "<div class='legend rl-legend'><span><i style='background:"+rolloutColor+"'></i>Rollout</span><span><i style='background:"+trainingColor+"'></i>Training</span></div>"
        +"<svg class='rl-timeline' viewBox='0 0 764 256' role='img' aria-label='同步与理想异步 RL 的 Rollout、Training 共用时间轴'>"
        +"<text class='rl-mode' x='6' y='21'>Synchronous RL</text><text class='rl-mode' x='6' y='134'>Ideal Asynchronous RL</text>"
        +bars+"<path d='M"+x0+" 227H"+x1+"' stroke='#999'/>"+ticks+"</svg>";
    }
    return "<svg viewBox='0 0 754 162' role='img' aria-label='同一时间轴上的同步和异步 RL 执行'>"+bars
      +"<text x='130' y='150'>0 s</text><text x='715' y='150' text-anchor='end'>"+number(p.sync)+" s</text></svg>";
  }
}

