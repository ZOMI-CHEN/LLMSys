"use strict";
const main=document.querySelector("main"), integer=main.dataset.mode==="integer";
const dotMode=main.dataset.mode==="dot";
const el=id=>document.getElementById(id), view=el("view");
const width=[4,8], lens=[8,16,32,64,128,256], sizes=[8,16,32,64,128];
const params=integer ? {
  pc:["并行通道 PC",[8,16,32,64],64,"路"],k:["累加长度 AL",lens,128,"项"],
  l:["本地深度 LSL",[2,4,8,16,32],16,"行"], bx:["输入位宽",width,8,"bit"],
  bw:["权重位宽",width,8,"bit"],s:["权重切片",[1,2,4],2,"bit"],
  p:["每拍输入",[1,2,4,8],2,"bit"]
} : {
  pattern:dotMode
    ? ["输入样例",["exact","tie","act","normal","weight","grad"],"exact"]
    : ["输入分布",["act","normal","weight","grad"],"act"],
  ...(dotMode ? {} : {
    mode:["比较条件",["mixed","matched"],"mixed"],
    mx:["MXFP8 元素",["E4M3","E5M2"],"E4M3"]
  }),
  policy:["MX 尺度",["ocp","cover"],"ocp"],
  round:["舍入",["rne","away"],"rne"],
  B:["分块长度",sizes,32,"项"],
  outlier:["激活 X[20]",[0,1,2,4,8,16,18,31.9,32,64],18,""],
  ...(dotMode ? {
    source:["源数据",["fp8","raw"],"fp8"],
    bits:["块和寄存器",[12,14,16,18,19,20,21,22,24],20,"bit"]
  } : {})
};
const names={normal:"标准正态",act:"激活 · 两处异常值",weight:"权重形态",grad:"梯度 · 宽动态范围",
  exact:"例一 · 精确转换",tie:"例二 · 中点舍入",raw:"原值",fp8:"先转 FP8 E4M3",
  mixed:"整段实数 / 分块 E8M0",matched:"同块长、同用 E8M0",
  ocp:"OCP §6.3",cover:"向上覆盖",rne:"最近偶数 RNE",away:"最近中点远离零"};
let picked=20,axis="lin";
const cfg={};
let showCodes=false,showAll=false;
function reset(){
  picked=dotMode?0:20;axis="lin";showCodes=false;showAll=false;
  el("controls").innerHTML=Object.entries(params).map(([id,[title,values,def,unit]])=>{
    cfg[id]=def;
    const control=unit===undefined ?
      `<select id="${id}">${values.map(v=>`<option value="${v}" ${def===v?'selected':''}>${names[v]||v}</option>`).join("")}</select>` :
      `<output class="reading" id="val-${id}"></output><input type="range" id="${id}" min="0" max="${values.length-1}" value="${values.indexOf(def)}">`;
    return `<label>${title}${control}</label>`;
  }).join("");
  render();
}
el("controls").oninput=({target:t})=>{
  if(t.id==="pattern")picked=t.value==="act"?20:t.value==="tie"?1:0;
  cfg[t.id]=t.type==="range"?params[t.id][1][+t.value]:t.value;
  render();
};
el("reset").onclick=reset;
const f=n=>Number(n.toPrecision(5)).toString();
const readings=map=>`<div class="readings">${Object.entries(map).map(([a,b])=>`<div><small>${a}</small><strong>${b}</strong></div>`).join("")}</div>`;
const table=(titles,rows)=>`<table><tr>${titles.map(t=>`<th>${t}</th>`).join("")}</tr>${rows.map(([active,...row])=>`<tr class="${active?'active':''}">${row.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
const colors=["#177b69","#bf5e19","#4568ac"];
function chart(title,axis,xs,lines,selected) {
  const w=Math.max(230,view.clientWidth-2), n=xs.length;
  const top=Math.max(0.001,...Object.values(lines).flat())*1.08;
  const x=i=>55+(w-79)*(i+0.5)/n, y=v=>148-130*v/top;
  const read=i=>axis+" "+xs[i]+" · "+Object.entries(lines).map(([k,a])=>k+" "+f(a[i])).join(" / ");
  const tick=Math.ceil(n*34/(w-70));
  let svg=[0,0.5,1].map(a=>`<path d="M51 ${y(a*top)} H${w-5}" stroke="#d9e2e6"/><text x="47" y="${y(a*top)+4}" text-anchor="end">${Number((a*top).toPrecision(3))}</text>`).join("");
  const index=Math.max(0,xs.indexOf(selected));
  svg+=`<path d="M${x(index)} 10V150" stroke="#648a9a" stroke-dasharray="3 3"/>`;
  xs.forEach((v,i)=>{if(i%tick===0)svg+=`<text x="${x(i)}" y="166" text-anchor="middle">${v}</text>`});
  Object.values(lines).forEach((a,j)=>{
    const c=colors[j];
    svg+=`<polyline fill="none" stroke="${c}" stroke-width="2.3" points="${a.map((v,i)=>x(i)+","+y(v)).join(" ")}"/>`;
    svg+=a.map((v,i)=>{
      const attr=`fill="${c}" tabindex="0" aria-label="${read(i)}" data-note="${read(i)}"`;
      return `<circle cx="${x(i)}" cy="${y(v)}" r="${i===index?5:3.5}" ${attr}/>`;
    }).join("");
  });
  return `<div class="chart"><h4>${title}</h4><div class="legend">${Object.keys(lines).map((t,j)=>`<span style="color:${colors[j]}">● ${t}</span>`).join("")}</div><svg viewBox="0 0 ${w} 175" aria-label="${title}">${svg}</svg><small>横轴 · ${axis}（等距档位）</small><div class="hint">${read(index)}</div></div>`;
}
function hint(e){
  const t=e.target;
  if(t.dataset.note)t.closest(".chart").querySelector(".hint").textContent=t.dataset.note;
}
view.onmouseover=view.onfocusin=hint;
function integerView(c){
  const a=macro(c), ps=[1,2,4,8].filter(v=>v<=c.bx);
  const [x,w]=vectors(c.k,c.bx,c.bw), steps=trace(x,w,c.bx,c.bw,c.p,c.s);
  const series=key=>ps.map(p=>macro({...c,p})[key]);
  const arrows='<div class="arrows"><span>↓</span><span>↓</span><span>↓</span></div>';
  return `<div class="input">Input broadcast · ${c.k} × ${c.p} bit/cycle</div>${arrows}
  <div class="banks">${[1,2,c.pc].map(i=>`<div>Bank ${i===c.pc?"… ":""}${i}<div class="cells">${"<i></i>".repeat(a.slices)}</div>${c.l} × ${c.k}<br>${a.slices} × ${c.s} bit</div>`).join("")}</div>
  ${arrows}<div class="acc">${c.pc} × (Adder tree + ${a.signed}-bit accumulator)</div>
  ${readings({"权重容量":a.kib+" KiB","输入周期":a.cycles+" 拍","MAC/cycle":a.mac,"500 MHz":a.peak+" TOPS","局部乘法器":a.units,"位乘积数/拍":a.gates})}
  <h4>输入位编号 · 每格一拍</h4>${ps.map(p=>`<div class="row">${p===c.p?'▶ ':''}${p}b<div class="strip">${Array.from({length:c.bx/p},(_,i)=>`<span>${p===1?i:i*p+"–"+(i*p+p-1)}</span>`).join("")}</div></div>`).join("")}
  <small>紫色格含符号位。以下为 Bank 1 首行，直接点积 ${x.reduce((a,v,i)=>a+v*w[i],0)}。</small>
  ${table(["周期","首片通道和","合并值 Q","累加值"],steps.map(({t,sums,q,acc},i)=>[false,i,sums[0],q,acc]))}
  ${chart("吞吐（TOPS）","输入 bit/拍",ps,{"全部 Bank":series('peak'),"固定位乘积预算":series('limited')},c.p)}
  <small>受限曲线每拍最多 ${budget} 个位乘积，按整 Bank 分配，可同时启用 ${a.active}/${c.pc} 个。忽略树、端口、布线与时钟变化。</small>
  <div class="hint">每片通道树 · ${Array.from({length:Math.log2(c.k)+1},(_,i)=>c.k/2**i).join(" → ")} 项<br>
  首拍各片通道和 · ${steps[0].sums.join("，")}（从低到高）</div>`;
}
function render(){
  if(integer){
    cfg.p=Math.min(cfg.p,cfg.bx);
    el("p").max=Math.log2(cfg.bx);el("p").value=Math.log2(cfg.p);
  }
  for(const [id,[,,def,unit]] of Object.entries(params))if(unit!==undefined){
    const t=cfg[id]+" "+unit;
    el("val-"+id).textContent=t;el(id).setAttribute("aria-valuetext",t);
  }
  if(integer)view.innerHTML=integerView(cfg);
  else{
    el("outlier").closest("label").hidden=cfg.pattern!=="act";
    if(!dotMode)bareGrid();
    view.innerHTML=floatingView(cfg);
  }
}
let last=0;
new ResizeObserver(()=>{
  if(last!==view.clientWidth){last=view.clientWidth;render()}
  if(window.frameElement) window.frameElement.style.height=main.offsetHeight+6+"px";
}).observe(main);

function levels(fmt,scale=1){
  if(fmt==="INT8")return Array.from({length:255},(_,i)=>(i-127)*scale);
  const pos=grids[fmt].map(v=>v*scale);
  return [...pos.slice(1).reverse().map(v=>-v),...pos];
}
function lattice(rows,radius,log=false,marker=null,center=0){
  const width=Math.max(225,view.clientWidth), h=34*rows.length+27;
  const left=64, span=width-left-28;
  const pos=v=>left+span*(log?(Math.log2(v)+16)/32:(1+(v-center)/radius)/2);
  const ticks=log?[-16,-8,0,8,16]:width<340?[-1,0,1]:[-1,-.5,0,.5,1];
  const label=v=>log?"2^"+v:Number((center+v*radius).toPrecision(3));
  const axisTicks=ticks.map(v=>{
    const x=pos(log?2**v:center+v*radius);
    return `<path d="M${x} 5 V${h-22}" stroke="#d9e2e6"/><text x="${x}" y="${h-6}" text-anchor="middle">${label(v)}</text>`;
  });
  const lines=rows.map(([name,values,color],i)=>{
    const y=18+i*34;
    const path=values.filter(v=>log?v>=2**-16&&v<=2**16:Math.abs(v-center)<=radius)
      .map(v=>`M${pos(v).toFixed(2)} ${y-10}v20`).join("");
    return `<text x="0" y="${y+4}">${name}</text><path stroke="${color}" d="${path}"/>`;
  });
  const guide=marker===null?"":`<path d="M${pos(marker)} 2 V${h-22}" stroke="#bc3427" stroke-width="2"/>`;
  return `<svg viewBox="0 0 ${width} ${h}" role="img" aria-label="可表示值的格点">${axisTicks.join("")+lines.join("")+guide}</svg>`;
}
const palette=["#1d4e89","#0c6b6b","#9a5708","#524491","#18704d"];
function bareGrid(){
  const log=axis==="log", zoom=axis==="zoom";
  el("bare").innerHTML=`<div class="choice"><button data-axis="lin" aria-pressed="${axis==="lin"}">线性 · −2 到 2</button>
    <button data-axis="zoom" aria-pressed="${zoom}">放大 · 1 到 1.5</button>
    <button data-axis="log" aria-pressed="${log}">对数 · 正数</button></div>
    ${lattice([["E4M3",levels("E4M3"),palette[0]],["E5M2",levels("E5M2"),palette[1]],["MXINT8",levels("INT8",1/64),palette[4]]],zoom ? .25 : 2,log,null,zoom ? 1.25 : 0)}
    <small>一条竖线代表一个可精确表示的值。此处 FP8 无外部缩放，MXINT8 尺度固定为 1。</small>`;
  el("bare").onclick=e=>{
    if(!e.target.dataset.axis)return;
    axis=e.target.dataset.axis;bareGrid();
    el("bare").querySelector('[aria-pressed="true"]').focus({preventScroll:true});
  };
}
function byteView(n,fields){
  return `<span class="byte">${(n&255).toString(2).padStart(8,"0").split("").map((v,i)=>`<i class="${fields[i]}">${v}</i>`).join("")}</span>`;
}
function heat(c,d){
  const vmax=Math.max(...d.packs.map(p=>p.max))||1;
  const peak=Math.max(...d.x.map(Math.abs))||1;
  const rows=[["输入 X",d.x],...(showAll?d.packs:d.packs.slice(3)).map(p=>[p.fmt,p.error])];
  return rows.map(([name,vals],r)=>`<div class="heatrow"><b>${name}</b><div class="map">${vals.map((v,i)=>{
    const intensity=Math.sqrt(Math.abs(v)/(r?vmax:peak));
    const color=r?"177,65,24":v<0?"50,102,175":"22,124,90";
    const note=`${name}[${i}]  ${f(v)}`;
    return `<button type="button" class="px ${i===picked?'on':''} ${i%c.B===0?'start':''}" data-idx="${i}"
      title="${note}" aria-label="${note}" tabindex="${r===0&&i===picked?0:-1}"
      style="background:rgba(${color},${.045+.95*intensity})"></button>`;
  }).join("")}</div></div>`).join("");
}
function floatingView(c){
  const d=compare(c),i=picked,a=d.packs[4];
  const labels={act:"激活 X[20] 可调，X[90] 固定为 −12。其余元素由标准差 0.6 的正态分布生成。",normal:"标准正态，固定种子 20261013。",weight:"小幅正态样本，标准差 0.02。",grad:"绝对值在 10⁻⁶ 到 10 之间按对数均匀分布，符号随机。",exact:"X = [1.5, 0.5, −1, 0.25]，W = [0.5, −1, 1.5, 2]，其余补零。",tie:"X = [16, 0.125]，W = [0, 1]。点积只保留第二项，其余补零。"};
  const note=`<small>${labels[c.pattern]} ${c.B===32?"":"非 32 项为分组对照。"}${c.source==="fp8"?"先将两路转为 E4M3，以下误差均从转换后算起。":""}</small>`;
  const pick=`<label class="pick">元素位置 <output>${i}</output><input type="range" id="pick" min="0" max="127" value="${i}"></label>`;
  if(dotMode)return `${note}${pick}<section id="detail">${dotDetail(c,d)}</section>`;
  const metric=v=>view.clientWidth<410?Number(v.toPrecision(3)).toString():f(v);
  const metrics=d.packs.map(p=>[p===a,p.fmt,p.db===Infinity?"∞":p.db===null?"—":p.db.toFixed(2),metric(p.rmse),metric(p.max),p.sat]);
  return `${note}
    <h4>同一组 128 个数</h4>
    ${table(["格式","QSNR / dB","RMSE","最大误差","越界数"],metrics)}
    <small>${c.mode==="mixed"?"前三行用整段实数尺度，后两行共用同一种选尺度规则。":"各行按相同块长、E8M0 与舍入方式计算。对应的 FP8 和整数行会与 MX 行重合。"}越界数只计缩放后超出有限范围的值。</small>
    <div class="experiment-heading"><h4>输入与绝对误差</h4><button id="formats" aria-expanded="${showAll}">${showAll?"只看 MX":"显示五种格式"}</button></div>
    <small>输入绿正蓝负，误差越大橙色越深。点击格子或拖动滑条查看同一位置。</small>
    ${heat(c,d)}${pick}
    <section id="detail">${codeDetail(c,d)}</section>`;
}
const fmtScale=z=>z.byte===null?f(z.scale):`2<sup>${z.byte-127}</sup>`;
function codeDetail(c,d){
  const i=picked, g=Math.floor(i/c.B), a=d.packs[4];
  const block=p=>p.blocks[Math.floor(i/p.B)];
  const x=d.x.slice(g*c.B,(g+1)*c.B);
  const crest=measure(x,x).crest;
  const focus=block(a);
  const fields={E4M3:"seeeemmm",E5M2:"seeeeemm"};
  const range=focus.peak?focus.peak*1.08:1;
  const live=d.packs.map((p,j)=>[p.fmt,levels(p.integer?"INT8":p.base,block(p).step),palette[j]]);
  return `<div class="hint">X[${i}] = ${f(d.x[i])}　·　块 ${g}　·　峰值因子 ${crest===null?"未定义":f(crest)}　·　MXINT8 步长 ${f(focus.step)}</div>
    <details ${showCodes?"open":""}><summary>查看五种编码与缩放后的格点</summary>
    <div class="codes">${d.packs.map(p=>{
      const z=block(p);
      return `<div><b>${p.fmt}</b>${byteView(p.codes[i],fields[p.base]||"siiiiiii")}<span>${p.integer&&z.byte!==null?"÷ 64 ":""}× ${fmtScale(z)} → ${f(p.rec[i])}</span></div>`;
    }).join("")}</div>
    <small>深灰为符号，蓝色为指数，橙色为尾数，绿色为补码其余位。分块整数码先除以 64 再乘尺度。</small>
    <div class="scale">E8M0　${byteView(focus.byte,"eeeeeeee")}　${fmtScale(focus)}　·　q = ${a.codes[i]}</div>
    ${lattice(live,range,false,d.x[i])}
    <small>红线是原值，五行格点都已乘回各自尺度。横轴取当前块的数值窗口。</small></details>`;
}
function dotDetail(c,d){
  const i=picked,g=Math.floor(i/c.B),a=d.packs[4],b=d.weights;
  const row=d.rows[g], overflow=d.rows.filter(r=>r.sum!==r.stored).length;
  const operand=(label,v,p)=>`<div><b>${label}[${i}]</b>
    ${c.source==="fp8"?byteView(fpCode(v,"E4M3",c.round),"seeeemmm"):""}
    <span>${f(v)} ÷ ${f(p.blocks[g].step)} → q = ${p.codes[i]}</span></div>`;
  return `<div class="codes">${operand("X",d.x[i],a)}${operand("W",d.w[i],b)}</div>
    <div class="input">块 ${g}　·　量化码相乘　${a.codes[i]} × ${b.codes[i]} = ${row.products[i%c.B]}</div>
    <div class="arrows">↓</div>
    <div class="scale">${c.B} 项归约得到 ${row.sum}　·　指数 ${a.blocks[g].byte-127} + (${b.blocks[g].byte-127}) − 12 = ${row.e}</div>
    ${table(["块","X 尺度","写入值","指数","恢复值","累计"],d.rows.map((r,j)=>[j===g,j,fmtScale(a.blocks[j]),r.stored+(r.sum!==r.stored?"*":""),r.e,f(r.partial),f(r.y)]))}
    ${readings({"FP32 参考":f(d.ref),"精确块和恢复":f(d.wide),"限宽后点积":f(d.y),"溢出块":overflow})}
    <small>块内先精确求和，写入 ${c.bits} 位补码寄存器时限幅（*）。恢复尺度后用双精度相加。权重和激活分别量化。FP32 参考在每次乘、加后分别舍入。</small>`;
}
function selectPosition(i,focus=false){
  picked=Math.min(127,Math.max(0,i));
  el("detail").innerHTML=(dotMode?dotDetail:codeDetail)(cfg,compare(cfg));
  el("pick").value=picked;
  view.querySelector(".pick output").value=picked;
  if(dotMode)return;
  for(const cell of view.querySelectorAll(".px.on")){
    cell.classList.remove("on");cell.tabIndex=-1;
  }
  for(const cell of view.querySelectorAll(`.px[data-idx="${picked}"]`))cell.classList.add("on");
  const active=view.querySelector(".px.on");
  active.tabIndex=0;
  if(focus)active.focus({preventScroll:true});
}
if(!integer){
  view.oninput=e=>{if(e.target.id==="pick")selectPosition(+e.target.value)};
  view.addEventListener("toggle",e=>{
    if(e.target.matches("details")&&e.target.isConnected)showCodes=e.target.open;
  },true);
  view.onclick=e=>{
    if(e.target.id==="formats"){
      showAll=!showAll;
      render();
      el("formats").focus({preventScroll:true});
    }else if(e.target.matches(".px"))selectPosition(+e.target.dataset.idx,true);
  };
  view.onkeydown=e=>{
    if(!e.target.matches(".px"))return;
    const step=getComputedStyle(e.target.parentElement).gridTemplateColumns.split(" ").length;
    const delta={ArrowLeft:-1,ArrowRight:1,ArrowUp:-step,ArrowDown:step}[e.key];
    if(delta){e.preventDefault();selectPosition(picked+delta,true)}
  };
}
reset();
