"use strict";
const main=document.querySelector("main"), integer=main.dataset.mode==="integer";
const el=id=>document.getElementById(id), view=el("view");
const width=[4,8], lens=[8,16,32,64,128,256], sizes=[8,16,32,64,128];
const bits=[10,12,14,16,18,20,22,24], spikes=[1,2,4,8,16,32,64];
const params=integer ? {
  pc:["并行通道 PC",[8,16,32,64],64,"路"],k:["累加长度 AL",lens,128,"项"],
  l:["本地深度 LSL",[2,4,8,16,32],16,"行"], bx:["输入位宽",width,8,"bit"],
  bw:["权重位宽",width,8,"bit"],s:["权重切片",[1,2,4],2,"bit"],
  p:["每拍输入",[1,2,4,8],2,"bit"]
} : {
  fmt:["元素格式",Object.keys(formats),"MXFP4"],
  pattern:["输入分布",["spread","uniform","cancel"],"spread"],
  B:["归约块长",sizes,32,"项"],bits:["块内累加器",bits,14,"bit"],
  outlier:["首项激活",spikes,16,""]
};
const names={spread:"分段衰减",uniform:"均匀",cancel:"成对抵消",MXINT4:"MXINT4（教学扩展）",MXINT6:"MXINT6（教学扩展）"};
const cfg={};
function reset(){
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
  cfg[t.id]=t.type==="range"?params[t.id][1][+t.value]:t.value;
  render();
};
el("reset").onclick=reset;
const f=n=>Number(n.toPrecision(5)).toString();
const readings=map=>`<div class="readings">${Object.entries(map).map(([a,b])=>`<div><small>${a}</small><strong>${b}</strong></div>`).join("")}</div>`;
const table=(titles,rows)=>`<table><tr>${titles.map(t=>`<th>${t}</th>`).join("")}</tr>${rows.map(([active,...row])=>`<tr class="${active?'active':''}">${row.map(c=>`<td>${c}</td>`).join("")}</tr>`).join("")}</table>`;
const colors=["#177b69","#bf5e19","#4568ac"];
function chart(title,axis,xs,lines,selected,hist=false) {
  const w=Math.max(230,view.clientWidth-2), n=xs.length;
  const top=Math.max(0.001,...Object.values(lines).flat())*1.08;
  const x=i=>55+(w-79)*(i+0.5)/n, y=v=>148-130*v/top;
  const read=i=>axis+" "+xs[i]+" · "+Object.entries(lines).map(([k,a])=>k+" "+f(a[i])).join(" / ");
  const tick=Math.ceil(n*34/(w-70));
  let svg=[0,0.5,1].map(a=>`<path d="M51 ${y(a*top)} H${w-5}" stroke="#d9e2e6"/><text x="47" y="${y(a*top)+4}" text-anchor="end">${Number((a*top).toPrecision(3))}</text>`).join("");
  const index=Math.max(0,xs.indexOf(selected));
  svg+=`<path d="M${x(index)} 10V150" stroke="#648a9a" stroke-dasharray="3 3"/>`;
  xs.forEach((v,i)=>{if(i%tick===0)svg+=`<text x="${x(i)}" y="166" text-anchor="middle">${v}</text>`});
  const bar=(w-79)/n*.78;
  Object.values(lines).forEach((a,j)=>{
    const c=colors[j];
    if(!hist)svg+=`<polyline fill="none" stroke="${c}" stroke-width="2.3" points="${a.map((v,i)=>x(i)+","+y(v)).join(" ")}"/>`;
    svg+=a.map((v,i)=>{
      const attr=`fill="${c}" tabindex="0" aria-label="${read(i)}" data-note="${read(i)}"`;
      return hist ? `<rect x="${x(i)-bar/2}" y="${y(v)}" width="${bar}" height="${148-y(v)}" ${attr}/>`:
        `<circle cx="${x(i)}" cy="${y(v)}" r="${i===index?5:3.5}" ${attr}/>`;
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
  <small>每拍最多 ${budget} 个位乘积，按整 Bank 分配，可同时启用 ${a.active}/${c.pc} 个。忽略树、端口、布线与时钟变化。</small>
  ${chart("并行资源（千个）","输入 bit/拍",ps,{"局部乘法器":series("units").map(v=>v/1000),"位乘积":series("gates").map(v=>v/1000)},c.p)}
  ${chart("精确累加器（bit）","点积长度",lens,{"补码":lens.map(k=>macro({...c,k}).signed),"无符号":lens.map(k=>macro({...c,k}).unsigned)},c.k)}`;
}
function floatingView(c) {
  const a=dot(c), b=a.blocks[0], mx=c.fmt.startsWith("MX");
  const hist={};let zero=0;
  for(const block of a.blocks)for(const v of block.products){
    if(v===0){zero++;continue}
    const e=Math.floor(Math.log2(Math.abs(v*block.scale)));
    hist[e]=(hist[e]||0)+1;
  }
  const keys=Object.keys(hist).map(Number);
  const xs=Array.from({length:Math.max(...keys)-Math.min(...keys)+1},(_,i)=>Math.min(...keys)+i);
  const error=d=>d.rel??d.err;
  const curve=(key,vs,format=c.fmt)=>vs.map(v=>error(dot({...c,fmt:format,[key]:v})));
  const rows=b.products.map((v,i)=>({v,i})).filter(({v})=>v!==0).slice(0,4);
  const label=a.rel===null?"绝对误差":"相对误差（%）";
  const compare=c.fmt==='MXINT8'?'MXFP4':'MXINT8';
  const lines=(key,vs)=>({[c.fmt]:curve(key,vs),[compare]:curve(key,vs,compare)});
  const plane=v=>Math.floor(Math.abs(v)*2**13).toString(2).padStart(14,"0");
  return `<div class="input">128 pairs → ${128/c.B} × ${c.B} · ${c.fmt}</div>
    <div class="arrows">↓</div><div class="banks"><div>${c.fmt.includes("INT")?"Fixed point":"FP multiply"}<br>${formats[c.fmt][0]} bit</div><div>Align<br>${a.frac} frac bits</div><div>Accumulate<br>${c.bits} bit</div></div>
    <div class="arrows">↓</div><div class="scale">首块 · ${mx?("激活尺度 "+b.sx+" × 权重尺度 "+b.sw):"无块尺度"} → 跨块求和</div>
    <small>${mx?(c.B===32&&!["MXINT4","MXINT6"].includes(c.fmt)?"标准块长":"教学扩展"):"块长仅改变归约分组"} · 权重 ${a.effective} bit/元素，含 ${mx?8/c.B:0} bit 尺度。</small>
    ${readings({"FP32":a.ref.toFixed(4),"量化后宽累加":a.ideal.toFixed(4),"定宽累加":a.result.toFixed(4),[label]:f(error(a))})}
    ${table(["格式","bit/元素","点积","误差"+(a.rel===null?"":" %")],Object.keys(formats).map(fmt=>{
      const d=dot({...c,fmt});return [fmt===c.fmt,fmt,d.effective,f(d.result),f(error(d))];
    }))}
    <small>MXINT4、MXINT6 为教学扩展。表中误差与曲线均相对 FP32 参考，参考为零时用绝对误差。</small>
    ${keys.length?chart("乘积首位指数分布（项）","恢复尺度后的指数",xs,{"非零乘积":xs.map(k=>hist[k]||0)},Math.max(...keys),true):""}
    <small>量化后零乘积 ${zero} 项，不计入直方图。</small>
    <h4>首块非零乘积 · 对齐与舍入</h4>
    <small>参考指数 ${b.E}，网格间隔 ${f(b.step)}。每项上行为移位前，下行为对齐后。仅显示绝对值的前 14 位，下行首列位权为 2 的 ${b.E} 次方，橙色为舍弃区。</small>
    ${rows.length ? table(["项","右移","移位前 / 后","舍入值"],rows.map(({v,i})=>{
       const before=plane(v/2**Math.floor(Math.log2(Math.abs(v)))), z=plane(v/2**b.E),cut=a.frac+1;
       return [false,i,b.E-Math.floor(Math.log2(Math.abs(v))),"<code>"+before+"<br>"+z.slice(0,cut)+"<b>"+z.slice(cut)+"</b></code>",f(b.aligned[i]*b.step)];
    })) : "<p>这一块的乘积全为零，跳过移位。</p>"}
    ${chart(label,"累加器 bit",bits,lines("bits",bits),c.bits)}
    ${chart(label,"块长（项）",sizes,lines("B",sizes),c.B)}
    ${chart(label,"首项激活",spikes,lines("outlier",spikes),c.outlier)}
    <small>调整首项会同时改变 FP32 分母。靠近抵消点时，结合绝对误差判断。当前绝对误差 ${f(a.err)}。</small>`;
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
  view.innerHTML=integer?integerView(cfg):floatingView(cfg);
}
reset();
let last=0;
new ResizeObserver(()=>{
  if(last!==view.clientWidth){last=view.clientWidth;render()}
  if(window.frameElement) window.frameElement.style.height=main.offsetHeight+6+"px";
}).observe(main);
