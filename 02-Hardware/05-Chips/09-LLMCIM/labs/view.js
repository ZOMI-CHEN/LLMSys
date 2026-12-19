const adc = location.search === "?adc";
const get = s=>document.querySelector(s);
const view = get("#view");
const range = (n,start=0)=>Array.from({length:n},(_,i)=>i+start);
const palette = ["#166ea8","#00806b","#9956b5","#cb540a"];
const speedLabel = x=>x.toFixed(Math.abs(x-1)<0.01?5:2);
const fmt = x=>x.toFixed(2);
const settings = memoryMode?memorySettings:blockMode?blockSettings:adc ? [
  ["ADC 位宽",[4,6,8],6,"bit"],["半量程 A / 16",sweep.scales,3.3,""],["阵列行数",[64,128,256,512],256,"行"]
] : [
  ["单个上投影",["50B Dense","500B-A40 单专家"],"50B Dense"],
  ["局部输入 M",range(128,1),1,"行"],["装入间隔 R",[...range(64,1),Infinity],Infinity,"次"],
  ["内部有效带宽",range(31,2),16,"TB/s"],["近存算力",range(20,1).map(i=>10*i),100,"TFLOP/s"],
  ["额外归约延迟",[...range(41).map(i=>i/20),...range(38,3)],0,"μs"],
  ["常规侧已缓存权重",range(101),0,"%"]
];
get("h3").textContent=document.title=memoryMode?"模型容量与权重路径":blockMode?"算子映射与异构执行":adc?"分块读出与量化误差":"驻留、装载与单次投影时间";
get("#controls").innerHTML=settings.map(([name,values,v,unit],i)=>
  '<label>'+name+(unit===undefined?'<select>'+values.map((s,j)=>'<option value="'+j+'">'+s+'</option>').join("")+'</select>':
  '<output class="reading"></output><input type="range" min="0" max="'+(values.length-1)+'" step="1">')+'</label>').join("");
const inputs = [...document.querySelectorAll("#controls input,#controls select")];
function reset(){
  inputs.forEach((el,i)=>el.value=settings[i][1].indexOf(settings[i][2]));
  render();
}
get("#reset").onclick=reset;
get("#controls").oninput=e=>{
  if(memoryMode && e.target===inputs[6]){
    presets[+inputs[6].value].forEach((v,j)=>inputs[j+7].value=settings[j+7][1].indexOf(v));
  }
  render();
};
if(!adc&&!blockMode){
  get("nav").innerHTML='<a href="?memory">模型容量与带宽</a>　<a href="?placement">单投影驻留与复用</a>';
}
const path = (...steps)=>'<div class="path">'+steps.map(s=>'<span>'+s.replace('<br>','<br><strong>')+'</strong></span>').join('<i>→</i>')+'</div>';
let plots;
function plot(title,xs,ys,names,at,options={}){
  const id=plots.length;
  plots.push({title,xs,ys,names,at,options});
  return '<section class="plot"><h4>'+title+'</h4><div id="p'+id+'"></div></section>';
}
function draw({title,xs,ys,names,at,options:o},id){
  const el=get("#p"+id), w=Math.max(205,el.clientWidth), h=id?158:215;
  const left=54,right=w-30, top=15, bottom=h-26;
  const lo=o.lo??0, hi=o.hi??Math.max(...ys.flat())*1.05;
  const x=v=>left+(right-left)*(v-xs[0])/(xs.at(-1)-xs[0]);
  const y=v=>bottom-(bottom-top)*(v-lo)/(hi-lo);
  const line=(a,b,c,d,color="#dbe6eb",dash="")=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
  const label=(a,b,t,align="middle")=>'<text x="'+a+'" y="'+b+'" text-anchor="'+align+'">'+t+'</text>';
  let body="";
  for(let j=0;j<=4;j++){
    const v=lo+(hi-lo)*j/4;
    body+=line(left,y(v),right,y(v))+label(left-5,y(v)+4,v>=10000?(v/1000).toFixed(0)+"k":+v.toPrecision(3),"end");
  }
  const ticks=o.ticks||[...new Set(range(w<440?3:5).map(j=>{
    const target=xs[0]+j*(xs.at(-1)-xs[0])/(w<440?2:4);
    return xs.reduce((a,b)=>Math.abs(b-target)<Math.abs(a-target)?b:a);
  }))];
  for(const t of ticks)body+=label(x(t),h-5,+t.toPrecision(5));
  if(o.limit && hi>=1)body+=line(left,y(1),right,y(1),"#b1353c","5 3");
  if(o.cross){
    const cx=x(o.cross);
    body+=line(cx,top,cx,bottom,"#b1353c","3 3")+label(cx+(cx>right-80?-4:4),top+10,"M ≈ "+fmt(o.cross),cx>right-80?"end":"start");
  }
  if(o.bounds)for(const t of o.bounds)body+=line(x(t),top,x(t),bottom,"#b1353c","4 3");
  if(at!=null)body+=line(x(xs[at]),top,x(xs[at]),bottom,"#536c7b","3 3");
  ys.forEach((vs,j)=>{
    const color=palette[j];
    if(o.hist){
      vs.forEach((v,i)=>body+=line(x(xs[i]),y(0),x(xs[i]),y(v),Math.abs(xs[i])>o.bound?"#ce5d3a":color).replace("<line ",'<line stroke-width="'+(right-left)/xs.length+'" '));
    }else{
      const points=vs.map((v,i)=>(o.step&&i?x(xs[i])+","+y(vs[i-1])+" ":"")+x(xs[i])+","+y(v)).join(" ");
      body+='<polyline points="'+points+'" stroke="'+color+'" stroke-width="'+(o.active===j?3:1.9)+'" fill="none"/>';
      if(at!=null)body+='<circle cx="'+x(xs[at])+'" cy="'+y(vs[at])+'" r="4" fill="'+color+'"/>';
    }
  });
  const legend=i=>names.map((n,j)=>'<span style="border-color:'+palette[j]+'">'+n+' '+(o.limit?speedLabel:fmt)(ys[j][i])+'</span>').join("");
  el.innerHTML='<svg width="'+w+'" height="'+h+'" role="img" aria-label="'+title+'">'+body+'</svg><div class="key"></div>';
  const key=el.lastElementChild, chart=el.firstElementChild;
  let cursor;
  function read(i){cursor=i;key.innerHTML='x = '+(+xs[i].toPrecision(5))+' '+legend(i)}
  chart.setAttribute('tabindex','0');
  chart.onkeydown=e=>{
    if(['ArrowLeft','ArrowRight'].includes(e.key)){
      e.preventDefault();read(Math.min(xs.length-1,Math.max(0,cursor+(e.key==='ArrowLeft'?-1:1))));
    }
  };
  chart.onpointermove=e=>{
    const pos=e.clientX-chart.getBoundingClientRect().left;
    read(xs.reduce((a,v,i)=>Math.abs(x(v)-pos)<Math.abs(x(xs[a])-pos)?i:a,0));
  };
  chart.onpointerleave=()=>read(at??Math.floor(xs.length/2));
  chart.onpointerleave();
}
function readout(bits,scale,rows){
  const data=sweep.adc[rows], values=data.error[bits], a=scale*Math.sqrt(sweep.reference_rows), step=a/(2**(bits-1)-1);
  const i=sweep.scales.indexOf(scale), best=values.indexOf(Math.min(...values));
  const bins=range(96).map(k=>2*k-95), xs=range(769).map(k=>k/4-96);
  // Match numpy.rint, including half-way samples.
  const quant=xs.map(x=>{
    const v=Math.abs(x)/step, k=Math.floor(v);
    const q=v-k===0.5 ? k+k%2 : Math.round(v);
    return Math.sign(x)*Math.min(a,q*step);
  });
  const blocks=sweep.dense.k/rows, finalScale=scale*Math.sqrt(sweep.dense.k);
  const stripes=range(blocks).map((_,j)=>'<span style="height:'+Math.round(10+rows/12)+'px;background:'+(j%2?'#147765':'#88c9bc')+'"></span>').join("");
  return path('6144 项<br>'+blocks+' 块 × '+rows+' 行','逐块 ADC<br>±'+fmt(a)+' · '+bits+' bit','浮点求和<br>128 × 256')+
    '<section><div style="display:grid;grid-template-columns:repeat(12,1fr);gap:2px" role="img" aria-label="'+blocks+' 块">'+stripes+'</div>'+
    '<small>每格 '+rows+' 行，沿 K 切成 '+blocks+' 块。每个输出转换 '+blocks+' 次，全批共 '+data.count.toLocaleString()+' 次。</small></section>'+
    '<p>相对误差 <b>'+fmt(values[i])+'%</b>，超量程比例 '+data.clip[i].toFixed(4)+'%，步长 '+step.toFixed(3)+'。本档扫描最低 <b>'+fmt(values[best])+'%</b>，对应 A / 16 = '+sweep.scales[best]+'。</p>'+
    '<div>理想延迟量化只转换 '+sweep.outputs.toLocaleString()+' 次。取独立半量程 '+fmt(finalScale)+'，误差 <b>'+fmt(sweep.delayed[bits][i])+'%</b>。横轴为量程系数，逐块乘 16，延迟乘 √6144。</div>'+
    plot("输出相对误差 (%) / 量程系数",sweep.scales,[...[4,6,8].map(b=>data.error[b]),sweep.delayed[bits]],["逐块 4 bit","逐块 6 bit","逐块 8 bit","延迟 "+bits+" bit"],i,{active:[4,6,8].indexOf(bits),ticks:[0.5,2,3,4,5,6]})+
    '<div class="pair">'+plot("样本占比 (%) / 部分和",bins,[data.hist.map(v=>100*v/data.count)],["比例"],null,{hist:true,bound:a})+
    plot("读出值 / 部分和",xs,[quant],["输出"],null,{lo:-96,hi:96,step:true,bounds:[-a,a]})+'</div>'+
    '<small>固定种子 57。直方图每箱宽 2，按箱中心标橙，区间外尾部省略。红虚线为量程边界，传输曲线按 0.25 间距采样。误差与超量程比例用全部样本计算。</small>';
}
function placement(model,m,r,bw,peak,reduce,cache){
  const s=model===settings[0][1][0]?sweep.dense:sweep.moe;
  const run=(a,b)=>timing(s,a,b,bw,peak,reduce,cache);
  const t=run(m,r), ms=range(128,1), rs=range(64,1);
  const intervals=[Infinity,4,1], names=["已就位","R=4","R=1"];
  if(!intervals.includes(r)){intervals.push(r);names.push("R="+r)}
  const curves=intervals.map(b=>ms.map(a=>run(a,b).speed));
  const index=intervals.indexOf(r), win=ms.filter(a=>curves[index][a-1]>1);
  const boundary=win.length?'M = '+win[0]+' 至 '+win.at(-1):'无';
  const max=Math.max(t.base,t.pim);
  const end=win.at(-1);
  const margin=a=>{
    const {base,pim}=run(a,r);
    return base-pim;
  };
  const cross=end && end<128 ? end+margin(end)/(margin(end)-margin(end+1)) : null;
  const bar=vals=>'<div class="bar">'+vals.map((v,i)=>'<span style="background:'+palette[i]+';width:'+v/max*100+'%"></span>').join("")+'</div>';
  return path('输入 '+m+' × '+s.k+'<br>'+fmt(t.x/1024)+' KiB','权重 '+s.k+' × '+s.n+'<br>'+fmt(t.w/2**20)+' MiB','输出 '+m+' × '+s.n+'<br>'+fmt(t.y/1024)+' KiB')+
    '<section><b>常规 '+fmt(t.base)+' μs</b> · 发射 2 + max(外存 '+fmt(t.baseRead)+', 计算 '+fmt(t.baseCompute)+')'+bar([2,t.base-2])+
    '<small>常规侧缓存 '+fmt(t.w*cache/100/2**20)+' MiB，仍需外读权重 '+fmt(t.w*(1-cache/100)/2**20)+' MiB。</small>'+
    '<b>近存 '+fmt(t.pim)+' μs</b> · 控制与 I/O '+fmt(6+t.io)+' + max(内部读取 '+fmt(t.read)+', 计算 '+fmt(t.compute)+') + 装载 '+fmt(t.load)+' + 归约 '+reduce+
    bar([6+t.io,Math.max(t.read,t.compute),t.load,reduce])+
    '<small>同一时间尺度。蓝色为发射或控制与 I/O，绿色为重叠阶段，紫色为摊销装载，橙色为额外归约。</small></section>'+
    '<p>归约预算 <b>'+t.budget.toFixed(6)+' μs</b>，扣除当前归约后时间差 <b>'+t.remaining.toFixed(6)+' μs</b>。正值表示近存更快。加速比 <b>'+speedLabel(t.speed)+'×</b>，当前 R 下扫描获益区间为 <b>'+boundary+'</b>。当前 M 下'+(isFinite(t.minReuse)?'至少复用 <b>'+t.minReuse+' 次</b>才有收益。':'即使常驻也无时间收益。')+'</p>'+
    plot("加速比 (×) / 局部行数 M",ms,curves,names,m-1,{active:index,limit:true,cross,hi:1.1*Math.max(1,...curves.flat())})+
    plot("加速比 (×) / 两次装载之间的调用次数 R",rs,[rs.map(b=>run(m,b).speed),rs.map(()=>run(m,Infinity).speed)],["摊销装载","已就位"],isFinite(r)?r-1:null,{limit:true,hi:Math.max(1.1,run(m,Infinity).speed*1.1)})+
    '<small>红虚线为等速线。常规算力 1 PFLOP/s，外部带宽 4 TB/s。单专家只计一次本地投影，M 是实际分到的行数。缓存命中部分免除外部权重读取，假设片上供数充足。已就位对应 R → ∞，第二张图用水平线表示。</small>';
}
function render(){
  plots=[];
  const values=inputs.map((el,i)=>{
    const [,options,,unit]=settings[i], v=options[+el.value];
    if(unit!==undefined){
      const label=v===Infinity?"已就位":v+" "+unit;
      el.previousElementSibling.textContent=label;
      el.setAttribute("aria-valuetext",label);
    }
    return v;
  });
  view.innerHTML=(memoryMode?storage:blockMode?blocks:adc?readout:placement)(...values);
  plots.forEach(draw);
}
get("#save").onclick=()=>{
  const svg=get("#p0 svg").cloneNode(true), w=+svg.getAttribute("width");
  const {title,names}=plots[0];
  const context=inputs.map((el,i)=>settings[i][0]+" "+(el.getAttribute("aria-valuetext")||el.selectedOptions[0].textContent));
  const extra=context.length*18;
  svg.setAttribute("xmlns","http://www.w3.org/2000/svg");
  svg.setAttribute("viewBox","0 -32 "+w+" "+(260+names.length*20+extra));
  svg.setAttribute("height",260+names.length*20+extra);
  svg.setAttribute("style","font:12px system-ui;background:white");
  svg.innerHTML+='<text x="6" y="-9">'+title+'</text>'+names.map((n,i)=>'<text x="6" y="'+(235+i*20)+'" fill="'+palette[i]+'">'+n+'</text>').join("");
  svg.innerHTML+=context.map((value,i)=>'<text x="6" y="'+(240+names.length*20+i*18)+'">'+value+'</text>').join("");
  const link=document.createElement("a");
  link.href=URL.createObjectURL(new Blob([svg.outerHTML],{type:"image/svg+xml"}));
  link.download=blockMode?"block.svg":memoryMode?"memory.svg":adc?"readout.svg":"placement.svg";link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
reset();
window.addEventListener("resize",()=>plots.forEach(draw));
new ResizeObserver(()=>{
  if(window.frameElement)window.frameElement.style.height=get("main").offsetHeight+5+"px";
}).observe(get("main"));
