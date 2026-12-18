"use strict";
// Reproduce the worked examples with node structure.js.
const labs = {
  search: ["想象轨迹与批处理", [
    ["候选 M",16,1,32],["预测步数 H",16,1,32],["并行槽位 B",8,1,32],
    ["搜索轮数 R",2,1,5],["每批耗时 (ms)",1,0.5,4,0.5]
  ], ([m,h,b,r,t]) => {
    const waves=Math.ceil(m/b), depth=r*h*waves;
    return [`每轮采样 ${m} 条 → 逐步更新 → 选优并更新分布 × ${r} 轮`,
      trajectories(m,h)+'<g transform="translate(0 206) scale(.62 .65)">'+grid(m,h,(i,j)=>Math.floor(i/b)%2)+'</g>',
      {"状态转移":r*m*h,"每步批次":waves,"串行批次":depth,"推演耗时":depth*t+" ms"},
      "上图为一轮候选，绿色为累计代价最小的轨迹，橙点只提交第一步。下图一行一条轨迹，一列一步。交替色区分相邻批次，右侧为同一候选的累计代价，最长条对应本轮最大值。固定每批耗时，尾批不打折，未计采样、排序和调度。"];
  }],
  space:["时空注意力的可见范围",[
    ["注意力",["全连接","空间后接时间"]],["时间位置 T",8,1,16],["每帧位置 S",16,1,32]
  ],([kind,t,s])=>{
    const n=t*s, full=n*n, split=n*(s+t), i0=Math.floor(t/2),j0=Math.floor(s/2);
    return [kind?`帧内 ${s} 个键 → 同一位置跨 ${t} 帧`:`每个查询 → 全部 ${n} 个键`,
      grid(t,s,(i,j)=>i===i0&&j===j0?2:!kind||i===i0?0:j===j0?1:3),
      {"视频 token":n,"查询与键配对":kind?split:full,"全连接 ÷ 当前":(kind?full/split:1).toFixed(2)+" ×"},
      "纵向为时间，横向为展开的空间位置。橙色查询自身也可见。蓝色为第一层直接读取，绿色为第二层沿时间读取的位置。两层各计一次自身，忽略因果掩码。"];
  }],
  cache:["动作专家的权重与前缀读取",[
    ["KV 头数",4,1,8],["前缀长度",1024,128,4096,128],["动作步数",50,10,100,5],
    ["有效 HBM 带宽 (GB/s)",80,40,240,5],["单轮预算 (ms)",8,2,16]
  ],([k,p,h,b,t])=>{
    const kv=2*12*p*k*128*2/1e6, total=600+kv, need=total/t;
    return [`12 层 × ${k} 个 KV 头 → ${h} 个动作查询 + 1 个本体查询共享前缀`,
      bars([["权重",600],["前缀 KV",kv],["预算可读",b*t]],Math.max(total,b*t),true),
      {"前缀 KV":kv.toFixed(2)+" MB","所需带宽":need.toFixed(2)+" GB/s","读取下界":(total/b).toFixed(2)+" ms","预算差额":(b*t-total).toFixed(2)+" MB","线性层":(0.6*(h+1)).toFixed(1)+" GFLOPs"},
      "每轮从 HBM 读一次 BF16 权重和完整前缀，头维 128。上条为两项之和，下条为预算容量。正差额只表明这两项可以读完。"];
  }],
  joint:["世界与动作的联合注意力",[
    ["求值路径",["每轮联合","先联合再仅更新动作","仅动作"]],["动作 A",50,10,100,5],
    ["世界 V",200,0,400,10],["总轮数 N",10,1,20],["联合轮数上限",2,1,20]
  ],([kind,a,v,n,limit])=>{
    const j=kind===0?n:kind===1?Math.min(n,limit):0;
    const aa=n*a*a,av=j*2*a*v,vv=j*v*v;
    return [`联合 ${j} 轮 → 纯动作 ${n-j} 轮`,
      bars([["动作内部",aa],["双向交互",av],["世界内部",vv]],Math.max(aa,av,vv)),
      {"总配对":aa+av+vv,"相对纯动作":((aa+av+vv)/aa).toFixed(2)+" ×","世界参与轮数":j},
      "横条为所有轮次累计的配对数，共用零点与尺度。纯动作阶段不再读取世界键，忽略前缀。联合轮数上限仅用于分阶段路径。"];
  }]
};
function trajectories(m,h){
  // A deterministic 1-D example, independent of the timing model.
  const paths=Array.from({length:m},(_,i)=>{
    let pos=0,cost=0;
    const points=[[28,141]];
    for(let t=1;t<=h;t++){
      const action=(.4+1.2*((i*7)%m+.5)/m+.18*Math.sin(i+t))/h;
      pos+=action;
      cost+=(1-pos)**2+.1*action**2;
      points.push([28+420*t/h,141-60*pos]);
    }
    return {cost,points,i};
  });
  paths.sort((a,b)=>b.cost-a.cost);
  const best=paths.at(-1);
  return '<path d="M28 32V141H449M28 81H448" fill="none" stroke="#a1b1ba" stroke-dasharray="4 3"/>'+
    '<g fill="#264256" font-size="16"><text x="8" y="17">位置　最佳 #'+(best.i+1)+'　累计代价 '+best.cost.toFixed(3)+'</text><text x="6" y="86">1</text><text x="6" y="146">0</text><text x="195" y="162">未来步 1–'+h+'</text><text x="0" y="192">批次分组 · 每行一条轨迹</text><text x="312" y="192">代价 0–'+paths[0].cost.toFixed(2)+'</text></g>'+
    paths.map(p=>'<rect x="312" y="'+(206+117*p.i/m)+'" width="'+166*p.cost/paths[0].cost+'" height="'+(117/m-1)+'" fill="'+(p===best?'#00725a':'#b6cedf')+'"><title>候选 '+(p.i+1)+' · 代价 '+p.cost.toFixed(3)+'</title></rect>').join('')+
    paths.map(p=>'<polyline points="'+p.points.join(' ')+'" fill="none" stroke="'+(p===best?'#00725a':'#b6cedf')+'" stroke-width="'+(p===best?3:1.2)+'"><title>#'+(p.i+1)+' · '+p.cost.toFixed(3)+'</title></polyline>').join('')+
    '<circle cx="'+best.points[1][0]+'" cy="'+best.points[1][1]+'" r="5" fill="#cb6613"/>';
}
function grid(m,n,color){
  let cells="";
  for(let i=0;i<m;i++)for(let j=0;j<n;j++)
    cells+=`<rect x="${j*480/n}" y="${i*180/m}" width="${480/n-1}" height="${180/m-1}" fill="${["#3979a4","#55ab94","#e48a36","#e8eef3"][color(i,j)]}"/>`;
  return cells;
}
function bars(rows,max,stack=false){
  return rows.map(([name,v],i)=>{
    const width=v*330/max, x=stack&&i===1?rows[0][1]*330/max:0;
    const y=stack?(i===2?102:40):i*60+4;
    return `<text x="0" y="${stack?i*62+23:y+24}" font-size="17" fill="#24354b">${name} ${+v.toFixed(2)}</text><rect x="${150+x}" y="${y}" width="${width}" height="32" rx="2" fill="${["#3979a4","#55ab94","#d88b42"][i]}"/>`;
  }).join("");
}
if(typeof document==="undefined"){
  const assert=require("node:assert/strict");
  function read(key,overrides={}){
    const [,fields,calc]=labs[key];
    return Object.values(calc(fields.map(([,d],i)=>overrides[i]??(Array.isArray(d)?0:d)))[2]);
  }
  assert.deepEqual(read("search"),[512,2,64,"64 ms"]);
  assert.equal(read("search",{0:17})[2],96);
  assert.equal(read("space",{0:1})[1],3072);
  assert.equal(read("cache")[4],"30.6 GFLOPs");
  assert.equal(read("cache")[1],"78.15 GB/s");
  assert.equal(read("cache",{0:8})[3],"-10.33 MB");
  assert.deepEqual(read("joint"),[625000,"25.00 ×",10]);
  assert.equal(read("joint",{0:1})[0],145000);
  for(const key of Object.keys(labs))console.log(key,read(key));
}else{
  const $=s=>document.querySelector(s);
  const [title,fields,calc]=Object.hasOwn(labs,location.hash.slice(1))?labs[location.hash.slice(1)]:labs.search;
  $("h3").textContent=document.title=title;
  const form=$("form");
  form.innerHTML=fields.map(([label,d,min,max,step=1])=>`<label>${label}${Array.isArray(d)?
    '<select>'+d.map((x,i)=>`<option value="${i}">${x}</option>`).join("")+'</select>':
    `<output class="reading"></output><input type="range" min="${min}" max="${max}" step="${step}" value="${d}">`}</label>`).join("");
  function update(){
    const values=Array.from(form.querySelectorAll("input,select"),el=>{
      if(el.type==="range")el.previousElementSibling.value=el.value;
      return Number(el.value);
    });
    const [path,diagram,metrics,note]=calc(values);
    $("#path").textContent=path;
    if(calc===labs.search[2])$("svg").setAttribute('viewBox','0 0 480 326');
    $("svg").innerHTML=diagram;
    $("svg").setAttribute("aria-label",path);
    $("#values").innerHTML=Object.entries(metrics).map(([k,v])=>`<div>${k}<strong>${v}</strong></div>`).join("");
    $("small").textContent=note;
  }
  form.oninput=update;
  form.onreset=()=>setTimeout(update,0);
  update();
  new ResizeObserver(()=>{if(window.frameElement)window.frameElement.height=document.body.offsetHeight+6;}).observe(document.body);
  window.onhashchange=()=>location.reload();
}
