"use strict";
const q = s => document.querySelector(s);
const plotColors = ["#147e75","#3773a6","#a96621","#895392"];
const fmt = (v,n=2) => v.toLocaleString("en-US",{maximumFractionDigits:n});
const track = (label, f) => ({label, f});
const stages = ["读取","解码","质量分析","VLM 标注","写入"];
const labs = {
  corpus: {
    title:"从原始字节到可抽样的 Token", controls:[
      {label:"原始语料", unit:"TB", min:20, max:200, initial:100},
      {label:"正文提取保留率", unit:"%", min:40, max:80, initial:60},
      {label:"清洗保留率", unit:"%", min:60, max:95, initial:85},
      {label:"去重保留率", unit:"%", min:50, max:90, initial:75},
      {label:"质量筛选保留率", unit:"%", min:25, max:75, initial:50},
      {label:"分词密度", unit:"B/Token", stops:[3,4,5], initial:4}
    ],
    run(tb,e,c,u,s,b){
      const d=corpus(tb,e,c,u,s,b);
      return {read:fmt(d.tokens,3)+" T Token；按标称 Backbone 计，每参数 "+fmt(d.tokens*20,1)+"（Dense） / "+fmt(d.tokens*2,1)+"（MoE）", path:d.stages.map((v,i)=>["原始","提取","清洗","去重","筛选"][i]+" "+fmt(v,3)+" TB"),x:"末级质量保留率（%）",y:"语料（T Token）",max:100,at:s,curves:[3,4,5].map(n=>track(n+" B/token",x=>corpus(tb,e,c,u,x,n).tokens)),note:"曲线扫描末级保留率。上方读数按所选平均字节数计算。"};
    }
  },
  lsh:{title:"128 行签名如何分带",controls:[
      {label:"Band 数", stops:[8,16,32,64], initial:16},
      {label:"Jaccard 相似度", min:0.4, max:0.9, step:0.001, initial:0.8}
    ],
    run(b,s){return {read:fmt(b)+" 带 × "+128/b+" 行；候选概率 "+fmt(candidate(s,b)*100)+"%；半数候选点 "+fmt(medianSimilarity(b),3),path:[0.5,0.7,0.9].map(x=>"s = "+x+" → "+fmt(100*candidate(x,b))+"%"),x:"Jaccard 相似度",y:"候选概率（%）",max:1,at:s,curves:[8,16,32,64].map(n=>track(n+" × "+128/n,x=>100*candidate(x,n))),note:"竖线为当前相似度，各交点对应同一签名预算下的四种候选策略。"};}
  },
  cost: {
    title:"教师标注回放：复核多少页才能满足质量约束？",
    controls:[
      {label:"复核预算", unit:"%", min:0, max:100, initial:25},
      {label:"复核 / 轻量评分成本", unit:"倍", stops:[10,30,100], initial:100}
    ],
    run(p,r) {
      const m=qualityAudit.curve[p], n=qualityAudit.size;
      const reviewed=Math.round(p*n/100);
      const cost=x=>routing(100*Math.round(x*n/100)/n,r);
      return {
        read:"复核 "+reviewed+" / "+n+" 页 · 误删 "+fmt(m.frr)+"% · 误留 "+fmt(m.far)+"%",
        path:["全量复核成本占比 "+fmt(cost(p))+"%","整体保留 "+fmt(m.coverage)+"%",".com 正例保留 "+fmt(m.domainRecall)+"%", "学科词切片保住 "+m.subjectHits+" / "+qualityAudit.subjectTotal+" 个正例"],
        x:"复核预算（%）",y:"错误率 / 相对成本（%）",max:100,at:p,
        curves:[track("误删 FRR",x=>qualityAudit.curve[Math.round(x)].frr),
          track("误留 FAR",x=>qualityAudit.curve[Math.round(x)].far),
          track("相对成本",cost),track("错误率上限",()=>10)],
        note:"质量来自留出网页的教师分数回放；成本采用所选单位成本比。虚线标出当前复核预算。"
      };
    }
  },
  cache: {
    title:"潜变量缓存何时回本",
    controls:[
      {label:"每个片段读取次数",unit:"次",min:1,max:16,initial:4},
      {label:"在线编码单次成本",min:1,max:12,initial:6},
      {label:"读取缓存单次成本",min:1,max:12,initial:2},
      {label:"首次写入成本",min:1,max:20,initial:8}
    ],
    run(e,encode,read,write) {
      const threshold=encode>read?Math.floor((encode+write)/(encode-read))+1:null;
      return {read:threshold?"第 "+threshold+" 次读取起缓存成本更低":"当前读缓存成本达到或超过在线编码成本",
        path:["在线 "+e*encode,"预计算与写入 "+(encode+write),"重复读取 "+e*read,"缓存合计 "+(encode+write+e*read)],
        min:1,max:16,at:e,x:"片段读取次数",y:"累计成本（统一成本单位）",
        curves:[track("在线编码",x=>x*encode),track("缓存后读取",x=>encode+write+x*read)],
        note:"每个工作点对应整次读取，连线辅助阅读。两种方案共同的下游训练成本已约去。"};
    }
  },
  video:{title:"RGB 帧栈与 VAE 潜变量",controls:[
      {label:"片段时长", unit:"s", min:1, max:10, initial:5},
      {label:"帧率", unit:"FPS", min:12, max:30, initial:24},
      {label:"画面高度", unit:"px", stops:[480,720,1080], initial:720},
      {label:"时间压缩倍率", unit:"倍", stops:[2,4,8], initial:4},
      {label:"单轴空间倍率", unit:"倍", stops:[4,8,16], initial:8},
      {label:"潜变量通道数", stops:[8,16,32], initial:16}
    ],
    run(t,f,h,rt,rs,c){const d=latent(t,f,h,rt,rs,c);return {volume:d,read:"RGB "+fmt(d.rgb/1e6)+" MB → Latent "+fmt(d.bytes/1e6)+" MB（"+fmt(d.rgb/d.bytes)+" 倍）",path:[d.frames+" × "+h+" × "+d.width+" × 3  UINT8","VAE → "+d.grid.join(" × ")+" × "+c+"  BF16",fmt(d.sites)+" 个时空位置"],x:"片段时长（s）",y:"潜变量体积（MB）",max:10,at:t,curves:[2,4,8].map(n=>track("时间 "+n+"×",x=>latent(x,f,h,n,rs,c).bytes/1e6)),note:"规则网格按各轴向上取整。真实因果 VAE 的首帧处理、编码文件压缩和后续 patchify 另计。"};}
  },
  clock:{title:"动作错位的空间代价",controls:[
      {label:"运动速度", unit:"m/s", stops:[0.1,0.5,1], initial:0.5},
      {label:"时间偏差", unit:"ms", min:0, max:100, initial:60}
    ],
    run(v,t){return {read:"位置错位 "+fmt(displacement(v,t))+" mm",path:["观测基准 0 mm","滞后 "+t+" ms","对应位移 "+fmt(v*t)+" mm"],x:"时间偏差（ms）",y:"位移误差（mm）",max:100,at:t,curves:[0.1,0.5,1].map(n=>track(n+" m/s",x=>displacement(n,x))),note:"匀速直线运动；夹爪开合等离散事件需要按动作生效时刻检查。"};}
  },
  workers:{title:"异构流水线的瓶颈迁移",controls:[
      {label:"VLM Worker 数", min:1, max:8, initial:1},
      {label:"质量筛选通过率", unit:"%", stops:[25,50,100], initial:100}
    ],
    run(w,keepPercent){const d=capacity(w,keepPercent/100);return {read:"原始输入 "+fmt(d.raw)+" clips/s；成品 "+fmt(d.out)+" clips/s；百万输入 "+fmt(d.hours)+" h；瓶颈为"+stages[d.limit],path:d.rates.map((v,i)=>stages[i]+" "+fmt(v)),x:"VLM Worker 数",y:"原始输入（clips/s）",min:1,max:8,at:w,curves:[0.25,0.5,1].map(n=>track("保留 "+100*n+"%",x=>capacity(Math.floor(x),n).raw)),note:"阶段容量均折算为原始输入 clips/s。每个标注 Worker 处理 20 个留存片段/s。"};}
  },
};
function renderChart(d) {
  const canvas=q("#chart"), w=canvas.clientWidth, h=canvas.clientHeight, scale=window.devicePixelRatio||1;
  canvas.width=Math.round(w*scale);canvas.height=h*scale;
  const g=canvas.getContext("2d");g.scale(scale,scale);g.font="13px system-ui";
  const min=d.min||0, series=d.curves.map(curve=>Array.from({length:201},(_,i)=>curve.f(min+(d.max-min)*i/200)));
  const peak=Math.max(1,...series.flat()),left=54,right=w-17,top=31,bottom=h-45;
  const X=x=>left+(x-min)/(d.max-min)*(right-left),Y=y=>bottom-y/peak*(bottom-top);
  function segment(x,y,X,Y,color){g.beginPath();g.strokeStyle=color;g.moveTo(x,y);g.lineTo(X,Y);g.stroke();}
  g.fillStyle="#324e59";g.fillText(d.y,4,18);
  for(let i=0;i<=4;i++){const y=peak*i/4;segment(left,Y(y),right,Y(y),"#d4e0e2");g.fillText(fmt(y,1),3,Y(y)+4);}
  g.textAlign="center";
  for(let i=0;i<=4;i++){const x=min+(d.max-min)*i/4;g.fillText(fmt(x,2),X(x),bottom+18);}
  g.fillText(d.x,(left+right)/2,h-5);g.setLineDash([3,3]);segment(X(d.at),top,X(d.at),bottom,"#64748b");g.setLineDash([]);
  series.forEach((ys,j)=>{g.strokeStyle=plotColors[j];g.lineWidth=2;g.beginPath();ys.forEach((v,i)=>{const x=left+(right-left)*i/200;i?g.lineTo(x,Y(v)):g.moveTo(x,Y(v));});g.stroke();g.beginPath();g.fillStyle=plotColors[j];g.arc(X(d.at),Y(d.curves[j].f(d.at)),4,0,2*Math.PI);g.fill();});
  q("#legend").replaceChildren(...d.curves.map((c,i)=>{const s=document.createElement("span");s.style.color=plotColors[i];s.textContent="━ "+c.label;return s;}));
  canvas.setAttribute("aria-label",d.y+" 随 "+d.x+" 变化。"+d.read);
}
function drawVolumes(v) {
  const c=q("#grid");c.style.display="block";
  const w=c.clientWidth, h=130, dpi=window.devicePixelRatio||1;
  c.width=w*dpi;c.height=h*dpi;
  const g=c.getContext("2d");g.scale(dpi,dpi);
  function stack(cx, layers, rw, label, fill, stroke) {
    const n=Math.max(1,Math.min(9,Math.ceil(Math.log2(layers+1))));
    const rh=rw*0.47;
    for(let i=n-1;i>=0;i--){
      const x=cx-rw/2+i*3, y=78-rh-i*3;
      g.fillStyle=fill;g.fillRect(x,y,rw,rh);g.strokeStyle=stroke;g.strokeRect(x,y,rw,rh);
    }
    g.font="14px system-ui";g.textAlign="center";g.fillStyle="#243944";g.fillText(label,cx,106);
  }
  stack(w*.23,v.frames,Math.min(124,w*.25),"RGB · "+v.frames+" 帧","#dfedf3","#4784a3");
  stack(w*.76,v.grid[0],Math.min(94,w*.19),"Latent · "+v.grid[0]+" 层","#dbeee8","#388d7e");
  g.fillStyle="#354e5a";g.fillText("VAE →",w*.51,59);
}
const setup=labs[location.hash.slice(1)]||labs.corpus;
q("h3").textContent=setup.title;
const parameters = setup.controls.map(spec => addSlider(q("#controls"), spec, update));

function update() {
  const d = setup.run(...parameters.map(value => value()));
  q("#result").textContent = d.read;
  q("#note").textContent = d.note;
  q("#path").replaceChildren(...d.path.map(label => {
    const item = document.createElement("span");
    item.textContent = label;
    return item;
  }));
  renderChart(d);
  if (d.volume) drawVolumes(d.volume);
}
update();
new ResizeObserver(update).observe(q("main"));
