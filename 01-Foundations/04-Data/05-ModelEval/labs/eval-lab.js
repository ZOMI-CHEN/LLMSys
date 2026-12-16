const labs={
  training:["训练 Loss 与多维能力", [["数学专项数据（%）",0,80,30],["Checkpoint",0,20,8]]],
  scheduler:["异步评测的预算与发现延迟", [["全量间隔（Checkpoint）",1,20,10],["服务能力（M token / 间隔）",[1,2,4,8],8],["报警阈值（标准差）",1,4,2]]],
  irt:["自适应评测与题目难度", [["潜在能力 θ",-4,4,0,.1]]],
  sampling:["采样、验证与 Token 预算", [["单次正确率（%）",1,99,35],["候选数 k",1,32,8],["每候选预算（Token）",[256,512,1024],512],["有正确候选时选对（%）",0,100,80]]],
  needle:["长上下文样本构造", [["模型",["50B Dense","500B-A40 MoE"],"500B-A40 MoE"],["总长度（Ki token）",[32,128,256,1024],128],["中心深度（%）",0,100,50],["目标数量",[1,3,5],1]]],
  horizon:["专家用时与成功概率", [["专家用时（分钟）",1,240,60]]],
  chain:["长任务中的错误累积", [["单步成功率（%）",90,100,98,.1],["必要步骤",1,200,50],["零失败测试次数",[100,1000,3000,10000],100]]]
};
const key=location.hash.slice(1) in labs?location.hash.slice(1):'training';
const [title,fields]=labs[key];
document.querySelector('h3').textContent=title;
const controls=document.querySelector('#controls'), plot=document.querySelector('#plot'), out=document.querySelector('output');
const colors=['#008c81','#3569b4','#bc691d','#7c649d'];
const inputs=fields.map(([name,min,max,init,step])=>{
  const label=document.createElement('label');label.append(name);
  const choices=Array.isArray(min), el=document.createElement(choices?'select':'input');
  if(choices){for(const v of min)el.add(new Option(v,v));el.value=max;}
  else {el.type='range';el.min=min;el.max=max;el.step=step||1;el.value=init;}
  label.append(el);controls.append(label);el.oninput=render;return el;
});
function chart(labels,fn,x0,x1,y0,y1,xName,yName,mark,log=false){
  const left=55,right=620,top=26,bottom=162;
  const xp=x=>left+(right-left)*(x-x0)/(x1-x0),yp=y=>bottom-(bottom-top)*(y-y0)/(y1-y0);
  let svg='<svg viewBox="0 0 640 212" role="img" aria-label="'+yName+'"><g font-family="system-ui" font-size="12" fill="#445663">';
  svg+='<text x="8" y="16">'+yName+'</text>';
  for(let i=0;i<=4;i++){
    const y=y0+(y1-y0)*i/4,x=x0+(x1-x0)*i/4;
    svg+='<path stroke="#d9e2e5" d="M55 '+yp(y)+' H620"/><text x="48" text-anchor="end" y="'+(yp(y)+4)+'">'+Number(y.toFixed(2))+'</text><text text-anchor="middle" x="'+xp(x)+'" y="181">'+Number((log?2**x:x).toFixed(1))+'</text>';
  }
  svg+='<text text-anchor="middle" x="337" y="204">'+xName+'</text><path stroke="#899aa5" stroke-dasharray="4 4" d="M'+xp(mark)+' 26 V162"/>';
  for(const [j,label] of labels.entries()){
    const pts=Array.from({length:161},(_,i)=>{const x=x0+(x1-x0)*i/160;return xp(x)+','+yp(fn(x,j))}).join(' ');
    svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="3" points="'+pts+'"/><circle fill="'+colors[j]+'" r="4" cx="'+xp(mark)+'" cy="'+yp(fn(mark,j))+'"><title>'+label+' '+fn(mark,j).toFixed(2)+'</title></circle>';
  }
  plot.insertAdjacentHTML('beforeend',svg+'</g></svg><div class="legend">'+labels.map((v,j)=>'<span style="color:'+colors[j]+'">● '+v+'</span>').join('')+'</div>');
}
function render(){
  let [a,b,c,d]=inputs.map(el=>isNaN(Number(el.value))?el.value:Number(el.value));
  plot.replaceChildren();let note='';
  if(key==='training'){
    const s=training(b,a/100), scores=['数学','代码','通用'];
    out.textContent='数学配比 '+a+'% · CKPT-'+b+' ｜ Loss '+s[0].toFixed(3)+' ｜ '+scores.map((l,j)=>l+' '+s[j+1].toFixed(1)).join(' ｜ ');
    if(b>0){
      const prev=training(b-1,a/100);
      out.textContent+=' ｜ 边际增益（分/等算力间隔）'+scores.map((l,j)=>l+' '+(s[j+1]-prev[j+1]).toFixed(2)).join('、');
    }
    chart(['训练 Loss'],x=>training(x,a/100)[0],0,20,1,5,'Checkpoint','交叉熵（nat/token）',b);
    chart(scores,(x,j)=>training(x,a/100)[j+1],0,20,0,100,'Checkpoint','能力分数',b);
    note='教学响应函数。配比超过 30% 后，通用任务从第四个间隔后承担随时间增加的遗忘项。';
  }else if(key==='scheduler'){
    const grid=schedule.grid[b], r=grid[a-1], rate=schedule.falseAlarm[c];
    const at=x=>grid[Math.round(x)-1];
    out.textContent='全量 '+r.full+' 次 ｜ 输出 '+(r.tokens/1e6).toFixed(3)+' M ｜ 节省 '+(100*(1-r.tokens/409600000)).toFixed(3)+'% ｜ 平均等待 '+r.wait.toFixed(2)+'，含排队与执行 '+r.delay.toFixed(3)+' 个间隔 ｜ 末次结果滞后 '+r.lag.toFixed(3)+' 个间隔';
    chart(['总输出量'],x=>at(x).tokens/1e6,1,20,0,420,'全量评测间隔（取整）','生成量（M token）',a);
    chart(['等待下次全量','等待至结果返回'],(x,j)=>at(x)[j?'delay':'wait'],1,20,0,Math.ceil(Math.max(...grid.map(v=>v.delay))),'全量评测间隔（取整）','平均发现延迟（间隔）',a);
    note='无回归时，轻量探针单次误报率 '+(100*rate).toFixed(3)+'%，预计误报 '+((100-r.full)*rate).toFixed(2)+' 次。每次追加全量还需 '+((100-r.full)*rate*4.096).toFixed(3)+' M token（期望合计，未计入上图队列）。';
  }else if(key==='irt'){
    const p=(x,j)=>sigmoid(1.5*(x-[-2,0,2][j])), labels=['简单题','中等题','困难题'];
    out.textContent='θ = '+a+' ｜ '+labels.map((l,j)=>l+' '+(100*p(a,j)).toFixed(1)+'%').join(' ｜ ');
    chart(labels,(x,j)=>100*p(x,j),-4,4,0,100,'潜在能力 θ','正确概率（%）',a);
    chart(labels,(x,j)=>2.25*p(x,j)*(1-p(x,j)),-4,4,0,.6,'潜在能力 θ','Fisher 信息',a);
    note='固定区分度 1.5。概率斜率最大的地方对应信息峰值。';
  }else if(key==='sampling'){
    const p=a/100, s=sampling(p,b);
    out.textContent='p = '+p+' ｜ k = '+b+' ｜ Pass@k '+(100*s[0]).toFixed(2)+'% ｜ Pass^k '+(100*s[1]).toFixed(3)+'% ｜ 交付成功 '+(100*delivery(p,b,d/100)).toFixed(2)+'% ｜ 验证 '+b+' 条 ｜ 输出上限 '+(b*c).toLocaleString()+' Token';
    chart(['至少一次成功','次次成功','均匀随机选一条','选择后交付'],(x,j)=>100*(j===3?delivery(p,Math.round(x),d/100):j===2?p:sampling(p,Math.round(x))[j]),1,32,0,100,'独立候选数 k（取整）','成功概率（%）',b);
    note='允许拒绝交付，拒绝计失败。各 k 共用同一个条件选对率。提高单候选预算仅改变成本上限，预算对质量的实际影响需运行评测。';
  }else if(key==='needle'){
    const dense=a==='50B Dense',limit=dense?256:1024;
    inputs[1].querySelectorAll('option').forEach(o=>o.disabled=Number(o.value)>limit);
    if(b>limit){b=limit;inputs[1].value=b;}
    const L=b*1024,pos=needlePositions(L,c/100,d);
    out.textContent=a+' ｜ '+(dense?'64 层 · 48 GDN + 16 GQA':'48 层 DSA · 256 路由专家选 16 + 1 共享')+' ｜ 设计上限 '+limit+' Ki token ｜ 当前 Prefill 算子小计 '+prefillPF[dense?'dense':'moe'][b].toFixed(2)+' PFLOP';
    const grid=document.createElement('div');grid.className='grid';
    for(let i=0;i<100;i++){const cell=document.createElement('i');if(pos.some(v=>Math.floor(100*v/L)===i))cell.className='hit';grid.append(cell);}
    plot.append(grid);
    const costs=Object.entries(prefillPF[dense?'dense':'moe']);
    const axisMax=dense?50:150;
    let bars='<svg viewBox="0 0 640 '+(44+costs.length*36)+'" role="img" aria-label="不同输入长度的 Prefill 算子小计"><text x="2" y="18" font-size="15">Prefill 算子小计（PFLOP，batch = 1）</text>';
    costs.forEach(([length,cost],j)=>{
      const y=32+36*j, width=425*cost/axisMax;
      bars+='<text x="3" y="'+(y+16)+'" font-size="14">'+length+' Ki</text><rect x="90" y="'+y+'" width="'+width+'" height="20" fill="'+(Number(length)===b?colors[0]:'#b7c9d8')+'"/><text x="'+(99+width)+'" y="'+(y+16)+'" font-size="14">'+cost.toFixed(2)+'</text>';
    });
    plot.insertAdjacentHTML('beforeend',bars+'</svg>');
    note='Token 0 → '+(L-1).toLocaleString()+' ｜ 绿色为目标槽位，灰色为干扰。中心深度 '+c+'% ｜ 目标位置 '+pos.map(v=>v.toLocaleString()).join('、')+'。';
  }else if(key==='horizon'){
    out.textContent='专家 '+a+' 分钟 ｜ '+horizons.map(([l,t,u])=>l+' '+(100*horizon(a,t,u)).toFixed(1)+'%').join(' ｜ ');
    chart(horizons.map(row=>row[0]),(x,j)=>100*horizon(2**x,...horizons[j].slice(1)),0,8,0,100,'专家用时（分钟，对数刻度）','拟合成功概率（%）',Math.log2(a));
    note='METR Horizon v1.1，基于官方发布的两个阈值恢复 logistic 曲线。';
  }else{
    const p=a/100;out.textContent='单步 '+a+'% ｜ '+b+' 步全成功 '+(100*p**b).toFixed(2)+'% ｜ 每步可独立重试一次 '+(100*(1-(1-p)**2)**b).toFixed(2)+'%';
    chart(['当前设定','99%','95%','当前设定 + 一次重试'],(x,j)=>100*[p,.99,.95,1-(1-p)**2][j]**Math.round(x),0,200,0,100,'任务执行步骤','全程成功概率（%）',b);
    out.textContent+=' ｜ '+c+' 次零失败，上界 '+(100*upper(c)).toFixed(3)+'%';
    chart(['单侧 95% 上界','0.1% 目标'],(x,j)=>j?.1:100*upper(2**x),Math.log2(100),Math.log2(10000),0,3,'独立测试次数（对数刻度）','失败率（%）',Math.log2(c),true);
    note='第二幅图假定各次测试独立同分布。第一幅图假定步骤独立，失败可完全检测，重试前可无损复位。';
  }
  document.querySelector('small').textContent=note;
  if(window.frameElement)window.frameElement.style.height=(document.querySelector('main').offsetHeight+4)+'px';
}
render();new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=(document.querySelector('main').offsetHeight+4)+'px'}).observe(document.querySelector('main'));
