'use strict';
const $=s=>document.querySelector(s), seq=n=>Array.from({length:n},(_,i)=>i),
 fmt=x=>Number(x.toFixed(4)), lengths=[0,512,536,1024,1048,1053,1536,2048,2077,3072,8192,32768,65536,131072,262144],
 blue='#2876db',green='#138966',orange='#dc732b';
const labs={
 ssd:['一个序列，两种执行方式',['块长',[2,4,8,16],1],['保留系数',[.5,.75,.9,.95,1],2],['观察输出位置',seq(16).map(i=>i+1),11]],
 delta:['一次修订会改掉哪些关联？',['键的夹角 (°)',seq(10).map(i=>10*i),6],['学习率',seq(21).map(i=>i/10),10],['修订次数',seq(8).map(i=>i+1),0]],
 patch:['同一段字节的两种切法',['固定块长',[2,4,8,16],1],['切分阈值 (bit)',seq(16).map(i=>(i+1)/2),7],['动态块长上限',[2,4,8,16],2]],
 jepa:['低预测误差能否保证可区分？',['编码尺度',seq(21).map(i=>i/10),10],['预测偏差',seq(11).map(i=>i/10),2]],
 capacity:['上下文长度与推理状态容量',['已有历史 (Token)',lengths,lengths.indexOf(1536)],['GQA 层数',[0,4,8,16,32,48,64],3],['矩阵精度 (bit)',[16,32],1]],
 roof:['同一块状态上做多少计算？',['并行写入秩',[1,2,4,8,16,32,64],2],['带宽 (TB/s)',[1,2,3,4,6,8],2],['峰值 (TFLOP/s)',[30,60,120,240,480],2]]
};
const mode=location.hash.slice(1)||'capacity',[title,...params]=labs[mode];
document.title=$('h3').textContent=title;
$('#controls').innerHTML=params.map(([name,a,i])=>'<label>'+name+'<output></output><input type="range" min="0" max="'+(a.length-1)+'" value="'+i+'"></label>').join('');
const inputs=[...document.querySelectorAll('input')],plot=$('#plot');
function chart(xs,series,max,unit,at,linear=false){
 const w= Math.max(220,plot.clientWidth),left=45,right=w-20,
 X=i=>left+(right-left)*(linear?xs[i]/xs.at(-1):i/(xs.length-1)),Y=y=>222-184*y/max;
 let svg='<svg viewBox="0 0 '+w+' 254"><text x="0" y="15">'+unit+'</text>';
 for(let i=0;i<=4;i++){
  const v=max*i/4,y=Y(v);
  svg+='<path stroke="#d7e4e6" d="M'+left+' '+y+'H'+right+'"/><text x="40" text-anchor="end" y="'+(y+4)+'">'+fmt(v)+'</text>';
 }
 xs.forEach((x,i)=>{if(!linear||[0,16,32,48,64].includes(i))svg+='<text x="'+X(i)+'" y="244" text-anchor="middle">'+x+'</text>'});
 svg+='<path stroke="#859eaa" stroke-dasharray="4 4" d="M'+X(at)+' 27V222"/>';
 for(const [name,c,ys] of series){
  svg+='<polyline fill="none" stroke="'+c+'" stroke-width="2" points="'+ys.map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>';
  ys.forEach((v,i)=>{if(!linear||at===i)svg+='<circle cx="'+X(i)+'" cy="'+Y(v)+'" r="'+(i===at?5:3)+'" fill="'+c+'"><title>'+name+' · '+xs[i]+' → '+fmt(v)+'</title></circle>'});
 }
 plot.innerHTML=svg+'</svg>'+series.map(([n,c,a])=>'<div style="color:'+c+'">● '+n+'　'+fmt(a[at])+'</div>').join('');
}
function budget(t,g,bits,step){
 const rec=64-g, matrix=bits*128, conv=96;
 const kv=4*(t+Number(step));
 return [64*kv, g*kv+rec*(step?2*matrix+conv+24:matrix+conv),64*matrix*(step?2:1)].map(x=>x/1024);
}
function capacityChart(t,g,bits,step){
 const point=step?64*bits+29:32*bits+24;
 const w=Math.max(230,plot.clientWidth),right=w-12,left=43;
 const colors=[blue,green,orange],values=budget(t,g,bits,step);
 const title=step?'单步逻辑读写':'常驻状态';
 const unit=step?'MiB / 步':'MiB';
 const scale=step?810:800;
 const X=x=>left+x*(right-left)/3072,Y=y=>188-y*136/scale;
 let html='<b>'+title+' · 短历史放大</b><svg viewBox="0 0 '+w+' 225"><text x="0" y="17">'+unit+'</text>';
 for(let j=0;j<=4;j++){
  const v=j*200;
  html+='<path d="M'+left+' '+Y(v)+'H'+right+'" stroke="#dce5e8"/><text x="35" text-anchor="end" y="'+(Y(v)+4)+'">'+v+'</text>';
 }
 for(const x of [0,1024,2048,3072])html+='<text x="'+X(x)+'" y="210" text-anchor="middle">'+x+'</text>';
 colors.forEach((col,i)=>{
  html+='<path stroke="'+col+'" stroke-width="2.5" fill="none" d="M'+left+' '+Y(budget(0,g,bits,step)[i])+'L'+right+' '+Y(budget(3072,g,bits,step)[i])+'"/>';
  if(t<=3072) html+='<circle cx="'+X(t)+'" cy="'+Y(values[i])+'" r="4" fill="'+col+'"/>';
 });
 if(g<64) html+='<path d="M'+X(point)+' 42V188" stroke="#384b65" stroke-dasharray="4 3"/><circle cx="'+X(point)+'" cy="'+Y(budget(point,g,bits,step)[0])+'" r="5" fill="white" stroke="#354951" stroke-width="2"/><text x="'+X(point)+'" y="35" text-anchor="middle">交点 '+point+'</text>';
 return html+'</svg>'+values.map((v,i)=>'<div style="color:'+colors[i]+'">'+['全 GQA', (64-g)+' GDN + '+g+' GQA','纯矩阵下界'][i]+'　'+fmt(v/1024)+(step?' GiB/步':' GiB')+'</div>').join('')+'<p></p>';
}

function render(){
 const [a,b,c]=inputs.map((el,i)=>{const v=params[i][1][el.value];el.previousSibling.value=v;el.setAttribute("aria-valuetext",String(v));return v});
 let note='',hint='';
 if(mode==='ssd'){
  let cells='',h=0,part=0;
  for(let i=0;i<16;i++){
   h=b*h+1;
   if(i<c)part=h;
   for(let j=0;j<16;j++){
    const v=j>i?0:b**(i-j),same=Math.floor(i/a)===Math.floor(j/a);
    cells+='<span title="输出 '+(i+1)+' ← 输入 '+(j+1)+' · '+fmt(v)+'" style="background:rgba('+(same?'34,116,204':'17,150,119')+','+v+');box-shadow:'+(i===c-1?'inset 0 0 0 1px #c46717':'none')+'"></span>';
   }
  }
  const n=(c-1)%a+1,local=seq(n).reduce((s,i)=>s+b**i,0);
  plot.innerHTML='<div id="blocks">'+cells+'</div>';
  note='第 '+c+' 行　块内 <b>'+fmt(local)+'</b> ＋ 跨块 '+fmt(part-local)+' ＝ '+fmt(part)+'<p>共 '+16/a+' 块，块内有效配对 '+8*(a+1)+'，传递 '+(16/a-1)+' 次边界状态。</p>';
  hint='行是输出位置，列是输入位置。蓝色为块内，绿色为跨块，越深权重越大。橙框标出选中行。';
 }else if(mode==='delta'){
  const {rho,u}=revision(a,b,c);
  let bars='';
  for(const [name,v] of [['修订键',u],['邻近键',rho*u]]){
   bars+=name+'　'+fmt(v)+'<div style="background:#eee;margin:6px 0 16px"><div style="height:24px;width:'+50*v+'%;background:'+green+'"></div></div>';
  }
  plot.innerHTML=bars;
  note='修订键残差 '+fmt(1-u)+'，邻近键漂移 <b>'+fmt(rho*u)+'</b>。';
  hint='横轴 0 到 2。初始输出均为 0，仅对第一个单位键反复写入目标 1。';
 }else if(mode==='patch'){
  const H=[1,1,2,1,1,2,7,3,6,2,2,5,3,1,2,1];
  const split=(limit,t)=>{let parts=[];
   H.forEach((v,i)=>{if(!i||v>=t||parts.at(-1).length===limit)parts.push([]);parts.at(-1).push(i)});
   return parts};
  const fixed=split(a,9),dynamic=split(c,b);
  const strip=(name,arr)=>name+'<div class="tiles">'+arr.map((v,i)=>'<span style="background:'+(i%2?'#bfdde9':'#b0e0d1')+';flex:'+v.length+'">'+v.length+'</span>').join('')+'</div>';
  plot.innerHTML='预测熵 (bit)<div class="tiles">'+H.map(v=>'<span style="background:rgba(215,138,38,'+v/9+')">'+v+'</span>').join('')+'</div>'+strip('固定',fixed)+strip('动态',dynamic);
  note=[fixed,dynamic].map((p,i)=>['固定','动态'][i]+'　'+p.length+' 块，因果配对 '+p.length*(p.length+1)/2+' / 136').join('<br>');
  hint='合成的 16 个字节。达到阈值时从当前位置另起一块，色带数字为块长。';
 }else if(mode==='jepa'){
  const points=seq(12).map(i=>[Math.cos(i*Math.PI/6),Math.sin(i*Math.PI/6)]);
  plot.innerHTML='<svg viewBox="0 0 350 240"><path d="M10 120H340M150 5V235" stroke="#ccdadd"/>'+points.map(([x,y])=>[0,b].map((v,i)=>'<circle fill="none" stroke="'+[blue,orange][i]+'" stroke-width="2" r="'+(4+2*i)+'" cx="'+(150+50*a*(x+v))+'" cy="'+(120+50*a*y)+'"/>').join('')).join('')+'</svg>';
  plot.innerHTML+='<div style="display:flex;flex-wrap:wrap;gap:8px">'+[1,.35,0].map((scale,i)=>
    '<div style="flex:1;min-width:90px;text-align:center"><svg viewBox="0 0 130 102"><path d="M8 51H123M54 6V96" stroke="#d7e2e5"/>'+
    points.map(([x,y])=>[0,b].map((v,j)=>'<circle cx="'+(54+34*scale*(x+v))+'" cy="'+(51+34*scale*y)+'" r="'+(3+j)+'" fill="none" stroke="'+[blue,orange][j]+'"/>').join('')).join('')+
    '</svg>'+['正常','部分收缩','完全坍塌'][i]+'<br>尺度 '+scale+'</div>').join('')+'</div>';
  note='平均平方距离 <b>'+fmt((a*b)**2)+'</b>，目标协方差的迹 '+fmt(a*a)+'，可区分目标 '+(a===0?1:12)+' 个。';
  hint='蓝圈为目标，橙圈为预测。两个坐标每格单位对应 50 个图内像素，偏差沿横轴加入后再共同缩放。';
 }else if(mode==='capacity'){
  const R=(64-b)*c/8,C=(64-b)*.09375,K=a*b/256;
  plot.innerHTML=capacityChart(a,b,c,false)+capacityChart(a,b,c,true);
  note='当前 '+a+' Token · 混合模型 KV '+fmt(K)+' MiB，矩阵 '+R+' MiB，卷积 '+C+' MiB。<p>单步读写 · 混合 '+fmt(budget(a,b,c,true)[1])+' MiB，全 GQA '+fmt(budget(a,b,c,true)[0])+' MiB。</p>'+(b===64?'两条 GQA 曲线重合。':'容量交点 '+(c*32+24)+'，流量交点 '+(c*64+29)+' 个历史 Token。');
  hint='横轴只放大 0–3072 个历史 Token，彩点标出区间内的选择。图下读数覆盖全部档位。BF16 KV 读历史、追加一项，矩阵读写各一次，BF16 卷积读四槽写一槽。橙线只含矩阵。';
 }else{
  const xs=seq(65),I=a/4;
  chart(xs,[['性能上界',blue,xs.map(x=>Math.min(c,b*x/4))]],c,'TFLOP/s',a,true);
  note='状态读写 128 KiB，外积累加 '+32768*a+' FLOPs，强度 <b>'+I+' FLOP/B</b>。转折点 '+fmt(c/b)+' FLOP/B，达到它需要秩 ≥ '+Math.ceil(4*c/b)+'。';
  hint='横轴为写入秩，0 是坐标原点。只计一块 128 × 128 FP32 状态的一次读写，忽略输入、输出和衰减。';
 }
 $('#note').innerHTML=note;$('small').textContent=hint;
}
inputs.forEach(el=>el.oninput=render);
$('button').onclick=()=>{inputs.forEach((el,i)=>el.value=params[i][2]);render()};
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+4+'px'}).observe(document.body);
window.onresize=render;render();
