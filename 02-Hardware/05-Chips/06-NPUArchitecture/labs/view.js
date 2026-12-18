'use strict';
const $=id=>document.getElementById(id), main=document.querySelector('main');
const first=main.dataset.lab==='pipeline';
const colors=['#2474ba','#178255','#c47518','#8252a1','#b83165'];
const names=['Matrix','Vector','搬运','同步'];
const seq=n=>Array.from({length:n},(_,i)=>i+1);
const fmt=x=>Number(x.toFixed(2));
const fields=first?[
 ['分块数',seq(32),8],['每侧槽位', [1,2],2],['输入时间',seq(9),3],['计算时间',seq(9),5],['输出时间',seq(9),2]
]:[['工作负载',profiles.map(p=>p[0]),'大矩阵'],['Matrix 倍率',ratios,4],['Vector 倍率',ratios,1],['带宽倍率',[.5,1,2,4],1]];
const controls=fields.map(([label,values,def])=>{
  const cat=typeof def==='string', parent=document.createElement('label');
  const input=document.createElement(cat?'select':'input'), val=document.createElement('span');
  if(cat) values.forEach((v,i)=>input.add(new Option(v,i)));
  else {input.type='range';input.min=0;input.max=values.length-1}
  input.value=values.indexOf(def);
  input.oninput=render; val.className='reading';
  parent.append(label,input,val);$('controls').append(parent);
  return reset=>{
    if(reset) input.value=values.indexOf(def);
    const v=values[input.value];
    if(cat)return +input.value;
    val.textContent=v+(first?'':'×');input.setAttribute('aria-valuetext',val.textContent);
    return v;
  };
});
function cards(values){
 return '<div class="metrics">'+values.map(([a,b])=>'<div>'+a+'<b>'+b+'</b></div>').join('')+'</div>';
}
function keys(labels,palette=colors){
 return '<div class="keys">'+labels.map((s,i)=>'<span style="border-color:'+palette[i]+'">'+s+'</span>').join('')+'</div>';
}
function panel(title,id,legend=''){
 return '<h4>'+title+'</h4>'+legend+'<canvas id="'+id+'" aria-label="'+title+'"></canvas><output class="readout"></output>';
}
function plot(id,h){
 const canvas=$(id),w=canvas.clientWidth,c=canvas.getContext('2d');
 canvas.width=w*2;canvas.height=h*2;canvas.style.height=h+'px';c.scale(2,2);
 c.font='12px system-ui';c.textBaseline='middle';
 function text(x,y,label,align='center',color='#395162'){
   c.fillStyle=color;c.textAlign=align;c.fillText(label,x,y);
 }
 function line(x,y,u,v,color='#dae4e8',width=1){
   c.strokeStyle=color;c.lineWidth=width;c.beginPath();c.moveTo(x,y);c.lineTo(u,v);c.stroke();
 }
 return {canvas,w,c,text,line};
}
function chart(id,xs,labels,series,point,stack=false){
 const {canvas,w,c,text,line}=plot(id,215);
 const left=stack?64:44, span=w-left-(stack?32:22);
 const x=i=>left+span*i/(xs.length-1), y0=186;
 const max=stack?Math.max(...xs.map((_,i)=>series.reduce((a,row)=>a+row[i],0))):Math.max(...series.flat());
 const y=v=>y0-v*163/max;
 for(let k=0;k<=4;k++){
   const v=k*max/4;line(40,y(v),w-10,y(v));text(35,y(v),fmt(v),'right');
 }
 xs.forEach((a,i)=>{if(xs.length<=8||[0,7,15,23,31].includes(i))text(x(i),203,a)});
 line(x(point),12,x(point),y0,'#62758b',2);
 series.forEach((row,j)=>row.forEach((v,i)=>{
   c.fillStyle=colors[j];
   if(stack){
     const base=series.slice(0,j).reduce((s,r)=>s+r[i],0),width=Math.min(42,span/6);
     c.fillRect(x(i)-width/2,y(base+v),width,y(base)-y(base+v));
   } else {
     if(j===3)c.setLineDash([6,5]);
     if(i)line(x(i-1),y(row[i-1]),x(i),y(v),colors[j],2);
     c.setLineDash([]);
     c.beginPath();c.arc(x(i),y(v),i===point?4:xs.length>10?1.8:3,0,2*Math.PI);c.fill();
   }
 }));
 let i=point;
 function show(j){
   i=Math.max(0,Math.min(j,xs.length-1));
   canvas.nextElementSibling.textContent=(first?'n = ':'Matrix × ')+xs[i]+' ｜ '+labels.map((a,k)=>a+' '+fmt(series[k][i])).join(' · ');
 }
 canvas.tabIndex=0;canvas.onpointermove=e=>show(Math.round((e.offsetX-left)/span*(xs.length-1)));
 canvas.onpointerleave=()=>show(point);
 canvas.onkeydown=e=>{if(['ArrowRight','ArrowLeft'].includes(e.key)){e.preventDefault();show(i+(e.key==='ArrowRight'?1:-1))}};
 show(point);
}
function showPipe(n,k,a,b,c){
 const p=pipeline(n,a,b,c,k),times=[a,b,c], labels=['输入','矩阵','输出'], ink=[colors[2],colors[0],colors[1]];
 const layout=[1,2].map(d=>'<div class="'+(k===d?'on':'')+'">'+(d===1?'单':'双')+'缓冲 · '+80*d+' KiB<br>'+
   ['输入','输出'].map((s,j)=>seq(d).map(i=>'<span>'+s+' '+(i-1)+' · '+[48,32][j]+'</span>').join('')).join('<br>')+'</div>').join('');
 const lines=['计算 3/5/2','搬运 6/2/2','均衡 3/3/3','当前'];
 $('result').innerHTML=cards([['串行时间',p.serial],['流水时间',p.time],['加速比',p.speed.toFixed(2)+'×']])+
 '<h4>A　输入与输出槽位（KiB）</h4><div class="buffers">'+layout+'</div>'+
 '<p>描边为当前配置。输入保留到计算结束，输出从计算开始占用到写回完成。每侧每槽分别为 48 和 32 KiB。</p>'+
 panel('B　严格串行 · 时间单位','serial',keys(labels,ink))+
 panel('C　独立引擎 · 时间单位','pipe')+
 '<p>同一横轴，数字为块号。当前稳态间隔为 '+(k===1?b+Math.max(a,c):Math.max(a,b,c))+'。若读写共用单端口，每块至少占用 '+(a+c)+' 个搬运时间单位。</p>'+
 panel('D　分块数与加速比（倍）','speed',keys(lines))+
 '<small>对照按输入 / 计算 / 输出给出，沿用所选槽位。相同配置曲线重合。悬停或聚焦后按左右键读数。</small>';
 for(const id of ['serial','pipe']){
   const {w,c:ctx,line,text,canvas}=plot(id,133), x=t=>44+t*(w-60)/p.serial;
   for(let i=0;i<=4;i++){
     const t=p.serial*i/4;line(x(t),5,x(t),105);text(x(t),118,fmt(t));
   }
   labels.forEach((l,j)=>text(2,22+j*31,l,'left'));
   p.jobs.forEach((job,i)=>{
     const start=id==='serial'?[0,a,a+b].map(t=>t+i*(a+b+c)):[job.start,job.compute,job.store];
     start.forEach((t,j)=>{
       const width=x(times[j])-x(0);
       ctx.fillStyle=ink[j];ctx.fillRect(x(t),10+j*31,Math.max(.5,width-.7),24);
       if(width>19)text(x(t)+width/2,22+j*31,i+1,'center','white');
     });
   });
   canvas.nextElementSibling.textContent=id==='serial'?'末块写回完成于 '+p.serial:'首块于 '+(a+b+c)+' 完成，末块于 '+p.time+' 完成。';
 }
 chart('speed',seq(32),lines,[[3,5,2],[6,2,2],[3,3,3],[a,b,c]].map(t=>seq(32).map(i=>pipeline(i,...t,k).speed)),n-1);
}
function showScale(id,r,v,bw){
 const z=scaling(id,r,v,bw),i=ratios.indexOf(r);
 const active=names.slice(0,3).filter((s,j)=>z.parts[j]===z.cycle).join(' + ');
 const curves=ratios.map(m=>scaling(id,m,v,bw));
 const labels=profiles.map(p=>p[0]);
 const heat=ratios.map(u=>'<tr><th>'+u+'×</th>'+ratios.map(m=>{
   const s=scaling(id,m,u,bw).speed;
   const f=Math.min(1,s/5);
   return '<td class="'+(u===v&&m===r?'active':'')+'" style="background:rgba(12,111,102,'+(.06+f*.91)+');color:'+(f>.62?'white':'#152f42')+'">'+s.toFixed(2)+'</td>';
 }).join('')+'</tr>').join('');
 $('result').innerHTML=cards([['串行加速',z.speed.toFixed(2)+'×'],['稳态周期',fmt(z.cycle)],['瓶颈',active]])+
 '<h4>当前分块的串行时间构成</h4><div class="stages">'+z.parts.map((t,j)=>'<div style="border-color:'+colors[j]+'">'+names[j]+'<br><b>'+fmt(t)+'</b> · '+Math.round(100*t/z.total)+'%</div>').join('')+'</div>'+
 '<p>保持工作量不变，横轴为 Matrix 倍率（按档等距）。悬停或按左右键读数。加速比均相对三项倍率全为 1 的同一负载。</p>'+
 panel('A　各负载的串行加速比（倍）','serial',keys(labels))+
 panel('B　所选负载的串行时间（时间单位）','parts',keys(names))+
 panel('C　独立资源与稳态周期（时间单位）','cycle',keys([...names.slice(0,3),'周期']))+
 '<p>矩阵与其余阶段持平时需 '+fmt(z.knee)+'× 矩阵吞吐。当前配置下，搬运与较慢计算阶段用时相等时，带宽为基线的 '+fmt(z.balance)+' 倍。周期取三项最大值，未计同步。</p>'+
 '<h4>D　Vector（行）与 Matrix（列）的串行加速比</h4><table><thead><tr><th>V / M</th>'+ratios.map(m=>'<th>'+m+'×</th>').join('')+'</tr></thead><tbody>'+heat+'</tbody></table><p>带宽固定为 '+bw+'×。橙框为当前选择，绿色越深加速越大，5 倍以上同色。</p>';
 chart('serial',ratios,labels,profiles.map((p,k)=>ratios.map(m=>scaling(k,m,v,bw).speed)),i);
 const stages=names.map((_,j)=>curves.map(t=>t.parts[j]));
 chart('parts',ratios,names,stages,i,true);
 chart('cycle',ratios,[...names.slice(0,3),'周期'],[...stages.slice(0,3),curves.map(t=>t.cycle)],i);
}
function render(e){(first?showPipe:showScale)(...controls.map(read=>read(e===true)))}
$('reset').onclick=()=>render(true);
let width=0;
new ResizeObserver(()=>{
 if(width!==main.clientWidth){width=main.clientWidth;render()}
 if(window.frameElement) window.frameElement.style.height=(main.offsetHeight+4)+'px';
}).observe(main);
render();
