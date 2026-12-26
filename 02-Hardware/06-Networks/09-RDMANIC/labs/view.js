'use strict';
const $=id=>document.getElementById(id), isRoof=document.body.dataset.lab==='roof';
const colors=['#4260af','#07846d','#bd551b','#963c86','#6d7783'];
const fixed=(n,d=2)=>Number(n).toFixed(d);
const size=x=>x>=1048576?x/1048576+' MB':x>=1024?x/1024+' KB':x+' B';
const powers=(n,m)=>Array.from({length:m-n+1},(_,i)=>2**(i+n));
const messages=powers(6,23);
const fields=isRoof?[
 ['bytes','每请求载荷',messages,size],['depth','总在途请求数',powers(0,9),String],
 ['gen','PCIe x16',[4,5,6],v=>'Gen'+v],['nic','网络端口',[400,800],v=>v+' Gb/s'],
 ['hbm','可用 HBM',[20,40,60,100,180,300],v=>v+' GB/s'],['share','等分带宽的 GPU',[1,2,4,8],v=>v+' 张']
]:[
 ['sources','源网卡数',[2,4,8],String],['skew','E0 流量占比',[0,1,2,3,4,5,6,7,8],v=>(25+9.375*v)+'%'],
 ['gap','相邻源启动间隔',[0,4,16,32,64,128,256],v=>v+' μs'],
 ['delay','出队后反馈延迟',[1,2,4,8,16,32,64],v=>v+' μs'],
 ['mark','ECN 阈值',[32,64,128,256,512,1024],v=>v+' KB'],
 ['buffer','每出口容量',[1024,2048,4096,8192],v=>v+' KB'],
 ['mode','当前策略',modes,null]
];
$('controls').innerHTML=fields.map(([id,label,values,fmt])=>'<label>'+label+(fmt?
 '<b></b><input type="range" id="'+id+'" aria-label="'+label+'" min="0" max="'+(values.length-1)+'" step="1">':
 '<select id="'+id+'">'+values.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select>')+'</label>').join('');
const tile=(label,value)=>'<div class="tile">'+label+'<b>'+value+'</b></div>';
const tiles=arr=>'<div class="tiles">'+arr.map(row=>tile(...row)).join('')+'</div>';
const legend=labels=>'<div class="legend">'+labels.map((n,i)=>'<span style="--ink:'+colors[i]+'">'+n+'</span>').join('')+'</div>';
const table=(head,rows,selected=-1)=>'<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr class="'+(i===selected?'chosen':'')+'">'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const snap=x=>fixed(x,1);
let after=[],width,worker,zoom=false;
function plot(labels,lines,unit,xunit,xf=snap,logX=false,logY=false,active=null,threshold=null){
  const id='plot'+after.length;
  after.push(()=>{
    const host=$(id), W=host.clientWidth,H=222, L=50,R=W-13,T=25,B=H-33;
    const X=x=>logX?Math.log2(x):x, Y=y=>logY?Math.log10(y):y;
    let minX=logX || threshold!=null ? X(lines[0][0][0]) : 0;
    if(xunit==='E0 (%)')minX=25;
    const maxX=Math.max(...lines.map(l=>X(l.at(-1)[0])));
    let minY=logY?Math.floor(Math.min(...lines.flat().map(a=>Y(a[1])))):0;
    const maxY=Math.max(...lines.flat().map(a=>Y(a[1])),threshold??0,1);
    const px=x=>L+(X(x)-minX)/(maxX-minX)*(R-L),py=y=>B-(Y(y)-minY)/(maxY-minY)*(B-T);
    const line=(x,y,x1,y1,color,dash='')=>'<line x1="'+x+'" y1="'+y+'" x2="'+x1+'" y2="'+y1+'" stroke="'+color+'" stroke-dasharray="'+dash+'"/>';
    const txt=(x,y,t,align='end')=>'<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" font-size="11" fill="#4d6269">'+t+'</text>';
    let g=txt(L,13,unit,'start')+txt(R,13,xunit);
    for(let j=0;j<=4;j++){
      const h=minY+(maxY-minY)*j/4,y=B-(B-T)*j/4,v=logY?10**h:h;
      g+=line(L,y,R,y,'#dfe7ea')+txt(L-5,y+4,v>=100?Math.round(v):+fixed(v,v<1?2:1));
    }
    const n=W<400?3:5;
    for(let j=0;j<=n;j++){
      const val=minX+(maxX-minX)*j/n;
      const actual=logX?2**Math.round(val):val;
      g+=txt(px(actual),B+21,xf(actual),j===0?'start':j===n?'end':'middle');
    }
    if(threshold!=null)g+=line(L,py(threshold),R,py(threshold),'#be8724','5 3');
    if(active!=null)g+=line(px(active),T,px(active),B,'#566669','3 3');
    lines.forEach((l,i)=>{
      const pts=l.map(([x,y])=>fixed(px(x),1)+','+fixed(py(y),1)).join(' ');
      g+='<polyline points="'+pts+'" fill="none" stroke="'+colors[i]+'" stroke-width="1.8" stroke-linejoin="round"/>';
      if(active!=null)for(const [x,y] of l)if(x===active)g+='<circle cx="'+px(x)+'" cy="'+py(y)+'" r="3.5" fill="'+colors[i]+'"/>';
    });
    host.innerHTML='<svg viewBox="0 0 '+W+' '+H+'" role="img" aria-label="'+labels.join('、')+'，横轴 '+xunit+'，纵轴 '+unit+'">'+g+'</svg><div hidden class="hint"></div>';
    const tip=host.lastElementChild;
    host.onpointermove=e=>{
      const x=e.clientX-host.getBoundingClientRect().left;
      tip.hidden=false;tip.style.top='24px';
      tip.innerHTML=lines.map((l,i)=>{
        const [u,v]=l.reduce((a,b)=>Math.abs(px(a[0])-x)<Math.abs(px(b[0])-x)?a:b);
        return labels[i]+' · '+xf(u)+' → '+fixed(v);
      }).join('<br>');
      tip.style.left=Math.max(0,Math.min(W-tip.offsetWidth,x+9))+'px';
    };
    host.onpointerleave=()=>tip.hidden=true;
  });
  return legend(labels)+'<div id="'+id+'" class="plot"></div>';
}
function roofView(c){
  const vals=paths.map((_,i)=>roof(c,i)),names=paths.map(p=>p.name),r=vals[1];
  const trace=vals.map((_,i)=>messages.map(bytes=>roof({...c,bytes},i)));
  const lines=k=>trace.map(l=>l.map((a,j)=>[messages[j],a[k]]));
  const peak=Math.max(...vals.map(r=>r.latency));
  let html='<small>解析估算 · 1 KB = 1024 B，1 MB = 1024 KB，带宽按十进制。虚线标出当前消息，移动指针查看样本。</small>';
  html+=tiles([['PCIe 可用',fixed(r.pcie)+' GB/s'],['端口可用',fixed(r.nic)+' GB/s'],['直连数据上限',fixed(r.B)+' GB/s'],['直连饱和请求率',fixed(r.B*1000/c.bytes)+' M/s']]);
  html+='<h4>一张网卡的持续吞吐</h4>'+table(['路径','总 GB/s','每 GPU','受限项','饱和载荷'],vals.map((v,i)=>[['中转','直连','GPU 发起'][i],fixed(v.effective),fixed(v.perGPU),v.bottleneck,Number.isFinite(v.knee)?Math.ceil(v.knee)+' B':'无有限值']));
  html+='<small>总窗口、提交上限和可用带宽共用。饱和载荷取使该路径达到自身上限的最小整数字节数。</small>';
  html+='<h4>消息大小与有效带宽</h4>'+plot(names,lines('effective'),'GB/s','载荷 · log₂',size,true,false,c.bytes);
  html+='<h4>单次请求时延</h4>'+plot(names,lines('latency'),'μs · log₁₀','载荷 · log₂',size,true,true,c.bytes);
  html+='<h4>一条请求从生产到可消费</h4><small>每行共用 0 至 '+fixed(peak)+' μs 时间轴。单次无排队，跨请求可流水。</small>';
  vals.forEach((v,i)=>{
    html+='<div class="phase"><p><b>'+names[i]+' · '+fixed(v.latency)+' μs</b></p><div class="timeline">';
    ['GPU','CPU','DMA','NIC'].forEach((lane,k)=>{
      let t=0;
      html+='<span>'+lane+'</span><div class="track">';
      for(const [actor,job,d] of v.stages){
        if(lane===actor)html+='<i style="left:'+t/peak*100+'%;width:'+d/peak*100+'%;background:'+colors[k]+'"></i>';
        t+=d;
      }
      html+='</div>';
    });
    html+='</div><small>'+v.stages.map(([a,j,d])=>j+' '+fixed(d,3)).join(' → ')+'</small></div>';
  });
  return html;
}
function dispatchView(c){
  const runs=modes.map((_,mode)=>dispatch({...c,mode})),a=runs[c.mode];
  // Use the same time window for all policies, including the uncontrolled baseline.
  const first=Math.min(...runs.flatMap(r=>r.marks.map(([t])=>t)));
  const start=Number.isFinite(first)?Math.max(0,Math.floor(first)-8):0;
  const lines=runs.map((r,mode)=>{
    if(!zoom)return [[0,0],...r.series.map(s=>[s.t,s.q])];
    return start?dispatch({...c,mode},true,start).opening:[[0,0],...r.opening];
  });
  let html='<small>离散仿真 · 64 MB 固定，4 KB / 包，400 Gb/s / 端口。虚线为 ECN 阈值。曲线可指向读数。</small>';
  html+='<h4>GPU → 专家组 · MB</h4><div class="matrix"><span>源</span>'+[0,1,2,3].map(i=>'<span>E'+i+'</span>').join('');
  a.route.forEach((r,j)=>{
    html+='<span>GPU '+j+'</span>'+r.map(x=>'<div style="background:rgba(24,116,113,'+(.04+.85*x*c.sources/blocks)+');color:'+(x*c.sources/blocks>.55?'white':'#142834')+'">'+x/16+'</div>').join('');
  });
  html+='</div>'+tiles([['最忙出口',a.route[0][0]*c.sources/16+' MB'],['端口时间下界',snap(a.lower)+' μs'],['派发有效带宽',snap(a.goodput)+' GB/s'],['层完成时间',snap(a.layer)+' μs']]);
  html+='<h4>同一轮派发的四种控制策略</h4>'+table(['策略','峰值 KB','重传包','P99 μs','末包 μs'],runs.map((r,i)=>[modes[i],r.peak,r.retries,snap(r.p99),snap(r.end)]),c.mode);
  html+='<small>峰值取所有出口服务前的最大队深。P99 为 1024 个块从统一起点至各自到齐的第 1014 个次序统计量。</small>';
  html+='<h4>E0 积压随时间的变化</h4><button id="zoom" aria-pressed="'+zoom+'">'+(zoom?'查看整轮':('放大 '+start+'–'+(start+64)+' μs'))+'</button>'+plot(modes,lines,'KB','时间 · μs',snap,false,false,null,c.mark);
  html+=zoom?'<small>四条曲线共用 64 μs 窗口，逐拍显示服务后的水位。有事件时，窗口对准四种策略中最早的标记、暂停或补发。</small>':'<small>每 64 拍采一次服务后的水位。曲线结束表示全批交付，同值曲线会重叠。</small>';
  html+='<h4>'+modes[c.mode]+' · 反馈事件</h4>'+tiles([['CE 标记包',a.ce],['Xoff 次数',a.pauses],['已处理 CNP',a.cnps],['超时补发',a.retries]]);
  html+='<small>首次事件（μs）　'+(a.marks.sort((u,v)=>u[0]-v[0]).map(([t,n])=>n+' '+fixed(t)).join(' → ')||'未触发')+'</small>';
  html+='<h4>源端调速与出口吞吐</h4>'+plot(['源 0 → E0 限速','源 0 总发送','E0 转发'],['cap','src','out'].map(k=>a.series.map(s=>[s.t,s[k]])),'Gb/s','时间 · μs');
  html+='<small>源 0 总发送包含补发，速率取采样区间均值。限速为时刻值，暂停或数据已发完时实际发送可为零。</small>';
  html+='<h4>专家偏斜与块完成时间 P99</h4><div id="sweep" aria-live="polite">计算九种分布…</div>';
  html+='<h4>派发如何进入层执行时间</h4>'+legend(['准备','派发','可见性同步','专家计算','Combine']);
  for(const [name,dur] of [['无排队下界',a.lower],['当前策略',a.end]]){
    html+='<div class="block">'+name+' · '+snap(dur+294)+' μs</div><div class="bar">'+[20,dur,4,180,90].map((t,i)=>'<span title="'+snap(t)+' μs" style="background:'+colors[i]+';width:'+100*t/a.layer+'%"></span>').join('')+'</div>';
  }
  html+='<small>准备 20 μs，派发 '+fixed(a.end)+' μs，同步 4 μs，计算 180 μs，返回 90 μs。串行依赖下，相对传输下界多用 '+fixed(a.end-a.lower)+' μs。</small>';
  return html;
}
function scan(c){
  const key=[c.sources,c.gap,c.delay,c.mark,c.buffer].join('/');
  const draw=data=>{
    const k=after.length;
    $('sweep').innerHTML=plot(modes,data,'P99 · μs','E0 (%)',snap,false,false,25+c.skew*9.375);
    after[k]();
  };
  if(location.protocol==='file:'){
    draw(modes.map((_,mode)=>Array.from({length:9},(_,skew)=>[25+skew*9.375,dispatch({...c,mode,skew},false).p99])));
  }else{
    if(!worker)worker=new Worker('sweep.js');
    worker.onmessage=e=>{if(e.data.key===key)draw(e.data.data);};
    worker.postMessage(c);
  }
}
function resize(){if(window.frameElement)window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+5)+'px';}
function render(){
  const c={};
  fields.forEach(([id,l,values,fmt])=>{
    const el=$(id); c[id]=fmt?values[+el.value]:+el.value;
    if(fmt){const t=fmt(c[id]);el.previousElementSibling.textContent=t;el.setAttribute('aria-valuetext',t);}
  });
  after=[];width=$('view').clientWidth;
  $('view').innerHTML=isRoof?roofView(c):dispatchView(c);
  after.forEach(f=>f());
  if(!isRoof){
    $('zoom').onclick=()=>{zoom=!zoom;render();$('zoom').focus({preventScroll:true});};
    scan(c);
  }
  resize();
}
function reset(){
  zoom=false;
  const d=isRoof?base:defaults;
  for(const [id,,v,fmt] of fields)$(id).value=fmt?v.indexOf(d[id]):d[id];
  render();
}
let timer;
$('controls').oninput=()=>{
  clearTimeout(timer);
  for(const [id,,v,fmt] of fields)if(fmt)$(id).previousElementSibling.textContent=fmt(v[+$(id).value]);
  timer=setTimeout(render,isRoof?10:85);
};
$('reset').onclick=reset;reset();
new ResizeObserver(()=>{if(width!==$('view').clientWidth)render();resize();}).observe(document.body);
