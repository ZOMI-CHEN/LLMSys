'use strict';
const moe=location.search.includes('moe'), $=id=>document.getElementById(id);
const colors=['#146f67','#c15b20','#376bb2','#89488c','#a17408','#1a749a'];
const seq=n=>Array.from({length:n},(_,i)=>i);
const num=(x,d=1)=>Number(x.toFixed(d)).toLocaleString('en-US',{maximumFractionDigits:d});
const MB=x=>num(x/2**20,2)+' MB', us=x=>num(x,2)+' µs', bw=x=>num(x,2)+' GB/s';
const key=names=>'<div class="key">'+names.map((n,i)=>'<span style="--c:'+colors[i]+'">'+n+'</span>').join('')+'</div>';
const stats=a=>'<div class="stats">'+a.map(([n,v])=>'<div>'+n+'<b>'+v+'</b></div>').join('')+'</div>';
const bar=(label,value,r,i=0)=>'<div class="row"><span>'+label+'</span><strong>'+value+'</strong></div><div class="track"><i style="background:'+colors[i]+';width:'+100*r+'%"></i></div>';
const heat=(id,label)=>'<figure><b>'+label+'</b><canvas width="576" height="576" tabindex="0" aria-label="'+label+'，方向键读数" id="'+id+'"></canvas><output id="'+id+'out"></output></figure>';
function paint(id,M,max,fmt) {
  const el=$(id),ctx=el.getContext('2d'),n=M.length,u=576/n;
  let i=0,j=1;
  const draw=()=>{
    M.forEach((row,a)=>row.forEach((v,b)=>{
      const f=Math.min(1,v/max);
      ctx.fillStyle=a===b?'#dddfe5':!v?'#f7fafb':'rgb('+[236-236*f,246-147*f,245-151*f].join(',')+')';
      ctx.fillRect(b*u,a*u,u,u);
    }));
    ctx.strokeStyle='#d06024';ctx.lineWidth=3;ctx.strokeRect(j*u+1.5,i*u+1.5,u-3,u-3);
    $(id+'out').textContent='G'+i+' → G'+j+' · '+(i===j?'本地':fmt(M[i][j]));
  };
  el.onpointermove=el.onclick=e=>{
    const r=el.getBoundingClientRect();
    i=Math.min(n-1,Math.max(0,Math.floor(n*(e.clientY-r.top)/r.height)));
    j=Math.min(n-1,Math.max(0,Math.floor(n*(e.clientX-r.left)/r.width)));draw();
  };
  el.onkeydown=e=>{
    if(!e.key.startsWith('Arrow'))return;
    e.preventDefault();
    i=(i+n+(e.key==='ArrowDown')-(e.key==='ArrowUp'))%n;
    j=(j+n+(e.key==='ArrowRight')-(e.key==='ArrowLeft'))%n;draw();
  };draw();
}
function plot(id,x,series,unit,active,focus=0) {
  const width=Math.max(244,$(id).clientWidth),h=190;
  const log=id==='cut';
  const max=log?65536:Math.max(...series.flatMap(d=>d[1]),1)*1.06;
  const left=54,X=i=>left+i*(width-left-26)/(x.length-1),Y=y=>h-32-(log?(Math.log2(y)-6)/10:y/max)*(h-54);
  let s='<svg viewBox="0 0 '+width+' '+h+'" aria-label="纵轴 '+unit+'">';
  const ticks=log?[64,256,1024,4096,16384,65536]:seq(5).map(i=>max*i/4);
  for(const v of ticks){
    const y=Y(v);
    s+='<path stroke="#dce6ea" d="M'+left+' '+y+' H'+(width-18)+'"/><text text-anchor="end" x="48" y="'+(y+4)+'">'+num(v,v<10?1:0)+'</text>';
  }
  s+='<path d="M'+X(active)+' 12 V'+(h-32)+'" stroke="#88a3ae" stroke-dasharray="4 4"/>';
  x.forEach((t,i)=>{
    if(x.length>6 && width<400 && ![0,3,6,10].includes(i))return;
    if(x.length>6 && width>=400 && width<720 && i%2)return;
    s+='<text x="'+X(i)+'" y="'+(h-10)+'" text-anchor="middle">'+t+'</text>';
  });
  const points=[];
  series.forEach(([name,a],c)=>{
    s+='<polyline fill="none" stroke="'+colors[c]+'" stroke-width="2.3" points="'+a.map((v,i)=>X(i)+','+Y(v)).join(' ')+'"/>';
    a.forEach((v,i)=>{
      const text=x[i]+' · '+name+' '+num(v,2)+' '+unit;
      points.push(text);
      s+='<circle tabindex="0" aria-label="'+text+'" cx="'+X(i)+'" cy="'+Y(v)+'" r="'+(i===active&&focus===c?6:3.6)+'" fill="'+colors[c]+'" stroke="white"><title>'+text+'</title></circle>';
    });
  });
  $(id).innerHTML=key(series.map(d=>d[0]))+s+'</svg><output>'+points[focus*x.length+active]+'</output>';
  $(id).querySelectorAll('circle').forEach((p,i)=>p.onfocus=p.onpointerenter=()=>$(id).lastChild.textContent=points[i]);
}
const eps=[8,16,32,64], sizes=seq(11).map(i=>2**(2*i)), topologies=moe?[]:[false,true].map(f=>NV.systems.map((_,i)=>NV.topology(i,f)));
$('guide').innerHTML=moe?
  '默认比较 256 条序列、EP 32、均匀 Prefill。切换 Decode 后，序列数保持不变。固定开销调为 0 可查看链路下界。将热点调到 25%，比较按专家与按目的 GPU 发送时 G0 的负载。复位后将每域出口调到 5,600 GB/s，观察 EP 32 的两条曲线。':
  '默认是 DGX-2 跨板读。改变消息大小和在途块数可区分启动、窗口和链路约束。固定 80 GB/s，选接收 GPU 1，在 DGX-1 与 HGX H100 间切换，再比较单对和多对一。切换拓扑时，超过 GPU 数量的编号会自动调低。';
const fields=moe?[
  ['scene','负载场景',['Prefill · 每序列 64 token','Decode · 每序列 1 token'],0,'select'],
  ['batch','并发序列',[64,128,256,512,1024],2],['ep','EP 规模',eps,2],
  ['alpha','每阶段固定开销',[0,1,2,5,10,20],3,' µs'],
  ['hot','强制命中 4 个专家',[0,6.25,12.5,25,50,75,100],0,'%'],
  ['gen','端点规格',NV.specs.map(s=>s.name),1,'select'],
  ['util','单向端口利用率',[25,50,75,90,100],4,'%'],
  ['gate','每八卡域出口 / 入口',[100,200,400,800,1600,3200,4800,5600,6400,8000,14400],2,' GB/s'],
  ['merge','发送单位',['每个专家','每个目的 GPU'],0,'select'],
  ['precision','Dispatch / Combine',['BF16 / BF16','FP8 / BF16'],0,'select'],
  ['tf','假设每 GPU 专家算力',[100,250,500,750,1000],1,' TFLOPS']
]:[
  ['sys','物理拓扑',NV.systems.map(s=>s.id),1,'select'],
  ['fixed','带宽口径',['各代标称','固定 80 GB/s'],0,'select'],
  ['pattern','并发数据流',['单对 · G0 发数据','多对一 · 全部可达源','对半互换 · 双向'],0,'select'],
  ['dst','接收 GPU',seq(71).map(i=>i+1),7],
  ['Q','每流在途块数',[1,2,4,8,16,32,64,128,256,512],7],
  ['rtt','窗口周转 RTT',[.25,.5,1,2,4],2,' µs'],
  ['size','每流消息',sizes,6,' KB']
];
$('title').textContent=document.title=moe?'实验二　专家放置与跨域通信':'实验一　远端读与交换拓扑';
$('controls').innerHTML=fields.map(([id,n,a,d,u])=>'<label>'+n+(u==='select'?'<select id="'+id+'">'+a.map((t,i)=>'<option value="'+i+'">'+t+'</option>').join('')+'</select>':'<span class="reading" id="'+id+'v"></span><input aria-label="'+n+'" type="range" min="0" max="'+(a.length-1)+'" id="'+id+'">')+'</label>').join('');
function update(){
  if(!moe){
    $('dst').max=NV.systems[+$('sys').value].n-2;
    $('dst').disabled=+$('pattern').value===2;
  }
  const p={};
  for(const [id,n,a,d,u] of fields){
    const i=+$(id).value;
    p[id]=u==='select'?i:a[i];
    if(u!=='select'){
      const v=id==='size'&&p[id]>=1024**2?'1 GB':id==='size'&&p[id]>=1024?p[id]/1024+' MB':num(p[id],2)+(u||'');
      $(id+'v').textContent=$(id).disabled?'自动配对':v;
      $(id).setAttribute('aria-valuetext',v);
    }
  }
  if(moe) showMoE({...p,tokens:p.batch*(p.scene?1:64)}); else showTopo(p);
}
function showTopo(p) {
  const all=topologies[p.fixed],g=all[p.sys],s=g.s;
  const readings=all.map(a=>NV.read(a,p.pattern===2?a.s.n/2:Math.min(a.s.n-1,p.dst),p.pattern,p.Q,p.rtt));
  const r=readings[p.sys], row=r?.flows[0], routes=row&&g.routes[row[0]][row[1]];
  const path=routes?routes[0].path.map(e=>e.key.split(' → ')[0]).concat('G'+row[1]).join(' → '):'该对无直连 NVLink';
  const size=p.size*1024;
  $('result').innerHTML='<div class="duo"><figure><img src="../images/'+s.image+'.'+(s.ext||'png')+'" alt="'+s.id+'"><small>NVIDIA · '+s.id+' 原图，编号以实验为准</small></figure><div><b>'+s.n+' GPU　·　'+s.links+' Links/GPU</b><p>每 Link 单向 '+bw(g.b)+'，端点合计 '+bw(g.B)+'。</p><div class="route"><b>'+path+'</b><br>'+(routes?routes.length+' 条并行路径组，示出第一组。':'未模拟 PCIe 回退或软件中继。')+'</div><small>箭头指数据返回方向。多对一只取有路径的源，对半互换按相同组内序号配对。</small></div></div>'+
    (r?stats([['并发流',r.flows.length],['每流路径上限',bw(r.path)],['每流窗口上限',bw(r.win)],['每流有效带宽',bw(r.bandwidth(size))]])+
    '<p>约束资源 <b>'+r.key+'</b>。每流至少需要 '+r.need+' 个 4 KB 块在途才能解除窗口限制。固定开销 '+us(r.alpha)+'，传输时间与之相等的消息约为 '+num(r.alpha*r.rate*1000/1024)+' KB。</p>':'<p>无 NVLink 路径。请选择相邻 GPU，或切换到对半互换。</p>')+
    '<div class="duo">'+heat('map','孤立 GPU 对 · 单向 GB/s')+'<div><b>交换跳数 · 有序 GPU 对</b>'+
    g.hops.map((v,i)=>bar(['直连','一跳','两跳','无 NVLink 路径'][i],v+' 对',v/(s.n*(s.n-1)),i)).join('')+
    '<small>行发列收，灰色为本地，白色为不可达。<br>0 <span class="heatkey"></span> '+bw(g.B)+'。不含并发竞争和窗口限制。</small></div></div>'+
    '<h4>每流带宽（GB/s）与消息大小（对数刻度）</h4><div id="curve"></div><small>各系统使用相同流量模式，目标编号若越界取末卡。无路径的曲线省略。固定开销按 0.9 µs 加每段链路往返 0.1 µs 估算，RTT 只用来限制稳态窗口。</small>'+
    '<h4>六代单向二分带宽（GB/s，对数刻度）</h4><div id="cut"></div><small>前四项依次为 DGX-1、DGX-2、DGX A100 和 HGX H100。GB、VR 分别为 GB300 与 Vera Rubin NVL72。Rubin 取双向 3 TB/s，每条 Link 按等分容量估算。横轴按代际排列。</small>';
  paint('map',g.pairs,g.B,x=>x?bw(x):'无直连');
  const series=readings.flatMap((v,i)=>v?[[all[i].s.id,sizes.map(k=>v.bandwidth(k*1024))]]:[]);
  plot('curve',sizes.map(k=>k>=1024**2?'1 GB':k>=1024?k/1024+' MB':k+' KB'),series,'GB/s',sizes.indexOf(p.size),Math.max(0,series.findIndex(x=>x[0]===s.id)));
  const order=[0,1,4,2,3,5];
  plot('cut',['P100','V100','A100','H100','GB','VR'],topologies.map((a,i)=>[i?'固定端点':'各代标称',order.map(j=>a[j].cut)]),'GB/s',order.indexOf(p.sys),p.fixed);
}
let cached='', flows, other;
function showMoE(p) {
  const id=[p.ep,p.tokens,p.hot,p.merge,p.precision].join('/');
  if(cached!==id){
    flows=eps.map(ep=>NV.traffic({...p,ep}));other=NV.traffic({...p,tokens:p.batch*(p.scene?64:1)});cached=id;
  }
  const idx=eps.indexOf(p.ep), values=flows.map(t=>NV.evaluate(p,t));
  const {T,d,c,B,single,split,threshold,compute}=values[idx],m=NV.m;
  const pair=[values[idx],NV.evaluate(p,other)];
  if(p.scene)pair.reverse();
  const comparison=pair.map((a,i)=>'<div><b>'+(i?'Decode':'Prefill')+(p.scene===i?' · 当前':'')+' · '+num(p.batch*(i?1:64))+' token</b>'+
    '<br>非空 GPU 对平均发送 '+num(a.meanBytes/1024,2)+' KB'+
    '<br>最忙端点 '+MB(a.d.port.bytes)+' · '+us(a.d.single)+
    '<br>单域通信 '+us(a.singleTime)+' · 固定开销占 '+num(200*p.alpha/a.singleTime)+'%'+
    '<br>八卡分域通信 '+us(a.splitTime)+'</div>').join('');
  const phase=(n,a)=>'<div><b>'+n+'</b>'+[a.port,a.bridge].map((e,i)=>bar(e.key,MB(e.bytes)+' · '+us(e.us),e.us/a.split,i)).join('')+'<small>最忙端点均分至每条 Link 为 '+MB(a.laneBytes)+'，每条 '+bw(a.laneRate)+'。</small></div>';
  const line=(name,x,y)=>'<div class="row"><b>'+name+'</b><span>'+us(x)+' + '+us(compute)+' + '+us(y)+'</span></div><div class="track">'+[x,compute,y].map((z,i)=>'<i style="background:'+colors[i]+';width:'+100*z/(split+compute+2*p.alpha)+'%"></i>').join('')+'</div>';
  const token=p.tokens/2,src=p.ep/2;
  const example=NV.experts(token,p.hot,p.tokens),hosts=example.map(e=>Math.floor(e*p.ep/m.E));
  const remote=hosts.filter(x=>x!==src), rows=p.merge?new Set(remote).size:remote.length;
  const tiles=example.map((e,j)=>{
    const gpu=hosts[j];
    const cls=gpu===src?'local':hosts.filter(x=>x===gpu).length>1?'hot':'';
    return '<div class="'+cls+'">E'+e+'<b>G'+gpu+'</b>D'+(gpu>>3)+'</div>';
  }).join('');
  $('result').innerHTML='<b>'+m.name+'　·　单层 MoE　·　'+m.E/p.ep+' 个路由专家 / GPU</b>'+
    '<h4>同一批序列 · 两种负载</h4><div class="duo" id="comparison">'+comparison+'</div>'+
    '<small>平均发送量与最忙端点均按 Dispatch 统计。单域端点单向传输 '+MB(values[idx].kneeBytes)+' 的占用时间等于一次固定开销。通信时间含去回两次开销，不含计算。下方只展开当前场景。</small>'+
    '<div class="route">G'+src+' · token '+token+' → Top-'+m.K+' · 本次远端发送 <b>'+rows+' 行，'+num(rows*T.ds/1024)+' KB</b><div class="experts">'+tiles+'</div>'+
    '<small>从上到下为专家 E、GPU G 和八卡域 D。橙色表示同一远端收到了多个分支，灰色留在本地。单域方案中所有 GPU 同属一个域。</small></div>'+
    '<small>连续放置专家和 token，共享专家本地执行。热点比例决定有多少 token 必选 E0 至 E3。按目的 GPU 合并时，去程共享输入，回程在专家侧先做加权求和。</small>'+
    stats([['本地专家调用',num(T.local)],['远端发送行数',num(T.copies)],['Dispatch',MB(d.total)],['其中跨八卡域',MB(d.cross)]])+
    '<div class="duo">'+heat('send','Dispatch · MB')+heat('back','Combine · MB')+'</div>'+
    '<small>行发列收，本地灰色。两图同色标　0 <span class="heatkey"></span> '+MB(Math.max(...T.combine.flat()))+'。每行激活去程 '+T.ds/1024+' KB，回程 '+T.cs/1024+' KB。</small>'+
    '<h4>瓶颈链路占用时间</h4><div class="duo">'+phase('Dispatch',d)+phase('Combine',c)+'</div>'+
    key(['端点 TX / RX','八卡域 OUT / IN'])+
    '<p>端点单向 '+bw(B)+'。'+(p.ep===8?'所有数据均在同一域内。':'每个域每方向达到 <b>'+bw(threshold)+'</b> 后，两阶段均不再受跨域出口或入口限制。')+'</p>'+
    '<h4>通信时间估计（µs）与 EP 规模</h4><div id="curve"></div>'+
    '<small>保持全组 token 与专家编号不变，重新划分 GPU。跨域传输同时占用两侧端点、源域出口和目的域入口。每阶段取最慢资源，加一次固定开销，两阶段相加。</small>'+
    '<h4>单域链路占用下界（µs）</h4><div id="speed"></div><small>仅替换端点速率，GPU 数、端口利用率与路由不变。NVLink 4 也按理想单域计算。</small>'+
    '<h4>单层串行时间线（µs）</h4><div id="ratios">'+stats([
      ['单域单层',num(values[idx].singleLayer/1000,values[idx].singleLayer<100?3:2)+' ms'],['分域单层',num(values[idx].splitLayer/1000,values[idx].splitLayer<100?3:2)+' ms'],
      ['分域 / 单域 · 通信',num(values[idx].commRatio,2)+'×'],['分域 / 单域 · 单层',num(values[idx].layerRatio,2)+'×']])+'</div>'+key(['Dispatch','Expert GEMM','Combine'])+line('单域',d.single+p.alpha,c.single+p.alpha)+line('八卡分域',d.split+p.alpha,c.split+p.alpha)+
    '<small>假设每 GPU 持续 '+num(p.tf)+' TFLOPS。时间比仅限本层串行模型。最忙 GPU 承担 '+num(Math.max(...T.count))+' 次专家调用。计算仅含路由专家三次矩阵乘，假设无重叠。单域 / 分域链路下界 '+us(single)+' / '+us(split)+'。时间线另计每阶段 '+us(p.alpha)+' 的启动，不含打包与本地加权。</small>';
  const top=Math.max(...T.combine.flat());
  paint('send',T.dispatch,top,MB);paint('back',T.combine,top,MB);
  plot('curve',eps,[['单域',values.map(a=>a.singleTime)],['八卡分域',values.map(a=>a.splitTime)],['固定开销',eps.map(()=>2*p.alpha)]],'µs',idx);
  const times=NV.specs.map((spec,gen)=>NV.evaluate({...p,gen},T).single);
  $('speed').innerHTML=times.map((v,i)=>bar(NV.specs[i].name,us(v),v/times[0],i===p.gen?0:2)).join('');
}
function reset(){
  if(!moe) $('dst').max=71;
  fields.forEach(([id,n,a,d])=>$(id).value=d);
  update();
}
$('controls').oninput=update;$('reset').onclick=reset;reset();
let width=document.body.clientWidth;
new ResizeObserver(()=>{
  if(width!==document.body.clientWidth){width=document.body.clientWidth;update();}
  if(frameElement) frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+4)+'px';
}).observe(document.body);
