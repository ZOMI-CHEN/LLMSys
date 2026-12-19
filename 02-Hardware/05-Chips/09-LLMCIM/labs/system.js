// Views share model.js with the command-line checks.
const rates=[32,64,128,192,256,384,512,768,1024,1536,2048];
const slots=[1,2,4,8,16,32,64];
const capacities=[256,512,1024,2048,4096,8192,16384];
const rows=[1,4,16,32,64,128,256,512];
const pathSettings=[
  ["DDR 带宽",rates,256,"GB/s"],["权重 SRAM",capacities,2048,"KiB"],
  ["并行槽位",slots,16,"个"],["每块列数",[64,128,256,512],256,"列"],
  ["普通 SRAM",["单缓冲","双缓冲"],"双缓冲"],["输入 M",rows,64,"行"]
];
const routes=["N","集中","本地","分层"];
const linkSettings=[
  ["参与芯片",workers,8,"颗"],["单向 D2D",[16,32,64,128,256],64,"GB/s"],
  ["输入 M",rows,1,"行"],["切分及归约",["N · 拼接","K · 集中","K · 本地预归约","K · 分层"],"K · 分层"]
];
function timeline(events,labels,colors,from,to,offset=1){
  const pct=t=>100*(t-from)/(to-from);
  return '<div class="timing">'+labels.map((label,i)=>'<div>'+label+'</div><div class="lane">'+
    events.map((row,j)=>{
      if(!row[i]) return "";
      const [a,b]=row[i], width=pct(b)-pct(a);
      return '<span title="'+(j+offset)+' · '+a.toFixed(4)+' – '+b.toFixed(4)+' μs" style="background:'+colors[i]+';left:'+pct(a)+'%;width:'+width+'%">'+(width>8?j+offset:'')+'</span>';
    }).join('')+'</div>').join('')+'<div>μs</div><div class="axis">'+[0,1,2,3,4].map(i=>'<span>'+fmt(from+i*(to-from)/4)+'</span>').join('')+'</div></div>';
}
function paths(bw,s,p,n,mode,m) {
  const buffers=mode==="双缓冲"?2:1;
  const run=(b=bw,c=s,q=p,d=buffers)=>projection(b,c,q,n,d,m);
  const t=run(), single=run(bw,s,p,1), double=run(bw,s,p,2);
  const scan=slots.map(q=>run(bw,s,q));
  const serial=pipeline(true), pipe=pipeline(false);
  const example=e=>timeline(e.events,['装载','计算','输出'],['#b86910','#007765','#8954ab'],0,serial.time);
  return path('DMA · '+t.commands+' 次<br>'+t.bytes/2**20+' MiB','每波至多 '+t.lanes+' 块<br>'+t.lanes*n*256/1024+' KiB','阵列利用率<br>'+fmt(t.utilization)+'%')+
    '<p>全投影 <b>'+fmt(t.time)+' μs</b>，有效吞吐 <b>'+fmt(t.tops)+' TOPS</b>。单缓冲 '+fmt(single.time)+' μs，双缓冲 '+fmt(double.time)+' μs。阵列执行乘加的时间占比 '+fmt(100*t.busy/t.time)+'%，还要扣除空槽才能得到利用率。</p>'+
    '<section><h4>首组输出的最后四波 · 编号为 K 块次序</h4>'+
    timeline(t.events,['DDR','写阵列','乘加','转 BF16'],['#b86910','#166ea8','#007765','#8954ab'],t.events[0][0][0],t.events.at(-1)[3][1],21)+
    '<small>灰底表示该行未绘制任务。前 20 波省略，源数据在普通 SRAM 释放后可覆盖。第 24 波完成后才转换。</small></section>'+
    '<small>满波稳态下，'+(isFinite(t.crossover)?'DDR 达到 '+fmt(t.crossover)+' GB/s 后，预取可在下一次写阵列前完成。':'仅 DMA 启动就占满预取窗口，提高带宽也无法完全隐藏搬运。')+'不含尾波和输出。</small>'+
    '<div class="curves">'+
    plot('有效利用率 (%) / DDR 带宽 (GB/s)',rates,[1,2].map(d=>rates.map(b=>run(b,s,p,d).utilization)),['单缓冲','双缓冲'],rates.indexOf(bw),{active:buffers-1})+
    plot('有效利用率 (%) / 并行槽位',slots,[scan.map(t=>t.utilization)],['利用率'],slots.indexOf(p),{log:true})+
    plot('DMA 命令数 / SRAM (KiB)',capacities,[1,2].map(d=>capacities.map(c=>run(bw,c,p,d).commands)),['单缓冲','双缓冲'],capacities.indexOf(s),{log:true,step:true})+
    plot('吞吐 (TOPS) / 并行槽位',slots,[scan.map(t=>t.tops)],['有效吞吐'],slots.indexOf(p),{log:true})+'</div>'+
    '<section><h4>独立校准例 · 固定 8 / 5 / 2 μs</h4>串行 '+serial.time+' μs'+example(serial)+'理想流水 '+pipe.time+' μs · '+fmt(serial.time/pipe.time)+'×'+example(pipe)+
    '<small>两图均从零开始，四个任务各自有完整输出。上方参数只控制全投影。容量、槽位横轴按倍数排列。</small></section>';
}
function links(p,bw,m,choice){
  const i=linkSettings[3][1].indexOf(choice), r=routes[i];
  const t=network(p,bw,m,r), at=workers.indexOf(p);
  const series=routes.map(route=>workers.map(q=>network(q,bw,m,route)));
  const curve=(name,key,div=1)=>plot(name+' / 芯片数', workers,series.map(line=>line.map(v=>v[key]/div)),['N 拼接','K 集中','K 本地','K 分层'],at,{log:true,active:i});
  const rates=[16,64,256];
  if(!rates.includes(bw)) rates.push(bw);
  const allocation=t.loads.map((count,j)=>
    '<span>C'+j+'<strong style="background-size:'+100*count/t.loads[0]+'% 100%">'+count+'</strong></span>').join('');
  const parts=['mac','add','startup','transfer'];
  return path('根端发 X<br>'+fmt(t.inputBytes/1024)+' KiB',r==='N'?'分列计算<br>各自归约':'跨芯部分和<br>'+t.packets+' 份 · '+t.rounds+' 轮',r==='N'?'接收 BF16<br>'+fmt(t.outputBytes/1024)+' KiB':'根端合并<br>输出留本地')+
    '<section><h4>各芯片的 '+(r==='N'?'N 列块':'K 行块')+' 分配 · C0 为根端</h4><div class="chips">'+allocation+'</div>'+
    '<small>数字为块数，填色相对最忙芯片。'+(t.loads[0]===t.loads.at(-1)?'整块均分。':'每颗芯片的乘加时间由本地块数决定，先完成的芯片等待同步。')+'</small></section>'+
    '<section>总计 <b>'+fmt(t.time)+' μs</b> · 加速 <b>'+fmt(t.speed)+'×</b> · 扩展效率 <b>'+fmt(t.efficiency)+'%</b>'+
    '<div class="bar">'+parts.map((key,j)=>'<span style="width:'+100*t[key]/t.time+'%;background:'+palette[j]+'"></span>').join('')+'</div>'+
    '<div class="key">'+parts.map((key,j)=>'<span style="border-color:'+palette[j]+'">'+['乘加','归约加法','启动','传输'][j]+' '+fmt(t[key])+' μs</span>').join('')+'</div></section>'+
    '<small>全网 '+fmt(t.traffic/1024)+' KiB，其中部分和 '+fmt(t.reduction/1024)+' KiB。关键路径传输 '+fmt(t.critical/1024)+' KiB，含启动占用 '+fmt(t.startup+t.transfer)+' μs。各阶段串行，树内同轮并发。</small>'+
    '<small>'+(p===1?'单芯片基线，无 D2D 传输。':isFinite(t.breakeven)?'单向带宽超过 '+fmt(t.breakeven)+' GB/s 时，当前方案快于单芯片。':'固定启动与计算开销已达单芯片时间，加宽链路无法获得加速。')+'</small>'+
    '<div class="curves">'+
    curve('加速比 (×)','speed')+
    plot('当前方案的扩展效率 (%) / 芯片数',workers,rates.map(b=>workers.map(q=>network(q,b,m,r).efficiency)),rates.map(b=>b+' GB/s'),at,{log:true,active:rates.indexOf(bw)})+
    curve('部分和总量 (KiB)','reduction',1024)+
    curve('通信时间含启动 (μs)','startupPlusTransfer')+'</div>'+
    '<small>横轴按倍数排列。集中归约发送原始部分和。本地与分层方案的总量曲线重合，接收轮数不同。每芯片 32 TOPS，启动 0.1 μs/条，向量加法 256 G 个元素/s。</small>';
}
