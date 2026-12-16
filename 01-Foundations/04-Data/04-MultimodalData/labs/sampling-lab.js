const mode = new URLSearchParams(location.search).get('mode') || 'image';
const field = id => document.getElementById(id);
const palette = ['#137a70','#4775a8','#ad6329'];
const titles = {image:'图像分辨率与视觉位置', video:'视频采样与时间合并', robot:'机器人时间同步误差'};
document.querySelector('h2').textContent = titles[mode];
const settings = {
  image:[['w','宽度（px）',[224,448,720,1024,1025,1536,2048],1024],['h','高度（px）',[224,448,720,1024,1536],1024],['p','Patch 边长',[14,16,32],16],['m','空间合并边长',[1,2,4],2]],
  video:[['sec','时长（s）',[1,5,10,30,60],10],['fps','原始 FPS',[24,30,60],24],['h','分辨率（p）',[360,720,1080],720],['rate','采样 FPS',[1,2,4,8,12,24],2],['merge','时间合并帧数',[1,2,4],1]],
  robot:[['v','末端速度（m/s）',[0,.3,.6,.9,1.2,1.5],.9],['dt','时钟偏差（ms）',[-80,-40,-20,0,10,20,40,80],40]]
};
for (const [key,title,values,initial] of settings[mode]) {
  const label = document.createElement('label');
  label.textContent = title;
  const select = document.createElement('select');
  select.id = key;
  for (const v of values) select.add(new Option(String(v),v,false,v===initial));
  label.append(select); field('controls').append(label);
  select.addEventListener('change', render);
}
const value = key => Number(field(key).value);
const fmt = n => n.toLocaleString('en-US',{maximumFractionDigits:2});
function plot(xs, series, xlabel, ylabel, selected) {
  const maxY = Math.max(1,...series.flatMap(s => xs.map(s.fn)));
  const x = n => 74 + 530*(n-xs[0])/(xs.at(-1)-xs[0]);
  const y = n => 174-136*n/maxY;
  let parts = ['<svg viewBox="0 0 640 220" role="group" aria-label="'+ylabel+'随'+xlabel+'变化">'];
  for(let i=0;i<=4;i++){
    const tick = i*maxY/4;
    parts.push('<path stroke="#dae4e9" d="M74 '+y(tick)+'H604"/><text x="66" y="'+(y(tick)+4)+'" text-anchor="end">'+fmt(tick)+'</text>');
  }
  xs.forEach(n=>parts.push('<text x="'+x(n)+'" y="193" text-anchor="middle">'+n+'</text>'));
  parts.push('<text x="74" y="21">'+ylabel+'</text><text x="320" y="215">'+xlabel+'</text><path stroke="#85989e" stroke-dasharray="4 4" d="M'+x(selected)+' 32V174"/>');
  series.forEach(({label,fn},i)=>{
    const coords=xs.map(n=>x(n)+','+y(fn(n))).join(' ');
    parts.push('<polyline points="'+coords+'" fill="none" stroke="'+palette[i]+'" stroke-width="2.5"/>');
    for(const n of xs){
      const tip=label+' · '+xlabel+' '+n+' · '+ylabel+' '+fmt(fn(n));
      parts.push('<circle tabindex="0" aria-label="'+tip+'" cx="'+x(n)+'" cy="'+y(fn(n))+'" r="3.8" fill="'+palette[i]+'"><title>'+tip+'</title></circle>');
    }
  });
  field('chart').innerHTML=parts.join('')+'</svg>';
  field('legend').innerHTML=series.map((s,i)=>'<span style="color:'+palette[i]+'">● '+s.label+'</span>').join('　');
  field('readout').textContent='虚线为当前工作点，聚焦或指向采样点可读取数值。';
  field('chart').querySelectorAll('circle').forEach(c=>{
    for(const event of ['focus','mouseenter']) c.addEventListener(event,()=>field('readout').textContent=c.getAttribute('aria-label'));
  });
}
function render(){
  if(mode==='image'){
    const w=value('w'),h=value('h'),p=value('p'),m=value('m'), a=imageBudget(w,h,p,m);
    field('path').textContent='RGB8 → '+Math.ceil(h/p)+' × '+Math.ceil(w/p)+' Patch → '+m+' × '+m+' 空间合并 → '+a.rows+' × '+a.cols+' 网格';
    const scale=140/Math.max(a.rows,a.cols);
    field('grid').className='grid';Object.assign(field('grid').style,{width:a.cols*scale+'px',height:a.rows*scale+'px',backgroundSize:Math.max(2,scale)+'px '+Math.max(2,scale)+'px'});
    field('result').textContent='解码 '+(a.bytes/1e6).toFixed(2)+' MB　视觉位置 '+fmt(a.positions);
    plot([224,448,720,1024,1536,2048],[1,2,4].map(m=>({label:m+' × '+m+' 合并',fn:w=>imageBudget(w,h,p,m).positions})),'宽度（px）','视觉位置数',w);
    field('note').textContent='网格缩略显示。固定高度与 Patch，边界补齐，不计特殊 Token。线段连接离散样点。';
  } else if(mode==='video'){
    const s=value('sec'),fps=value('fps'),r=value('rate'),h=value('h'),m=value('merge'),a=videoBudget(s,fps,r,h,m);
    field('path').textContent=a.input+' 帧 → 采样 '+a.kept+' 帧 → '+a.groups+' 个时间组 × '+a.frame.rows+' × '+a.frame.cols+' 空间位置';
    const tiles = [];
    const shown = Math.min(a.kept, 16);
    for (let i=0; i<shown; i++) {
      const left=24+i*36;
      const tint = Math.floor(i/m)%2 ? '#d2dfea' : '#c8e5dc';
      tiles.push('<rect x="'+left+'" y="4" width="32" height="24" fill="'+tint+'"/><text x="'+(left+16)+'" y="21" text-anchor="middle">'+(i+1)+'</text>');
      if (i%m===0) tiles.push('<path stroke="#287668" d="M'+left+' 32 h'+(Math.min(m,shown-i)*36-4)+'"/>');
    }
    field('grid').innerHTML='<svg viewBox="0 0 640 58" aria-label="采样帧按时间合并"><g font-size="13">'+tiles.join('')+'</g><text x="24" y="53" font-size="13">采样帧序号 · 横线表示一组（显示前 '+shown+' 帧）</text></svg>';
    field('result').textContent='解码 '+(a.rawBytes/1e6).toFixed(1)+' MB　采样后 '+(a.keptBytes/1e6).toFixed(1)+' MB　保留 '+fmt(100*a.kept/a.input)+'%　视觉位置 '+fmt(a.positions);
    plot([1,2,4,8,12,24],[1,2,4].map(m=>({label:m+' 帧 / 组',fn:r=>videoBudget(s,fps,r,h,m).positions})),'采样 FPS','视觉位置数',r);
    field('note').textContent='16∶9、RGB8、Patch 16、空间合并 2 × 2。时间合并在抽帧后进行，末组补齐。';
  } else {
    const v=value('v'),dt=value('dt'),error=offsetError(v,dt);
    field('path').textContent='相机观测 x = 0 mm → 动作对应位置 x = '+fmt(v*dt)+' mm';
    const origin=320, action=origin+2*v*dt;
    field('grid').innerHTML='<svg viewBox="0 0 640 82" aria-label="观测位置与动作位置"><path stroke="#a4b8bd" d="M66 39H574"/><circle cx="'+origin+'" cy="39" r="6" fill="#4775a8"/><circle cx="'+action+'" cy="39" r="9" stroke="#ad6329" stroke-width="3" fill="none"/><text x="320" y="19" text-anchor="middle">观测点</text><text x="'+action+'" y="72" text-anchor="middle">动作 · '+fmt(v*dt)+' mm</text></svg>';
    field('result').textContent='位置误差 '+error.toFixed(1)+' mm　5 mm 容差允许偏差 '+(v?fmt(5/v)+' ms':'任意（静止）');
    const speeds=[...new Set([v,.3,1.5])];
    plot([-80,-40,-20,0,10,20,40,80],speeds.map(speed=>({label:speed+' m/s',fn:dt=>offsetError(speed,dt)})),'时钟偏差（ms）','位置误差（mm）',dt);
    field('note').textContent='匀速直线运动；曲线给出误差绝对值，带符号的位置保留偏差方向。';
  }
}
render();

// The book and the experiments share an origin, so each panel can fit its content.
if (window.frameElement) {
  new ResizeObserver(() => {
    window.frameElement.style.height = Math.ceil(document.body.getBoundingClientRect().height + 4) + 'px';
  }).observe(document.body);
}
