const $ = selector => document.querySelector(selector);
const qualityMode = location.hash === '#quality';
const costMode = !qualityMode && location.hash !== '#tail';
const fields = costMode ? [
  ['pa','A 通过率 (%)',40,0,100],['pb','B 通过率 (%)',20,0,100],
  ['ka','A 候选数',2,0,12],['kb','B 候选数',4,0,12],
  ['ca','A 单次成本',5,1,30],['cb','B 单次成本',1,1,30],
  ['pr','预填充 tok/s',512,64,2048],['dr','解码 tok/s',32,4,128],
  ['vt','验证 ms/条',10,0,500],['et','环境 ms/条',50,0,1000]
] : qualityMode ? [['prior','教师正确率 (%)',10,0,100],['sens','正确接受率 (%)',95,0,100],['fp','误接受率 (%)',5,0,100]] : [['p0','初始尾部 (%)',5,0,100],['rho','尾部保留 (%)',80,0,100],
     ['alpha','真实注入 (%)',20,0,100],['rounds','轮数',20,1,100]];
$('#title').textContent = costMode ? '多教师的候选预算' : qualityMode ? '教师能力与验证器质量' : '三种历史数据更新策略';
for (const [id, name, value, min, max] of fields) {
  const label = document.createElement('label');
  label.textContent = name;
  const input = document.createElement('input');
  Object.assign(input,{id,type:'range',value,min,max,defaultValue:value,required:true});
  label.append(input);
  $('#controls').append(label);
}
if (costMode) $('#controls').insertAdjacentHTML('beforeend','<label>执行结构<select id="policy"><option>并行批采样</option><option>B 失败再调用 A</option></select></label>');
if (costMode) $('#controls').insertAdjacentHTML('beforeend','<label>A 的网络<select id="arch"><option>500B-A40</option><option>50B Dense</option></select></label>');
$('#controls').onsubmit = e => e.preventDefault();
const colors = ['#21669a','#b85c13','#00837c'];
function plot(series, labels, ymax, units) {
  const svg = $('svg');
  const n = series[0].length - 1;
  const x = i => 55 + i * 575 / n;
  const y = v => 173 - v * 155 / ymax;
  const parts = [];
  for (let i=0;i<=4;i++) {
    const v = ymax*i/4;
    parts.push('<path stroke="#cad9d9" d="M55 '+y(v)+'h575"/><text x="49" y="'+(y(v)+4)+'" text-anchor="end">'+Number(v.toFixed(2))+'%</text>');
  }
  series.forEach((values,j) => {
    const points = values.flatMap((v,i) => v === null ? [] : [x(i)+','+y(v)]).join(' ');
    parts.push('<polyline fill="none" stroke="'+colors[j]+'" stroke-width="3" points="'+points+'"/>');
    values.forEach((v,i) => v !== null && parts.push('<circle cx="'+x(i)+'" cy="'+y(v)+'" r="2.5" fill="'+colors[j]+'"><title>'+labels[j]+' · '+i+' · '+v.toFixed(3)+'%</title></circle>'));
  });
  for (const i of new Set([0, Math.round(n/2), n])) parts.push('<text x="'+x(i)+'" y="198" text-anchor="middle">'+i+'</text>');
  svg.innerHTML = parts.join('');
  $('.legend').innerHTML = labels.map((l,i) => '<span style="color:'+colors[i]+'">━ '+l+'</span>').join('');
  $('#axis').textContent = units;
}
function update() {
  if (!$('#controls').checkValidity()) return;
  const vals = fields.map(([id]) => +$('#'+id).value);
  if (costMode) {
    const [a,b,ka,kb,ca,cb,pr,dr,vt,et] = vals;
    const calc = (i,j) => production(a/100,b/100,i,j,ca,cb,$('#policy').selectedIndex===1);
    const r = calc(ka,kb);
    const moe = $('#arch').selectedIndex === 0;
    const network = moe ? '48 层 MoE（256 选 16 + 共享专家）' : '64 层 Dense（48 GDN + 16 GQA）';
    const activeFfn = moe ? 48 * 17 * 2176 : 64 * 30720;
    const ffnGflops = 6 * 6144 * activeFfn / 1e9;
    const blocks = ['A · '+network+' × '+ka,'B · 64 层 Dense（48 GDN + 16 GQA）× '+kb];
    $('#path').textContent = $('#policy').selectedIndex ? blocks[1]+' → 全部失败 → '+blocks[0]+' → 验证' : '同一任务 → '+blocks.join(' ∥ ')+' → 分别验证、每题至多保留一条';
    $('output').textContent = '任务通过率 '+(100*r.pass).toFixed(2)+'%　每题成本 '+r.cost.toFixed(2)+'　每个通过任务 '+(r.pass ? r.unit.toFixed(2) : '无有效产出');
    $('output').textContent += '　A 单 token 的 FFN 矩阵乘 '+ffnGflops.toFixed(2)+' GFLOPs';
    const usage = systemCost(costProfile,moe,ka,kb,b/100,$('#policy').selectedIndex===1,r.pass,pr,dr,vt,et);
    const per = n => r.pass ? (n/r.pass).toFixed(2) : '—';
    $('#detail').innerHTML = '<p>每个通过任务（期望） · 输入 '+per(usage.input)+' token，生成 '+per(usage.output)+
      ' token；预填充 / 解码 '+per(usage.pre/1e12)+' / '+per(usage.dec/1e12)+' TFLOP；教师 '+per(usage.gpu)+
      ' GPU·s，验证 '+per(usage.verify)+' worker·s，环境 '+per(usage.env)+' worker·s。</p><p>连续负载预算 1 GPU·h：约 '+
      usage.perGpuHour.toFixed(1)+' 个通过任务；无排队任务完成时间 P95 '+usage.p95.toFixed(2)+
      ' s。假设单候选独占副本，MoE 8 卡、Dense 4 卡，候选可并行。速率和卡数是可替换的算例条件。</p>';
    const values = f => Array.from({length:13},(_,i) => 100*f(i).pass);
    plot([values(i=>calc(i,0)),values(i=>calc(0,i)),values(i=>calc(ka,i))],['仅 A','仅 B','固定 A，增加 B'],100,'横轴为扫描的候选数，纵轴为任务通过率。路由切换改变调用成本，同一独立性假设下覆盖曲线重合。');
  } else if (qualityMode) {
    const [p,s,f] = vals;
    const r = quality(p/100,s/100,f/100);
    $('#path').textContent = '每 1,000 条候选：正确接受 '+(10*p*s/100).toFixed(1)+' 条，错误接受 '+(10*(100-p)*f/100).toFixed(1)+' 条（期望）';
    $('output').textContent = 'Generation Yield '+(100*r.yieldRate).toFixed(1)+'%　Label Precision '+
      (r.precision === null ? '无接受样本' : (100*r.precision).toFixed(1)+'%');
    const pct = 100*(r.precision || 0);
    $('#detail').innerHTML = r.precision === null ? '' : '<div style="margin:10px 0;height:12px;background:linear-gradient(to right,#00837c '+pct+'%,#b85c13 '+pct+'%)"></div><small>绿色 · 正确　橙色 · 误收</small>';
    const curves = [1,5,10].map(rate=>Array.from({length:101},(_,i)=>{
      const v=quality(i/100,s/100,rate/100).precision;
      return v===null ? null : 100*v;
    }));
    plot(curves,['误接受率 1%','误接受率 5%','误接受率 10%'],100,'横轴为教师正确率（%），纵轴为筛选后正确率（%）。黑点是当前工作点，三条曲线固定误接受率。');
    if(r.precision!==null) $('svg').insertAdjacentHTML('beforeend','<circle fill="#151515" r="5" cx="'+(55+575*p/100)+'" cy="'+(173-155*r.precision)+'"/>');
  } else {
    const [p,r,a,n] = vals;
    const series = Object.values(tailSeries(p/100,r/100,a/100,n)).map(v=>v.map(d=>100*d));
    $('#path').textContent = '上一轮数据池 → 保留 '+r+'% 的尾部质量 → 替换 / 混入 '+a+'% 真实数据 / 等量追加到历史池';
    const labels = ['全量替换','固定比例混合','等量追加'];
    $('output').textContent = labels.map((l,i)=>l+' '+series[i][n].toFixed(3)+'%').join('　');
    plot(series,labels,Math.max(1,p),'横轴为迭代轮数，纵轴为数据池中的长尾样本比例。追加策略每轮新增一个初始池大小的合成批次。');
  }
}
$('#controls').oninput = update;
$('#reset').onclick = () => { $('#controls').reset(); update(); };
update();
function resize() {
  if (window.frameElement) window.frameElement.style.height = Math.ceil($('main').getBoundingClientRect().height+4)+'px';
}
new ResizeObserver(resize).observe($('main'));
