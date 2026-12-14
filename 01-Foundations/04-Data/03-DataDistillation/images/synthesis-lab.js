const $ = selector => document.querySelector(selector);
const costMode = location.hash !== '#tail';
const fields = costMode ? [
  ['pa','A 通过率 (%)',40,0,100],['pb','B 通过率 (%)',20,0,100],
  ['ka','A 候选数',2,0,12],['kb','B 候选数',4,0,12],
  ['ca','A 单次成本',5,1,30],['cb','B 单次成本',1,1,30]
] : [['p0','初始尾部 (%)',5,0,100],['rho','尾部保留 (%)',80,0,100],
     ['alpha','真实注入 (%)',20,0,100],['rounds','轮数',20,1,100]];
$('#title').textContent = costMode ? '多教师的候选预算' : '三种历史数据更新策略';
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
    const points = values.map((v,i) => x(i)+','+y(v)).join(' ');
    parts.push('<polyline fill="none" stroke="'+colors[j]+'" stroke-width="3" points="'+points+'"/>');
    values.forEach((v,i) => parts.push('<circle cx="'+x(i)+'" cy="'+y(v)+'" r="2.5" fill="'+colors[j]+'"><title>'+labels[j]+' · '+i+' · '+v.toFixed(3)+'%</title></circle>'));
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
    const [a,b,ka,kb,ca,cb] = vals;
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
    const values = f => Array.from({length:13},(_,i) => 100*f(i).pass);
    plot([values(i=>calc(i,0)),values(i=>calc(0,i)),values(i=>calc(ka,i))],['仅 A','仅 B','固定 A，增加 B'],100,'横轴为扫描的候选数，纵轴为任务通过率。路由切换改变调用成本，同一独立性假设下覆盖曲线重合。');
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
