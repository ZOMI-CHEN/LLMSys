const mode=location.search.slice(1), main=document.querySelector('main'), view=document.querySelector('article');
const specs={
 bits:[],digital:[['输入位宽',[4,8],8],['权重位宽',[4,8],8],['点积长度 K',[4,16,64,256,1024],1024],['每拍输入位数',[1,2,4],1]],
 adc:[['同时激活行数 L',[4,8,16,32,64,128,256],16],['ADC 位宽',[3,4,6,8],4],['满量程 A（μA）',[2,4,8,16,32,64,128,256],8]]};
const values=[],initial=[1,1,0,1];let x=initial.slice(),w=initial.slice();
document.querySelector('h3').textContent={bits:'单比特数字存算数据通路',digital:'数字存算位宽与周期',adc:'单阵列的电流与 ADC 读出'}[mode];
for(const [i,[label,options,def]] of specs[mode].entries()){
 const el=document.createElement('label');el.textContent=label;const sel=document.createElement('select');
 for(const op of options)sel.add(new Option(op,op));sel.value=values[i]=def;
 sel.onchange=()=>{values[i]=+sel.value;render()};el.append(sel);document.querySelector('section').append(el);
}
function bars(label,pairs){
 const max=Math.max(...pairs.map(p=>p[1]),1);
 return '<h4>'+label+'</h4>'+pairs.map(([key,v])=>'<div class="track"><b>'+key+'</b><i style="width:'+v/max*55+'%"></i>'+v+'</div>').join('');
}
function bits(){
 const prod=x.map((v,i)=>v*w[i]),sum=prod.reduce((a,b)=>a+b);
 const lanes = prod.map((product, index) => {
   const renderBit = (label, value) =>
     '<button data-row="'+label+'" data-i="'+index+'" aria-label="'+label+' 第 '+(index+1)+' 路" aria-pressed="'+Boolean(value)+'">'+value+'</button>';
   return '<div class="lane">'+renderBit('输入 X', x[index])+renderBit('权重 W', w[index])+
     '<span class="product" data-active="'+product+'">'+product+'</span></div>';
 }).join('');
 view.innerHTML = '<p>点击输入位或权重位，查看哪一路乘积发生了变化。</p>'+
   '<div class="network"><div class="rowlabels"><b>输入 X</b><b>权重 W</b><b>局部积</b></div>'+lanes+'</div>'+
   '<output class="sum">Σ = '+sum+'</output><p class="equation">y = '+prod.join(' + ')+' = '+sum+'</p><button id="reset">恢复原算例</button>';
 view.querySelectorAll('[data-row]').forEach(b=>b.onclick=()=>{const arr=b.dataset.row==='输入 X'?x:w;arr[b.dataset.i]^=1;render();view.querySelector('[data-row="'+b.dataset.row+'"][data-i="'+b.dataset.i+'"]').focus()});
 view.querySelector('#reset').onclick=()=>{x=initial.slice();w=initial.slice();render()};
}
function digital(){
 const [bx,bw,k,r]=values, xm=2**bx-1,wm=2**bw-1, width=n=>Math.ceil(Math.log2(n*xm*wm+1));
 let acc=0,steps=[];
 for(let a=0;a<bx;a+=r){
  let h=0;for(let i=0;i<k;i++)h+=(((3*i+1)&xm)>>a & (2**r-1))*((5*i+3)&wm);
  acc+=h*2**a;steps.push('<span class="chip">第 '+String(steps.length+1)+' 拍　'+h+' × 2<sup>'+a+'</sup> → '+acc+'</span>');
 }
 view.innerHTML='<output>精确累加器 '+width(k)+' bit　·　输入处理 '+Math.ceil(bx/r)+' 拍</output><h4>位平面配对</h4><div class="grid" style="grid-template-columns:repeat('+bw+',1fr)">'+Array.from({length:bx*bw},(_,i)=>'<span title="输入位 '+Math.floor(i/bw)+'，权重位 '+i%bw+'" style="background:'+(['#d5eee6','#e3ecf7'][Math.floor(i/bw/r)%2])+'">2<sup>'+(Math.floor(i/bw)+i%bw)+'</sup></span>').join('')+'</div><small>行是输入位，列是权重位。每组同色行在同一拍处理。</small><h4>寄存器逐拍更新</h4>'+steps.join('')+bars('每拍并行度与输入处理拍数',[1,2,4].map(v=>[v+' bit/拍',Math.ceil(bx/v)]))+bars('点积长度与累加器位宽（bit）',[4,16,64,256,1024].map(n=>['K='+n,width(n)]))+'<small>第 i 项取 X=(3i+1) mod 2ᵇˣ、W=(5i+3) mod 2ᵇʷ，i 从 0 开始。权重位平面并行。</small>';
}
const teal = '#137b73', blue = '#3569b3', orange = '#ce6325';
const ticks = max => [0, max/4, max/2, 3*max/4, max];
const fmt = n => Number(n.toPrecision(3));
function chart(title, unit, axis, xTicks, ymax, caption, draw, labels = xTicks) {
  const x = v => 56 + 243 * v / xTicks.at(-1);
  const y = v => 152 - 124 * v / ymax;
  const line = (points, color, dash = '') =>
    `<polyline points="${points.map(([a,b]) => x(a)+','+y(b)).join(' ')}" fill="none" stroke="${color}" stroke-width="2" stroke-dasharray="${dash}"/>`;
  const mark = (a,b,color) => `<circle cx="${x(a)}" cy="${y(b)}" r="4" stroke="white" stroke-width="1.5" fill="${color}"/>`;
  return `<figure><h4>${title}</h4><svg viewBox="0 0 328 194" role="img" aria-label="${title}，${axis}与${unit}">
    <text x="43" y="15">${unit}</text>
    ${(ymax===10 ? [0,2,4,6,8,10] : ticks(ymax)).map(v=>`<path d="M43 ${y(v)}H312" stroke="#dee7eb"/><text x="37" y="${y(v)+4}" text-anchor="end">${fmt(v)}</text>`).join('')}
    ${xTicks.map((v,i)=>`<text x="${x(v)}" y="169" text-anchor="middle">${labels[i]}</text>`).join('')}
    <text x="176" y="189" text-anchor="middle">${axis}</text>
    ${draw({x,y,line,mark})}</svg><figcaption>${caption}</figcaption></figure>`;
}
function adc() {
  main.className = 'adc';
  const [rows,bits,range] = values;
  const levels = 2**bits-1;
  // Binomial probabilities for independent input and weight bits.
  const prob = [0.75**rows];
  for (let j=0; j<rows; j++) prob.push(prob[j]*(rows-j)/(j+1)/3);
  function rmse(limit, codes) {
    const step = limit/codes;
    return Math.sqrt(prob.reduce((sum,p,j) => {
      const code = Math.min(codes,Math.round(j/step));
      return sum+p*(code*step-j)**2;
    },0));
  }
  const overflow = 100*prob.slice(range+1).reduce((sum,p)=>sum+p,0);
  const metrics = [
    ['量化步长',(range/levels).toFixed(3)+' μA'],
    ['均方根误差',rmse(range,levels).toFixed(3)+' μA'],
    ['越量程概率',overflow>0 && overflow<0.01 ? '<0.01%' : fmt(overflow)+'%'],
    ['每列 256 项',256/rows+' 次转换']
  ];
  const mean = rows/4;
  const end = Math.min(rows, 4*Math.ceil((mean+4*Math.sqrt(3*rows/16))/4));
  const distribution = chart('列电流分布','概率 (%)','列电流 (μA)',ticks(end),
    4*Math.ceil(Math.max(...prob)*25),`均值 ${mean} μA · 橙色表示超过 ${range} μA 的电流`,
    ({x,y}) => {
      const width = Math.min(20,205/end);
      return prob.slice(0,end+1).map((p,i) =>
        `<rect x="${x(i)-width/2}" y="${y(100*p)}" width="${width}" height="${152-y(100*p)}" fill="${i>range?orange:teal}"><title>${i} μA · ${fmt(p*100)}%</title></rect>`).join('');
    });
  const transfer = chart('ADC 量化阶梯','重建电流 (μA)','输入电流 (μA)',
    [0,range/4,range/2,range*0.75,range,range*1.25],range,
    `虚线为理想响应 · 橙色区超过满量程，输出保持最大码 ${levels}`,
    ({x,line}) => {
      const steps = [[0,0]];
      for(let c=1;c<=levels;c++) {
        const edge = (c-0.5)*range/levels;
        steps.push([edge,(c-1)*range/levels],[edge,c*range/levels]);
      }
      steps.push([range,range]);
      return `<rect x="${x(range)}" y="28" width="48.6" height="124" fill="#fce6cf" opacity=".7"/>`+
        line([[0,0],[range,range]],'#849bac','4 4')+line(steps,blue)+
        line([[range,range],[range*1.25,range]],orange);
    });
  const alternate = bits===8 ? 6 : bits===3 ? 4 : bits+2;
  const limits = specs.adc[2][1];
  const series = b => limits.map((a,i)=>[i,rmse(a,2**b-1)]);
  const current = series(bits), comparison = series(alternate);
  const index = limits.indexOf(range);
  const error = chart('满量程与误差','RMSE (μA)','满量程 (μA，逐档翻倍)',
    limits.map((_,i)=>i),Math.max(...current.concat(comparison).map(p=>p[1]))*1.05,
    `<i style="background:${teal}"></i>${bits} bit　<i style="background:${blue}"></i>${alternate} bit　橙点为当前设置`,
    ({line,mark}) => line(comparison,blue,'5 3')+line(current,teal)+
      current.map(([i,v])=>mark(i,v,i===index?orange:teal)).join(''),limits);
  const lengths = specs.adc[0][1];
  const width = chart('完整计数所需位宽','位宽 (bit)','同时激活行数',
    lengths.map((_,i)=>i),10,`${rows} 行有 ${rows+1} 种计数，至少需要 ${Math.ceil(Math.log2(rows+1))} bit。虚线为当前 ADC 位宽。`,
    ({x,y,line})=>lengths.map((n,i)=>{
      const b=Math.ceil(Math.log2(n+1));
      return `<rect x="${x(i)-10}" y="${y(b)}" width="20" height="${152-y(b)}" rx="2" fill="${n===rows?'#f1a56d':'#93b8d9'}"/><text x="${x(i)}" y="${y(b)+14}" text-anchor="middle" fill="#183746">${b}</text>`;
    }).join('')+line([[0,bits],[6,bits]],teal,'4 4'),lengths);
  view.innerHTML = '<output>'+metrics.map(([label,value])=>`<span>${label}<strong>${value}</strong></span>`).join('')+
    '</output><div class="charts">'+distribution+transfer+error+width+
    '</div><small>每个有效乘积贡献 1 μA。每组每列转换一次，再将各组读数相加。误差和越量程概率按单组完整分布计算。</small>';
}
function render(){({bits,digital,adc})[mode]()}
render();new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=(main.offsetHeight+8)+'px'}).observe(main);
