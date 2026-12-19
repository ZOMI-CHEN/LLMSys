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
function lineplot(title,points,xlabel,ylabel){
 const xx=points.at(-1)[0]||1,yy=Math.max(...points.map(p=>p[1]),1);
 const pts=points.map(([x,y])=>[45+250*x/xx,120-y/yy*98].join(',')).join(' ');
 return '<h4>'+title+'</h4><svg class="plot" viewBox="0 0 320 150" role="img" aria-label="'+title+'"><path d="M45 15V120H298" stroke="#536971" fill="none"/><polyline points="'+pts+'" stroke="#167661" stroke-width="2" fill="none"/><g font-size="10"><text x="4" y="18">'+yy.toPrecision(3)+'</text><text x="48" y="13">'+ylabel+'</text><text x="34" y="133">0</text><text x="280" y="133">'+xx+'</text><text x="112" y="145">'+xlabel+'</text></g></svg>';
}
function adc(){
 const [l,b,a]=values,levels=2**b-1;
 // With independent Bernoulli(1/2) inputs and weights the count is Binomial(L,1/4).
 const prob=[.75**l];for(let j=0;j<l;j++)prob.push(prob[j]*(l-j)/(j+1)/3);
 const q=(i,A)=>Math.min(levels,Math.round(i/A*levels))*A/levels;
 const rms=A=>Math.sqrt(prob.reduce((sum,p,j)=>sum+p*(q(j,A)-j)**2,0));
 const maxI=Math.max(l,a)*1.2,step=[];
 for(let c=0;c<=levels;c++){const low=c===0?0:(c-.5)*a/levels;step.push([low,c*a/levels],[c===levels?maxI:(c+.5)*a/levels,c*a/levels])}
 view.innerHTML='<output>步长 '+(a/levels).toFixed(3)+' μA　·　均方根误差 '+rms(a).toFixed(3)+' μA　·　越量程概率 '+(100*prob.slice(a+1).reduce((s,v)=>s+v,0)).toPrecision(3)+'%</output>'+lineplot('列电流分布',prob.map((p,j)=>[j,100*p]),'列电流（μA）','概率（%）')+lineplot('ADC 量化阶梯',step,'输入电流（μA）','重建电流（μA）')+lineplot('满量程与误差',Array.from({length:l+1},(_,i)=>[i+1,rms(i+1)]),'满量程上限（μA）','RMSE（μA）')+bars('准确区分所有计数所需位宽（bit）',[4,16,64,256].map(n=>[n+' 行',Math.ceil(Math.log2(n+1))]))+'<small>每个有效乘积贡献 1 μA。单极性量程为 0 到 A，超过 A 记作饱和。一次并行读 '+l+' 行，每列转换 1 次；若固定计算 256 项，则分 '+Math.ceil(256/l)+' 次转换后归约。</small>';
}
function render(){({bits,digital,adc})[mode]()}
render();new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=(main.offsetHeight+8)+'px'}).observe(main);
