'use strict';
const labs={
 adv:['RLOO 与 GRPO 优势估计',...[1,.8,.2,0].map((x,i)=>['Response '+'ABCD'[i],x,0,1,.01])],
 sample:['有效采样概率',['单次成功率 (%)',10,0,100,1],['每组回答数',8,[4,8,16,32]]],
 loss:['长短回答的归约权重',['A 长度 (Token)',512,128,8192,128],['B 长度 (Token)',4096,128,8192,128]],
 clip:['策略梯度的局部权重',['优势符号','正',['正','负']],['概率比 ρ',1.25,.1,2,.01],['DAPO 上界',1.28,1.2,1.6,.01],['SAPO 温度 τ',4,1,12,.5]],
 is:['概率修正与有效样本量',['每步对数修正幅度',.02,0,.1,.001],['前缀长度',128,1,512,1],['TIS 上限',2,1,10,.1]],
 cost:['模型状态与路由记录',['骨干','500B-A40 MoE',['50B Dense','500B-A40 MoE']],['参数口径','整数预算',['整数预算','完整配置']],['Critic 规模 (%)',100,0,100,5],['记录 Token (Ki)',128,16,512,16],['索引字节',2,[1,2,4]]],
 vision:['多候选视觉编码',['训练方式','冻结并缓存',['冻结并缓存','逐条重算','联合训练，共享前向']],['候选数',4,1,16,1],['视觉 Token',1024,256,4096,256],['回答长度',128,32,1024,32]],
 flow:['去噪轨迹与前向匹配',['条件数 B',8,1,32,1],['组大小 G',4,1,16,1],['步数 S',20,1,80,1],['潜变量形状','16×128×128',['4×64×64','16×128×128','16×16×128×128']],['存储精度','BF16',['BF16','FP32']]]
};
const mode=location.search.slice(1)||'adv',[title,...spec]=labs[mode];
const form=document.querySelector('form'),out=document.querySelector('#result');
document.querySelector('h3').textContent=document.title=title;
const C=['#427cb4','#529675','#946fb5','#c08032','#bb5151','#b7c2cc'];
const sum=a=>a.reduce((x,y)=>x+y,0),pct=x=>(100*x).toFixed(2)+'%',f=x=>x.toFixed(3);
const table=(head,rows)=>'<div class="scroll"><table>'+[head,...rows].map((r,i)=>'<tr>'+r.map(v=>i?'<td>'+v+'</td>':'<th>'+v+'</th>').join('')+'</tr>').join('')+'</table></div>';
const bar=(a,c=C)=>'<div class="bar">'+a.map((x,i)=>'<span style="width:'+100*x+'%;background:'+c[i]+'"></span>').join('')+'</div>';
function plot(label,lines,maxX,maxY,point,small=false){
 const W=small?290:Math.max(285,Math.min(out.clientWidth,650)),w=W-56,h=small?125:181,X=x=>40+x*w/maxX,Y=y=>12+h-y*h/maxY;
 let svg='<svg viewBox="0 0 '+W+' '+(h+44)+'" style="max-width:'+W+'px" font-size="12" fill="#394f59">';
 for(let i=0;i<=4;i++){
 const x=X(maxX*i/4),y=Y(maxY*i/4);
 svg+='<path stroke="#dce3e7" d="M40 '+y+'h'+w+'"/><text x="35" y="'+(y+4)+'" text-anchor="end">'+ (maxY*i/4>=10000?(maxY*i/4000).toFixed(1)+'k':+(maxY*i/4).toFixed(2))+'</text><text x="'+x+'" y="'+(h+31)+'" text-anchor="middle">'+ +(maxX*i/4).toFixed(2)+'</text>';
 }
 svg+='<path stroke="#788992" stroke-dasharray="4 3" d="M'+X(point)+' 12v'+h+'"/>';
 for(const [,fn,c,heavy] of lines){
 const pts=Array.from({length:401},(_,i)=>{let x=maxX*i/400;return X(x)+','+Y(fn(x))});
 svg+='<polyline fill="none" stroke="'+C[c]+'" stroke-width="'+(heavy?3.4:1.7)+'" points="'+pts.join(' ')+'"/><circle cx="'+X(point)+'" cy="'+Y(fn(point))+'" r="4" fill="'+C[c]+'"/>';
 }
 return '<section>'+label+svg+'</svg>'+lines.map(([name,fn,c])=>'<span><i style="background:'+C[c]+'"></i>'+name+' '+f(fn(point))+'</span>　').join('')+'</section>';
}
function render(a,b,c,d,e){
 if(mode==='adv'){
 let r=[a,b,c,d],m=sum(r)/4,s=Math.sqrt(sum(r.map(x=>(x-m)**2))/4),v=r.map(x=>(x-m)/(s+1e-8));
 return '均值 '+f(m)+'　总体标准差 '+f(s)+table(['回答','Reward','RLOO','GRPO'],r.map((x,i)=>['ABCD'[i],x,f(4*(x-m)/3),f(v[i])]))+'<section>GRPO 优势 · 中线为零</section>'+v.map((x,i)=>'ABCD'[i]+'　'+f(x)+bar([.5+Math.min(0,x/4),Math.abs(x/4)],['transparent',C[x<0?4:1]])).join('');
 }
 if(mode==='sample'){
 let p=a/100,q=(x,g)=>1-x**g-(1-x)**g,u=q(p,b);
 return '<b>差异组 '+pct(u)+'</b>　同分组 '+pct(1-u)+'<br>每个差异组平均生成 '+(u?f(b/u):'∞')+' 条回答'+plot('横轴为成功率 p，纵轴为差异组概率',[4,8,16,32].map((g,i)=>['G='+g,x=>q(x,g),i,b===g]),1,1,p)+bar([u,(1-p)**b,p**b],[C[1],C[5],'#eab843'])+'绿 · 有差异　灰 · 全错 '+pct((1-p)**b)+'　黄 · 全对 '+pct(p**b);
 }
 if(mode==='loss'){
 let p=a/(a+b);
 return 'GRPO　A 50%　B 50%'+bar([.5,.5])+'DAPO　A '+pct(p)+'　B '+pct(1-p)+bar([p,1-p])+table(['单 Token 系数','A','B'],[['GRPO',.5/a,.5/b],['DAPO',1/(a+b),1/(a+b)],['固定上限',1/16384,1/16384]].map(([n,x,y])=>[n,x.toExponential(3),y.toExponential(3)]))+plot('横轴 B 长度，纵轴 B 的总归约权重',[['GRPO',()=>.5,0],['DAPO',x=>x/(a+x),1],['固定',x=>x/16384,2]],8192,1,b);
 }
 if(mode==='clip'){
 let hard=h=>x=>(a==='正'?x>h:x<.8)?0:x,gate=x=>1/Math.cosh(d*(x-1)/2)**2;
 return '横轴 ρ，纵轴为乘优势之前的梯度系数。边界取未裁剪侧。<div class="grid">'+[hard(1.2),hard(c),x=>Math.min(1.2,Math.max(.8,x)),x=>x*gate(x)].map((fn,i)=>plot(['PPO / GRPO','DAPO','CISPO','SAPO'][i],[['系数',fn,i],...(i===3?[['门控',gate,5]]:[])],2,2,b,true)).join('')+'</div>';
 }
 if(mode==='is'){
 const weights=t=>[-1,-.5,.5,1].map(v=>Math.exp(v*t*a)),ess=r=>sum(r)**2/sum(r.map(x=>x*x)),tis=r=>r.map(x=>Math.min(c,x));
 return table(['轨迹','前缀权重','TIS'],weights(b).map((x,i)=>['ABCD'[i],x.toPrecision(4),Math.min(c,x).toPrecision(4)]))+plot('横轴前缀长度，纵轴 ESS（条）',[['原始',t=>ess(weights(t)),0],['TIS',t=>ess(tis(weights(t))),1]],512,4,b);
 }
 if(mode==='cost'){
 let moe=a.includes('MoE'),P=b==='整数预算'?(moe?500:50):(moe?581.384950784:130.41660928),k=16*c/100,H=18+k,mb=x=>moe?x*48*16*e/1024:0;
 const units=moe?256:4;
 const tiles=Array.from({length:units},(_,i)=>'<span style="display:grid;place-items:center;border-radius:2px;background:'+(moe?(i%16===0?C[1]:'#e1e8eb'):(i===3?'#c9e3d3':'#d6e6fa'))+';height:'+(moe?'7':'34')+'px">'+(moe?'':i===3?'GQA':'GDN')+'</span>').join('');
 const structure='<div style="display:grid;gap:3px;grid-template-columns:repeat('+(moe?32:4)+',1fr);margin:12px 0">'+tiles+'</div><small>'+(moe?'每格一个路由专家，绿色为单个 Token 选中的 16 个（示意）。共享专家另计。':'每四层为一组，重复 16 次。所有位置都经过稠密前馈层。')+'</small>';
 return (moe?'48 层 DSA → 共享专家 + 256 选 16':'64 层混合注意力 → Dense FFN')+structure+'<section>蓝 Actor　紫 Critic　绿 Reference</section>'+[H,18].map((v,i)=>(i?'GRPO':'PPO')+'　'+(v*P/1000).toFixed(2)+' TB'+bar([16/H,(v-18)/H,2/H],[C[0],C[2],C[1]])).join('')+'<b>省下 '+(P*k/1000).toFixed(2)+' TB</b>　全局逻辑状态<br>当前路由记录 <b>'+mb(d)+' MiB</b>'+plot('横轴记录 Token (Ki)，纵轴索引 (MiB)',[1,2,4].map((z,i)=>[z+' B',x=>x*(moe?48*16:0)*z/1024,i,z===e]),512,1536,d);
 }
 if(mode==='vision'){
 const enc=g=>c*(a==='逐条重算'?g:1);
 return '图像 → '+(a==='逐条重算'?b:1)+' 次编码 → '+b+' 条回答 → 验证<br>编码器反传 '+(a.startsWith('联合')?'开启':'关闭')+'　动作 '+b*d+' Token'+plot('横轴候选数，纵轴视觉位置数',[['编码',g=>enc(g),1],['策略输入',g=>c*g,0]],16,c*16,b);
 }
 let m=a*b*d.split('×').reduce((p,x)=>p*x,1)*(e==='BF16'?2:4)/2**20;
 return '每步一次求值，共 <b>'+a*b*c+'</b> 样本次<br>噪声 → '+c+' 步 → 终点　或　终点 → 重新加噪<br>每份潜变量 '+(m/a/b)+' MiB，整批轨迹 <b>'+m*(c+1)+' MiB</b>'+plot('横轴步数，纵轴存储 (MiB)',[['整轨迹',x=>(x+1)*m,2],['仅终点',()=>m,1]],80,81*m,c);
}
function init(){
 form.innerHTML=spec.map(([n,v,l,h,s])=>'<label>'+n+'<b></b>'+(typeof v==='string'?'<select>'+l.map(x=>'<option '+(x===v?'selected':'')+'>'+x+'</option>').join('')+'</select>':'<input type="range" min="'+(Array.isArray(l)?0:l)+'" max="'+(Array.isArray(l)?l.length-1:h)+'" step="'+(s||1)+'" value="'+(Array.isArray(l)?l.indexOf(v):v)+'">')+'</label>').join('');
 update();
}
function update(){
 const vals=Array.from(form.elements,(el,i)=>{
 let l=spec[i][2],v=el.tagName==='SELECT'?el.value:Array.isArray(l)?l[el.value]:+el.value;
 if(el.tagName==='INPUT'){el.previousElementSibling.textContent=v;el.setAttribute('aria-valuetext',v)}
 return v;
 });
 out.innerHTML=render(...vals);
}
form.oninput=update;document.querySelector('button').onclick=init;
init();window.onresize=update;
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=Math.ceil(document.querySelector('main').getBoundingClientRect().height+4)+'px'}).observe(document.querySelector('main'));
