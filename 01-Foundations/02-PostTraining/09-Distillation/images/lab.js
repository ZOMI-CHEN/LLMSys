'use strict';
const $=id=>document.getElementById(id), sum=a=>a.reduce((x,y)=>x+y,0);
const palette=['#356ba5','#c66924','#197960'];
const fmt=x=>+x.toPrecision(4);
function normalize(a){const s=sum(a);return a.map(x=>x/s)}
function kl(p,q){return sum(p.map((v,i)=>v*Math.log(v/q[i])))}
function note(s){$('result').insertAdjacentHTML('beforeend','<p>'+s+'</p>')}
function curve(title,labels,x0,x1,fn,at,log=false){
 const w=$('result').clientWidth,h=205,canvas=document.createElement('canvas');
 note('<strong>'+title+'</strong><br>'+labels.map((s,i)=>'<span style="color:'+palette[i]+'">'+(i===1?'┅ ':'━ ')+s+' '+fmt(fn(at)[i])+'</span>').join('　'));
 canvas.width=2*w;canvas.height=2*h;canvas.style.width='100%';canvas.setAttribute('aria-label',title);
 $('result').append(canvas);
 const ctx=canvas.getContext('2d');ctx.scale(2,2);ctx.font='12px system-ui';
 const points=Array.from({length:161},(_,i)=>fn(x0+(x1-x0)*i/160));
 const scale=log?Math.log10:v=>v, min=log?scale(Math.min(...points.flat())/1.2):0;
 const max=scale(Math.max(...points.flat(),1e-9)*1.04),X=f=>57+(w-85)*f,Y=v=>174-155*(scale(v)-min)/(max-min);
 function line(a,color,dash=[]){ctx.beginPath();ctx.strokeStyle=color;ctx.setLineDash(dash);ctx.lineWidth=dash.length?2:color[0]==='#'&&palette.includes(color)?2.5:1;a.forEach(([x,y])=>ctx.lineTo(x,y));ctx.stroke()}
 ctx.fillStyle='#425867';ctx.textAlign='right';
 for(let i=0;i<=4;i++){let tick=min+(max-min)*i/4,v=log?10**tick:tick;line([[57,Y(v)],[w-28,Y(v)]],'#d5dfdf');ctx.fillText(+v.toPrecision(3),51,Y(v)+4)}
 ctx.textAlign='center';
 for(let i=0;i<=4;i++)ctx.fillText(fmt(x0+(x1-x0)*i/4),X(i/4),194);
 const xx=X((at-x0)/(x1-x0));line([[xx,10],[xx,174]],'#88999f',[2,4]);
 labels.forEach((_,j)=>{line(points.map((r,i)=>[X(i/160),Y(r[j])]),palette[j],j===1?[6,4]:[]);ctx.fillStyle=palette[j];ctx.beginPath();ctx.arc(xx,Y(fn(at)[j]),4,0,7);ctx.fill()})
}
const labs={
 modes:[[['半峰距 a',0,4,0.25,3],['左峰质量 %',10,90,5,55],['学生结构',['单高斯','双高斯']]],([a,b,d])=>{
 const x=Array.from({length:161},(_,i)=>i/8-10),g=(u,m,s)=>Math.exp(-.5*((u-m)/s)**2);
 const p=normalize(x.map(u=>b*g(u,-a,1)+(100-b)*g(u,a,1)));
 let best=[[Infinity],[Infinity]];
 function test(q){[kl(p,q),kl(q,p)].forEach((v,j)=>{if(v<best[j][0])best[j]=[v,q]})}
 if(d)test(p);else for(let i=-32;i<=32;i++)for(let k=6;k<=50;k++)test(normalize(x.map(u=>g(u,i/8,k/10))));
 best.forEach(([loss,q],j)=>curve((j?'Reverse KL · Mode Seeking':'Forward KL · Mode Covering')+'　'+fmt(loss)+' nat',['教师','学生'],-10,10,u=>[p,q].map(v=>v[Math.round((u+10)*8)]),-a));
 note('横轴为一维位置，纵轴为格点概率。读数取左峰中心。单峰学生可能覆盖两峰或选择一峰，双峰学生可精确表达教师。')
 }],
 shift:[[['每步偏离率 %',1,20,1,5],['每步恢复率 %',0,50,1,20],['生成长度',1,128,1,32],['学生采样占比 %',0,100,5,50]],([e,r,n,m])=>{
 e/=100;r/=100;const prob=t=>e/(e+r)*(1-(1-e-r)**t);
 curve('生成步数 → 概率',['曾偏离','当前偏离','混合训练中偏离'],0,128,t=>[1-(1-e)**t,prob(t),prob(t)*m/100],n);
 note('起点在示范路径上。每步只有“正常 → 偏离”或“偏离 → 正常”两种转移可能改变状态。混合训练按整条轨迹抽样，离线部分始终正常。')
 }],
 flow:[[['学生步数',1,16,1,2],['速度系数 λ × 0.1',1,20,1,10],['单次前向 ms',1,100,1,20],['固定开销 ms',0,200,5,40]],([n,k,c,h])=>{
 const a=k/10,T=(1-a/32)**32,step=T**(1/n);
 note('教师 32 步 → 学生 '+n+' 步　|　每步保留 '+fmt(step)+'　|　耗时 '+(h+n*c)+' ms　|　加速 '+fmt((h+32*c)/(h+n*c))+'×');
 for(let j of [32,n])note('<div style="display:flex;gap:2px;height:18px">'+Array.from({length:j},(_,i)=>'<i style="flex:1;background:#287d76;opacity:'+(.22+.78*(i+1)/j)+'"></i>').join('')+'</div>');
 curve('时间 t → 状态 x',['教师','直接减步','匹配端点'],0,1,t=>[(1-a/32)**Math.round(32*t),(1-a/n)**Math.round(n*t),step**Math.round(n*t)],1);
 curve('学生步数 → 总延迟 ms',['固定 + 前向','仅前向'],1,16,x=>[h+c*x,c*x],n);
 note('色块表示一次前向。状态曲线取最近离散步。端点误差（相对教师）为 '+fmt(Math.abs((1-a/n)**n-T))+'，匹配后为 0（精确算术）。')
 }],
 cache:[[['监督 Token 数（亿）',1,100,1,10],['教师配置',['128K 教学例','LLMSys-50B','LLMSys-500B-A40']],['每个位置保留 Top-K',1,320,1,64],['有效带宽 GB/s',1,200,1,25],['教师评分 千 Token/s',10,500,10,100]],([n,d,k,w,s])=>{
 const V=[128000,248320,131072][d],B=[2*V,6*k,4],size=v=>v>=1000?fmt(v/1000)+' TB':fmt(v)+' GB';
 note(['完整 Logits（BF16）','Top-K 分数 + ID','仅序列 Token ID'].map((v,i)=>v+'　<b>'+size(B[i]*n/10)+'</b>　'+B[i]+' B/位置').join('<br>'));
 note('理论压缩比 '+(B[0]/B[1]).toFixed(1)+' 倍。全量 / Top-K 顺序读耗时 '+B.slice(0,2).map(b=>fmt(n*b/10/w)).join(' / ')+' s。重新评分 '+fmt(n*1e5/s)+' s。');
 const threshold=B[0]*s/1e6;
 note('全量读取与重算等时带宽 '+fmt(threshold)+' GB/s，当前'+(w>threshold?'读取更快':w<threshold?'重算更快':'等时')+'。Top-K 等时带宽 '+fmt(B[1]*s/1e6)+' GB/s。');
 curve('K → 缓存 GB',['稀疏缓存','序列 ID'],1,320,x=>[.6*x*n,.4*n],k);
 curve('有效带宽 GB/s → 耗时 s（对数轴）',['全量读取','重新评分'],1,200,x=>[n*V/5/x,n*1e5/s],w,true);
 note(['教学词表 V = 128000','64 层 · GDN × 3 + GQA 为一组，重复 16 次 · V = 248320','48 层 DSA · 256 个路由专家选 16，另有 1 个共享专家 · V = 131072'][d]);
 note('每分数 2 B，每 ID 4 B，十进制。忽略索引、元数据、额外归一化信息和文件开销。评分速率独立给定。')
 }]
};
const [fields,run]=labs[document.body.dataset.lab];
fields.forEach(([label,a,b,c,d])=>{
 $('controls').insertAdjacentHTML('beforeend','<label>'+label+(Array.isArray(a)?'<select>'+a.map(s=>'<option>'+s+'</option>').join('')+'</select>':'<output class="reading"></output><input type="range" min="'+a+'" max="'+b+'" step="'+c+'" value="'+d+'">')+'</label>')
});
function render(){
 $('result').replaceChildren();
 run([...$('controls').elements].filter(x=>x.tagName!=='OUTPUT').map(x=>{
 if(x.tagName==='SELECT')return x.selectedIndex;
 x.previousElementSibling.value=x.value;return +x.value
 }))
}
$('controls').oninput=render;$('reset').onclick=()=>{$('controls').reset();render()};
new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+8+'px'}).observe(document.body);
let last;new ResizeObserver(()=>{if(last!==$('result').clientWidth){last=$('result').clientWidth;render()}}).observe($('result'));
