// Shared by the book and the Node regression tests. All log probabilities use nats.
const oldP=[.4,.5,.2,.6,.4], newP=[.44,.45,.25,.57,.52];
const clip=(r,a,e)=>Math.min(r*a,Math.max(1-e,Math.min(1+e,r))*a);
const kl=(p,q)=>p*Math.log(p/q)+(1-p)*Math.log((1-p)/(1-q));
const entropy=p=>-p*Math.log(p)-(1-p)*Math.log(1-p);
function trace(g=.99,l=.95,end=1,e=.2){
  const v=[.3,.35,.4,.55,.7,0], rows=[];
  let a=0,ret=0;
  for(let i=4;i>=0;i--){
    const r=i===4?end:0, d=r+g*v[i+1]-v[i], ratio=newP[i]/oldP[i];
    ret=r+g*ret;
    a=d+g*l*a;
    rows.unshift({r,v:v[i],ret,d,a,ratio,obj:clip(ratio,a,e)});
  }
  return rows;
}
// Enumerate the three outcomes. Gradients are with respect to the logits.
function baseline(skew,b){
  const p=skew?[.8,.1,.1]:[1/3,1/3,1/3], q=[.9,.6,.3];
  const mean=fn=>p.reduce((sum,prob,i)=>sum+prob*fn(i),0);
  const score=(i,j)=>Number(i===j)-p[j];
  const norm=i=>p.reduce((s,_,j)=>s+score(i,j)**2,0);
  const grad=p.map((_,j)=>mean(i=>(q[i]-b)*score(i,j)));
  const variance=mean(i=>(q[i]-b)**2*norm(i))-grad.reduce((s,g)=>s+g*g,0);
  return {value:mean(i=>q[i]),opt:mean(i=>q[i]*norm(i))/mean(norm),grad,variance};
}
function cost(b,g,o,k,p,exact,top){
  const n=b*g*o,m=k*b*g*(p+o);
  // One additional routed SwiGLU expert per layer, shared expert unchanged.
  const unit=48*3*6144*2176/1e9;
  const pairs=exact?[[130.41660928,48.887758848],[581.384950784,38.534381568+(top-16)*unit]]:[[50,50],[500,40]];
  return pairs.map(([total,w])=>{
    const dec=2*w*n/1e6,train=6*w*m/1e6;
    return {n,m,w,dec,train,sum:dec+train,state:16*total};
  });
}
if(typeof module!=='undefined')module.exports={baseline,trace,clip,cost,kl,entropy};
if(typeof document!=='undefined')init();
function init(){
  const mode=document.body.dataset.lab, form=document.querySelector('form'), result=document.querySelector('#result');
  const conf={
    variance:[['动作概率',0,['等概率','0.8 / 0.1 / 0.1']],['基线 b',.6,0,1,.01]],
    gae:[['折扣因子 γ',.99,0,1,.01],['GAE 参数 λ',.95,0,1,.01],['终止奖励',1,-1,2,.05]],
    ratio:[['固定单步比 ρ',1.001,.995,1.005,.0001],['轨迹长度 T',2,[128,1024,4096,32768]],['二元目标概率 p',.51,.45,.55,.001]],
    dist:[['轨迹位置',5,1,5,1],['当前概率 q',.52,.01,.99,.01]],
    clip:[['优势符号',0,['正优势 A = +1','负优势 A = −1']],['裁剪参数 ε',.2,.01,.5,.01],['概率比 ρ',1.3,.4,1.6,.01]],
    cost:[['Prompt 数量',128,8,512,8],['每题采样数',4,1,16,1],['生成长度 / Token',4096,256,16384,256],['更新轮数',1,1,8,1],['输入长度 / Token',1024,256,8192,256],['计算口径',0,['整数 Backbone','完整配置 · 矩阵乘']],['MoE 路由 Top-k',16,1,32,1]]
  }[mode];
  const f=(x,n=4)=>(Math.round((x+1e-12)*10**n)/10**n).toFixed(n);
  form.innerHTML=conf.map(([name,x,min,max,step])=>{
    const select=Array.isArray(min)&&typeof min[0]==='string';
    return '<label>'+name+'<output class="reading"></output>'+(select?'<select>'+min.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('')+'</select>':
      '<input type="range" min="'+(max?min:0)+'" max="'+(max||min.length-1)+'" step="'+(step||1)+'" value="'+x+'">')+'</label>';
  }).join('');
  const inputs=[...form.querySelectorAll('input,select')];
  const table=(titles,rows)=>'<div class="scroll"><table>'+[titles,...rows].map((r,i)=>'<tr>'+r.map(c=>i?'<td>'+c+'</td>':'<th>'+c+'</th>').join('')+'</tr>').join('')+'</table></div>';
  const colors=['#246db1','#ab5520','#1b8062','#8554a2'];
  function plot(title,x0,x1,lines,mark,band=0){
    const samples=lines.map(([,fn])=>Array.from({length:201},(_,i)=>fn(x0+(x1-x0)*i/200)));
    const lo=Math.min(0,...samples.flat()),hi=Math.max(.001,...samples.flat());
    const X=x=>72+500*(x-x0)/(x1-x0),Y=y=>194-172*(y-lo)/(hi-lo);
    let svg='<svg viewBox="0 0 606 237" role="img" aria-label="'+title+'">';
    if(band)svg+='<rect x="'+X(1-band)+'" y="22" width="'+(X(1+band)-X(1-band))+'" height="172" fill="#e8efef"/>';
    for(let i=0;i<=4;i++){
      const y=lo+(hi-lo)*i/4,x=x0+(x1-x0)*i/4;
      svg+='<path stroke="#d5dfdf" d="M72 '+Y(y)+'H572"/><text x="65" y="'+(Y(y)+5)+'" text-anchor="end">'+Number(y.toPrecision(3))+'</text><text x="'+X(x)+'" y="220" text-anchor="middle">'+Number(x.toPrecision(7))+'</text>';
    }
    svg+='<path stroke="#869aaa" stroke-dasharray="5 5" d="M72 '+Y(0)+'H572 M'+X(mark)+' 22V194"/>';
    samples.forEach((ys,j)=>svg+='<polyline fill="none" stroke="'+colors[j]+'" stroke-width="3" '+(j===1?'stroke-dasharray="7 5"':'')+' points="'+ys.map((y,i)=>(72+2.5*i)+','+Y(y)).join(' ')+'"/><circle r="4" fill="'+colors[j]+'" cx="'+X(mark)+'" cy="'+Y(lines[j][1](mark))+'"/>');
    return '<h4>'+title+'</h4>'+svg+'</svg><div class="legend">'+lines.map(([s],j)=>'<span style="color:'+colors[j]+'">● '+s+'</span>').join('　')+'</div>';
  }
  function render(ev){
    if(mode==='dist'&&ev?.target===inputs[0])inputs[1].value=newP[inputs[0].value-1];
    if(mode==='cost')inputs[6].parentElement.hidden=inputs[5].value==='0';
    const [a,b,c,k,p,exact,t]=inputs.map((el,i)=>{
      const [, ,min,,step]=conf[i],v=+el.value,val=Array.isArray(min)&&el.type==='range'?min[v]:v;
      el.previousSibling.textContent=el.type==='range'?(step<1?f(val,-Math.log10(step)):val):'';
      return val;
    });
    let out='';
    if(mode==='variance'){
      const {value,opt,grad,variance}=baseline(a,b);
      out=table(['V','最优基线','总方差','无基线方差'],[[f(value),f(opt),f(variance),f(baseline(a,0).variance)]])+
        '<p>期望梯度（按三个动作的 logits 排列）　('+grad.map(x=>f(x)).join(', ')+')</p>'+
        plot('纵轴梯度总方差 · 横轴基线 b',0,1,[['等概率',x=>baseline(0,x).variance],['偏向第一个动作',x=>baseline(1,x).variance]],b)+
        '<p>竖线标出当前基线。每个动作的回报固定，全部结果由三个分支逐一加权得到。</p>';
    }
    if(mode==='gae'){
      const rows=trace(a,b,c);
      out=table(['Token','Reward','Value','TD Error','GAE'],rows.map(({r,v,d,a},i)=>[i+1,f(r,2),f(v,2),f(d),f(a,6)]));
      const scale=Math.max(1,...rows.map(x=>Math.abs(x.a)));
      out+=rows.map(({a},i)=>'<div class="bar">Token '+(i+1)+'<div><i style="left:'+(50+50*Math.min(0,a)/scale)+'%;width:'+50*Math.abs(a)/scale+'%;background:'+(a<0?'#af5644':'#539571')+'"></i></div>'+f(a)+'</div>').join('');
      out+=plot('优势估计随 λ 的变化',0,1,[0,2,4].map(i=>['Token '+(i+1),l=>trace(a,l,c)[i].a]),b);
      out+='<p>λ = 0 只取一步 TD，λ = 1 取完整回报减基线。单条终止轨迹不能估计跨样本方差。</p>';
    }
    if(mode==='ratio'){
      const w=Math.exp(b*Math.log(a)),m2=b*Math.log1p(4*(c-.5)**2);
      out='<b>单步 '+f(a)+'　完整轨迹 '+(w>1e6||w<.0001?w.toExponential(4):f(w))+'</b>'+
        plot('纵轴 log₁₀ 权重 · 横轴轨迹长度',0,b,[['固定比',x=>x*Math.log10(a)],['倒数比',x=>-x*Math.log10(a)]],b)+
        '<p>恒定比只描述一条路径。下图另设独立二元采样，行为概率为 0.5。</p>'+
        plot('纵轴 log₁₀ E[权重²] · 横轴轨迹长度',0,b,[['目标 p',x=>x*m2/b/Math.LN10],['目标 0.5',()=>0]],b)+
        '<p>权重方差 '+Math.expm1(m2).toExponential(4)+'，理论有效样本比例 '+Math.exp(-m2).toExponential(3)+'。</p>';
    }
    if(mode==='dist'){
      const h=oldP[a-1];
      out=table(['动作','旧策略','当前策略'],[['选中',f(h,2),f(b,2)],['其他',f(1-h,2),f(1-b,2)]])+
        '<p>ρ = '+f(b/h)+'　KL(旧 ‖ 当前) = '+f(kl(h,b))+'　H = '+f(entropy(b))+' nat</p>'+
        plot('纵轴 nat · 横轴当前动作概率 q',.01,.99,[['KL(旧 ‖ 当前)',x=>kl(h,x)],['KL(当前 ‖ 旧)',x=>kl(x,h)],['当前熵',entropy]],b);
    }
    if(mode==='clip'){
      const s=a?-1:1;
      out=plot('纵轴代理目标 · 横轴概率比 ρ',.4,1.6,[['PPO-Clip',x=>clip(x,s,b)],['未裁剪',x=>s*x]],c,b)+
        '<p>未裁剪 '+f(c*s,2)+'，裁剪后 '+f(clip(c,s,b),2)+'。'+(a?'低于 '+f(1-b,2):'高于 '+f(1+b,2))+' 时进入平台。阴影为裁剪区间。</p>'+
        '<p>另用五步原始优势，仅改变 ε，Actor Loss = '+f(-trace(.99,.95,1,b).reduce((z,x)=>z+x.obj,0)/5,6)+'</p>';
    }
    if(mode==='cost'){
      const calc=x=>cost(a,b,x,k,p,exact,t), pair=calc(c),[d,m]=pair;
      out='<b>Rollout '+f(d.n/1e6,2)+' M　Actor Training '+f(d.m/1e6,2)+' M Token</b>'+
        table(['累计 PFLOPs','50B Dense',exact?'500B · k='+t:'500B-A40'],['Rollout Decode','Actor Training','两项合计'].map((s,i)=>[s,...pair.map(x=>f([x.dec,x.train,x.sum][i],1))]).concat([['训练状态 / GB',...pair.map(x=>f(x.state,1))],['计算参数 / B',...pair.map(x=>f(x.w,3))]]))+
        (exact?'<p>Dense　64 层 × SwiGLU<br>MoE　48 层 ×（1 共享 + '+t+' / 256 路由）'+(t===16?'　标准配置':'　结构假设')+'</p><div class="experts">'+Array.from({length:256},(_,i)=>'<i style="background:'+(i<t?'#176e66':'#dee8ed')+'"></i>').join('')+'</div>绿色表示选通数量，位置仅示意。':'<p>整数估算仅计 Backbone。切换完整配置可调整专家数量。</p>')+
        plot('累计 PFLOPs · 横轴输出 Token 数',0,16384,[['Dense 合计',x=>calc(x)[0].sum],['MoE 合计',x=>calc(x)[1].sum],['Dense 解码',x=>calc(x)[0].dec],['MoE 解码',x=>calc(x)[1].dec]],c)+
        (exact?plot('纵轴两项合计 / PFLOPs · 横轴每层选通专家数',1,32,
          [['Dense',()=>d.sum],['MoE',x=>cost(a,b,c,k,p,true,x)[1].sum]],t)+
          '<p>竖线为当前 Top-k。保持 256 个专家的路由池不变，每层多选一个专家，48 层的三块 SwiGLU 投影增加 48 × 3 × 6144 × 2176 ≈ 1.925 B 个参与矩阵乘的参数。两条曲线在 k ≈ 21.38 相交，实际按整数选通。</p>'+
          '<p>完整配置包含 80 B 的 N-gram 表和融合投影。骨干总参数为 50.41660928 B 与 501.384950784 B，训练状态按全部参数各 16 字节计算。输入嵌入和 N-gram 查表无需整表相乘，矩阵算量采用全词表输出口径。默认 k = 16 时，参与矩阵乘的参数为 48.887758848 B 和 38.534381568 B。</p>':'')+
        '<p>不计采样预填充、其他角色、额外注意力、重计算及通信。累计运算量不代表吞吐或耗时。</p>';
    }
    result.innerHTML=out;
  }
  form.oninput=render;
  document.querySelector('button').onclick=()=>{form.reset();render()};
  render();
  new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=Math.ceil(document.body.getBoundingClientRect().height+6)+'px'}).observe(document.body);
}
