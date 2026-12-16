import {train,replay,experts,filter,metrics} from './continual.mjs'
const $=s=>document.querySelector(s), mode=location.hash.slice(1)||'replay'
const settings={
 fit:['共享参数与独立分支的梯度实验',['更新结构',['共享标量','冻结旧分支＋新 Adapter']],['回放占比',0,50,20,'%'],['学习率',.05,.5,.2,'','',.05],['观察步数',0,50,10,' 步']],
 balance:['稳定性与可塑性',['旧能力损失削减',0,100,0,'%'],['学习阶段',0,4,4,'','V']],
 replay:['持续预训练 Replay 配比仿真',['预算口径',['固定新域 Token','固定总 Token']],['激活参数',['标称 50B / 40B','冻结 Backbone 精确值']],['Token 预算',10,200,100,'B'],['历史数据占总训练数据比例',0,50,40,'%']],
 route:['MoE 专家扩展与负载',['每层新增路由专家',0,64,0,'','',16],['前 32 个专家的分派占比',10,80,40,'%','',.5]],
 quality:['验证器的筛选效果',['候选正确率',0,100,20,'%'],['真通过率',0,100,90,'%'],['误通过率',0,50,5,'%']],
 matrix:['跨版本能力评估矩阵',['评估版本',0,5,5,'','V'],['当前列通用能力额外下降',0,15,0,' 分']]
}
const [heading,...controls]=settings[mode]
$('h3').textContent=heading
$('#controls').innerHTML=controls.map(([label,min,max,val,unit,prefix,step])=>`<label>${label}`+(Array.isArray(min)?
 '<select>'+min.map((s,i)=>`<option value="${i}">${s}</option>`).join('')+'</select>':
 `<output></output><input type="range" min="${min}" max="${max}" step="${step||1}" value="${val}">` )+'</label>').join('')
const colors=['#188669','#477fca','#dc6942','#8356ad']
const seq=n=>Array.from({length:n},(_,i)=>i), fmt=(v,d=2)=>v==null?'—':v.toFixed(d)
const bar=(p,a,b)=>`<div class="bar"><span style="width:${p}%">${a}</span><div style="flex:1">${p<85?b:''}</div></div>`
function chart(data,names,current,axis,unit,step=1,start=0,version=false){
 const w=Math.max(245,$('#plot').clientWidth), n=data[0].length
 const X=i=>45+(w-66)*i/(n-1), top=Math.ceil(Math.max(1,...data.flat())/4)*4,Y=v=>209-v*180/top
 let svg=`<svg viewBox="0 0 ${w} 260" role="img" aria-label="${axis} 与 ${unit}" font-size="12" fill="#43576a"><text x="4" y="14">${unit}</text>`
 for(let i=0;i<=4;i++){
  const v=top*i/4
  svg+=`<path d="M45 ${Y(v)}H${w-18}" stroke="#dae2eb" stroke-dasharray="5 4"/><text x="40" text-anchor="end" y="${Y(v)+4}">${v}</text>`
 }
 const pos=(current-start)/step
 svg+=`<path d="M${X(pos)} 24V209" stroke="#95a4b6"/>`
 for(let i=0;i<n;i++)if(i%(n===141?(w<400?35:20):Math.ceil((n-1)/(w<400?5:10)))===0||i===n-1)
  svg+=`<text text-anchor="middle" x="${X(i)}" y="227">${version?'V':''}${start+i*step}</text>`
 $('#legend').innerHTML=names.map((s,i)=>`<span style="color:${colors[i]}">${mode==='balance'&&i===1?'┄':'━'} ${s} ${fmt(data[i][pos],1)}</span>`).join('')
 data.forEach((line,k)=>{
  svg+=`<polyline fill="none" stroke="${colors[k]}" stroke-width="3" stroke-dasharray="${mode==='balance'&&k===1?'8 4':'none'}" points="${line.map((v,i)=>X(i)+','+Y(v)).join(' ')}"/>`
  line.forEach((v,i)=>svg+=`<circle cx="${X(i)}" cy="${Y(v)}" r="${i===pos?5:n>60?1:2.5}" fill="${colors[k]}"><title>${axis} ${start+i*step} · ${names[k]} ${fmt(v)}</title></circle>`)
 })
 $('#plot').innerHTML=svg+`<text x="${w/2}" text-anchor="middle" y="251">${axis}</text></svg>`
}
function draw(){
 const [a,b,c,d]=Array.from(document.querySelectorAll('input,select'),(el,i)=>{
  if(el.tagName==='INPUT')el.previousElementSibling.value=(controls[i][5]||'')+el.value+controls[i][4]
  return +el.value
 })
 let html='',note='',args
 if(mode==='fit'){
  const rows=train(b/100,a,c,50), r=rows[d]
  html=`旧输入 → ${a?'冻结分支 0':'共享 x'}　新输入 → ${a?'Adapter x':'共享 x'}<p>第 ${d} 步　x = <b>${fmt(r.x,4)}</b>　新损失 ${fmt(r.fresh,4)}　旧损失 ${fmt(r.old,4)}</p>`
  args=[['fresh','old'].map(k=>rows.map(r=>1000*r[k])),['新任务','旧任务'],d,'梯度更新步数','损失 × 1,000']
  note='确定性全批量梯度下降，初值为零。独立分支假设版本识别完全正确，两种结构都按全部样本归一化。'
 }else if(mode==='balance'){
  const keep=[70,68,69,67,69],loss=[70,55,32,18,11]
  args=[[[20,40,57,71,79],keep,loss.map((v,i)=>v+(keep[i]-v)*a/100)],['新能力增长','理想的旧能力保持','灾难性遗忘情景'],b,'学习阶段','能力（示意分）',1,0,true]
  note='概念示意，非实测。红线按滑条比例向蓝线插值，绿色固定，仅用于比较保持路径。'
 }else if(mode==='replay'){
  const run=i=>replay(c,i,a,b), r=run(d), rows=seq(51).map(run)
  html=bar(100-d,'新数据','Replay')+`新域数据 <b>${fmt(r.fresh,1)}B</b>　回放数据 <b>${fmt(r.old,1)}B</b>　总训练数据 <b>${fmt(r.total,1)}B</b>
  <p>LLMSys-50B Dense　<b>${fmt(r.dense)} ZFLOPs</b><br>LLMSys-500B-A40 MoE　<b>${fmt(r.moe)} ZFLOPs</b></p>`
  args=[['old','fresh','total'].map(k=>rows.map(r=>r[k])),['Replay','新域','合计'],d,'历史占比（%）','Token（B）']
  note='全参数训练主项 C ≈ 6 × 激活参数量 × Token 数。未计长序列 Attention、路由、通信和重计算。'
 }else if(mode==='route'){
  const e=experts(a,b), rows=seq(141).map(i=>experts(a,10+i/2))
  html=`65,536 Token → Router（${e.count} 选 16）＋ 1 个共享专家<br>原有 256 → 新增 ${a}，48 层 BF16 权重增量 <b>${fmt(e.gb)} GB</b>`+bar(b,'32','其余 '+(e.count-32))+`峰均比 <b>${fmt(e.ratio)}×</b>　均衡点 ${fmt(3200/e.count)}%<p></p>`
  args=[['hot','cold'].map(k=>rows.map(r=>r[k])),['前 32','其余'],b,'前 32 个专家分派占比（%）','每专家分派数（次）',.5,10]
  note='两组各自均匀，显示每层期望值。新增专家是结构假设，保持 Top-16 和共享分支。'
 }else if(mode==='quality'){
  const r=filter(a,b,c), rows=seq(101).map(i=>filter(i,b,c))
  html=`每千条候选保留正确 <b>${fmt(r.good*10,1)}</b>，错误 <b>${fmt(r.bad*10,1)}</b>。通过集正确率 <b>${r.precision==null?'无样本':fmt(r.precision)+'%'}</b><p></p>`
  args=[['good','bad'].map(k=>rows.map(r=>r[k]*10)),['正确通过','错误通过'],a,'候选正确率（%）','每千条候选的期望条数']
  note='固定条件通过率与等长轨迹。正确通过为零时，每条正确样本的生成成本无有限值。'
 }else{
  const r=metrics(a,b),labels=['通用能力','领域知识','代码工具','长程推理','自主求解','环境适应']
  html='<small>示例仿真分数，用于解释评估方法，不代表实测结果。</small><table><tr><th></th>'+seq(6).map(i=>'<th>V'+i+'</th>').join('')+'</tr>'+r.rows.map((row,j)=>'<tr><th>'+labels[j]+'</th>'+row.map((v,i)=>`<td class="${i===a?'sel':''}" style="background:${v>=75?'#307b66;color:white':v>=50?'#9bcdb7':'#e0eaef'}">${v}</td>`).join('')+'</tr>').join('')+'</table><small>浅蓝 低能力 &lt;50　浅绿 中等　深绿 高能力 ≥75</small>'+
  `<p>V${a}　ACC <b>${fmt(r.acc)}</b>　新任务增益 ${fmt(r.gain,0)}　平均遗忘 <b>${fmt(r.forget)}</b>　最大遗忘 ${fmt(r.worst,0)}　BWT ${fmt(r.bwt)}</p>`
  args=[[r.rows[0],... [1,2].map(j=>r.rows[j])],labels.slice(0,3),a,'评估版本','任务得分',1,0,true]
  note='额外下降仅施加在所选版本（V0 除外）。橙框为当前列，未来列保留原始对照值。'
 }
 $('#result').innerHTML=html;chart(...args);$('#note').textContent=note
}
$('#controls').oninput=draw
new ResizeObserver(()=>{if(frameElement)frameElement.style.height=Math.ceil($('main').getBoundingClientRect().height+3)+'px'}).observe($('main'))
let width
window.onresize=()=>{if(width!==innerWidth){width=innerWidth;draw()}}
window.onhashchange=()=>location.reload()
window.onresize()
