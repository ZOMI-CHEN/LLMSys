import * as M from './chapter-labs-models.mjs';

const id = location.hash.slice(1);
const controls=document.querySelector('form');
const plots=document.querySelector('#plots');
const metrics=document.querySelector('#metrics');
const details=document.querySelector('#details');
const fmt=(value,digits=1)=>value===null?'—':Number(value).toLocaleString('zh-CN',{maximumFractionDigits:digits});
const pct=value=>value===null?'—':fmt(100*value)+'%';
const opt=(name,values,value=values[0])=>({name,values,value});
const seq=(a,b,step=1)=>Array.from({length:Math.floor((b-a)/step)+1},(_,i)=>+(a+i*step).toFixed(3));
const line=(name,values,color)=>({name,values,color});
const table=(header,rows)=>'<table><thead><tr>'+header.map(h=>'<th scope="col">'+esc(h)+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+esc(v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
function esc(text) {
  return String(text).replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[char]);
}
function svg(width,height,label,body) {
  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${esc(label)}">${body}</svg>`;
}
function size() {return Math.max(245,Math.floor(plots.clientWidth));}
function chart(xs,series,{axis='',unit='',max=null,min=0,height=212,marker=null,labels=null,step=false}={}) {
  const w=size(), l=49, r=w-16, t=22, b=height-43;
  const values=series.flatMap(s=>s.values.filter(v=>v!==null));
  max = max ?? (Math.max(min+1,...values)*1.06);
  min = Math.min(min,...values);
  const x=v=>l+(r-l)*(v-xs[0])/(xs.at(-1)-xs[0]||1);
  const y=v=>b-(b-t)*(v-min)/(max-min);
  let html=`<text x="2" y="14">${esc(unit)}</text>`;
  for(let i=0;i<=4;i++){
    const value=min+(max-min)*i/4, py=y(value);
    html+=`<path d="M${l} ${py}H${r}" stroke="#e1e8ef"/><text x="${l-5}" y="${py+4}" text-anchor="end">${fmt(value)}</text>`;
  }
  xs.forEach((v,i)=>{
    if(xs.length>6&&i!==xs.length-1&&i%Math.ceil(xs.length/5))return;
    const px=x(v);
    html+=`<text x="${px}" y="${b+18}" text-anchor="middle">${esc(labels?.[i]??fmt(v))}</text>`;
  });
  if(marker!==null) html+=`<path d="M${x(marker)} ${t}V${b}" stroke="#9a6318" stroke-dasharray="4 4"/>`;
  series.forEach((entry,i)=>{
    const color=entry.color||M.colors[i%4];
    const points=entry.values.map((v,j)=>v===null?null:[x(xs[j]),y(v),v]).filter(Boolean);
    const path=points.map(([px,py],j)=>j?(step?`H${px}V${py}`:`L${px},${py}`):`M${px},${py}`).join(' ');
    if(entry.band) {
      const upper=entry.band.high.map((v,j)=>`${x(xs[j])},${y(v)}`);
      const lower=entry.band.low.map((v,j)=>`${x(xs[j])},${y(v)}`).reverse();
      html+=`<polygon points="${upper.concat(lower).join(' ')}" fill="${color}" fill-opacity=".13"/>`;
    }
    if(!entry.points) html+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="2.4"/>`;
    if(points.length<=26||entry.points) html+=points.map(([px,py,v])=>`<circle cx="${px}" cy="${py}" r="3" fill="${color}"><title>${esc(entry.name)} · ${fmt(v,2)}</title></circle>`).join('');
  });
  html+=`<text x="${(l+r)/2}" y="${height-4}" text-anchor="middle">${esc(axis)}</text>`;
  const legend=series.map((s,i)=>`<span style="--color:${s.color||M.colors[i%4]}">${esc(s.name)}</span>`).join('');
  return `<figure class="chart">${svg(w,height,axis+' '+unit,html)}<figcaption class="legend">${legend}</figcaption></figure>`;
}
function show(stat, html, expanded='') {
  metrics.innerHTML=stat.map(([k,v])=>`<span>${esc(k)} <strong>${esc(v)}</strong></span>`).join('');
  plots.innerHTML=html;
  details.innerHTML=expanded;
}
function gantt(tracks, end, selected=[], unit='s') {
  const w=size(),left=64,right=w-12, top=10, row=25, h=tracks.length*row+39, x=v=>left+(right-left)*v/end;
  let body='';
  tracks.forEach(({label,events},i)=>{
    const y=top+i*row;
    body+=`<text x="0" y="${y+15}">${esc(label)}</text><path d="M${left} ${y+21}H${right}" stroke="#e1e8ef"/>`;
    events.forEach(({id,start,finish,color,critical})=>{
      const span=Math.max(1,x(finish)-x(start)-1);
      body+=`<rect x="${x(start)}" y="${y}" width="${span}" height="19" rx="2" fill="${color||M.colors[critical?2:0]}" ${selected.includes(id)?'stroke="#302716" stroke-width="2"':''}><title>${esc(id)} ${fmt(start)}–${fmt(finish)}</title></rect>`;
      if(span>16) body+=`<text x="${x(start)+span/2}" y="${y+14}" text-anchor="middle" style="fill:white">${esc(id)}</text>`;
    });
  });
  for(let i=0;i<=4;i++)body+=`<text x="${x(end*i/4)}" y="${h-5}" text-anchor="middle">${fmt(end*i/4)}${i===4?' '+unit:''}</text>`;
  return svg(w,h,'执行时间轴',body);
}
function graph(nodes,edges,selected=new Set()) {
  const w=size(),h=145;
  const pos=new Map(nodes.map(n=>[n.id,[20+n.x*(w-40),20+n.y*(h-42)]]));
  const active=edges.filter(([a,b])=>pos.has(a)&&pos.has(b));
  const body=active.map(([a,b])=>{
    const [x,y]=pos.get(a),[x2,y2]=pos.get(b);
    const dx=x2-x,dy=y2-y,len=Math.hypot(dx,dy)||1;
    return `<path d="M${x+dx/len*13} ${y+dy/len*13}L${x2-dx/len*15} ${y2-dy/len*15}" stroke="${selected.has(a)&&selected.has(b)?M.colors[2]:'#8ea0b2'}" stroke-width="1.8" marker-end="url(#arrow)"/>`;
  }).join('')+nodes.map(n=>{
    const [x,y]=pos.get(n.id);
    return `<circle cx="${x}" cy="${y}" r="12" fill="${n.color|| (selected.has(n.id)?'#f9d9b4':'#e1eeff')}" stroke="#53718a"><title>${esc(n.title||n.id)}</title></circle><text x="${x}" y="${y+5}" text-anchor="middle">${esc(n.id)}</text>`;
  }).join('');
  return svg(w,h,'任务节点与依赖',`<defs><marker id="arrow" markerWidth="5" markerHeight="5" refX="4" refY="2.5" orient="auto"><path d="M0 0L5 2.5L0 5Z" fill="#8ea0b2"/></marker></defs>`+body);
}
const lab={};
function define(key,title,type,params,run){lab[key]={title,type,params,run};}
const fixture=await fetch('./report-fixture.json').then(r=>r.json());
const reports=fixture.reports;
const digits=(values)=>values.map(v=>100*v);

define('search','搜索预算与候选验证','4.1-1 · 解析仿真',[opt('总调用预算',[4,8,16,32],8),opt('单候选正确率',seq(10,80,10),30),opt('验证器',['随机','弱','强','理想'],'强')],([b,p,q])=>{
  const points=M.allocation(+b,+p/100,['随机','弱','强','理想'].indexOf(q));
  const peak=points.reduce((a,b)=>a.accepted>=b.accepted?a:b);
  show([['最佳候选数',peak.n],['验证调用',peak.verify],['选对概率',pct(peak.accepted)]],
    chart(points.map(x=>x.n),[line('存在正确候选',digits(points.map(x=>x.hit))),line('最终选对',digits(points.map(x=>x.accepted)))],
      {axis:'生成候选数（其余调用用于验证）',unit:'概率 / %',max:100,marker:peak.n}),
    table(['生成','验证','存在正确候选','最终选对'],points.map(x=>[x.n,x.verify,pct(x.hit),pct(x.accepted)])));
});
define('reliability','长程可靠性与错误恢复','4.1-2 · 解析仿真',[opt('首次成功率 / %',seq(75,99),95),opt('任务步数',seq(4,40),20)],([p,length])=>{
  const xs=seq(1,40),labels=['不重试','原路径重试','更换来源','重规划'];
  const rows=xs.map(n=>M.reliability(n,+p/100));
  const current=rows[length-1];
  show([['不重试',pct(current[0])],['原路径重试',pct(current[1])],['重规划',pct(current[3])]],
    chart(xs,labels.map((name,i)=>line(name,digits(rows.map(row=>row[i])))),{axis:'任务步数',unit:'任务通过率 / %',marker:+length,max:100}),
    table(['策略','失败后再次失败概率','当前通过率'],labels.map((label,i)=>[label,['—','80%','25%','8%'][i],pct(current[i])])));
});
define('budget','任务预算与执行路径','4.1-3 · 离散事件仿真',[opt('核验字段数',[1,2,3,4],2),opt('调用上限',seq(3,16),8),opt('故障',['silent','missing','tool','clear']),opt('视图',['通过率','单次轨迹'])],([fields,budget,fault,view])=>{
  const xs=seq(3,16);
  const evaluate=(group,cap)=>M.range(24).map(i=>M.auditRun(reports,group,+cap,+fields,i%3===0?fault:i%3===1?'clear':'missing',i));
  const results=xs.map(cap=>M.strategies.map((_,j)=>{
    const runs=evaluate(j,cap), n=runs.filter(r=>r.accepted).length;
    return {pass:n/runs.length,cost:n?M.sum(runs.map(r=>r.cost))/n:null};
  }));
  const current=results[+budget-xs[0]].at(-1);
  const short=2+2*(+fields);
  const traces=[0,3].map(group=>M.auditRun(reports,group,+budget,+fields,fault));
  const tracks=traces.map(({events},j)=>({label:j?'核验组':'基线组',events:events.map((e,i)=>({id:String(i+1),start:i,finish:i+1,color:e[3]==='失败'?M.colors[3]:e[1].includes('核对')?M.colors[2]:/回读|等价|完整通过/.test(e[1])?M.colors[1]:M.colors[0]}))}));
  const detail=traces.flatMap((trace,j)=>trace.events.map(([type,event,used,result],i)=>[j?'核验':'基线',i+1,type,event,used,result]));
  show([['核验组通过率',pct(current.pass)],['每次成功成本',fmt(current.cost)],['无恢复最小调用',short]],
    view==='通过率'?chart(xs,M.strategies.map((label,g)=>line(label,digits(results.map(row=>row[g].pass)))),{axis:'模型调用预算',unit:'通过率 / %',max:100,marker:short>=3?short:null}):
    gantt(tracks,Math.max(...tracks.map(t=>t.events.length)),[],'事件')+table(['组别','最后事件'],traces.map((t,i)=>[i?'核验':'基线',t.events.at(-1)[1]])),
    table(['策略','当前点通过率','每次成功成本'],results[+budget-xs[0]].map((r,i)=>[M.strategies[i],pct(r.pass),fmt(r.cost)]))+
    table(['组别','步骤','事件类别','动作','累计调用','状态'],detail));
});

const data = id==='recall'||id==='evidence'||id==='structures' ?
  await fetch('../../02-ContextEngineering/images/experiment-data.json').then(r=>r.json()) : null;
const retrievalLabels={'All evidence':'全部证据','BM25':'BM25','Dense':'概念向量','Hybrid':'混合','Hybrid + rerank':'混合＋重排','Agentic':'主动检索'};
if(data&&id!=='structures') {
  const methods=Object.keys(data.retrieval);
  const selectQuery=opt('查询',[...data.retrieval[methods[0]].rows.keys()],2);
  define('recall','检索排序与候选召回','4.2-1a · 可执行算法实验',[opt('策略',methods,'Dense'),selectQuery,opt('检查深度',seq(1,8),3)],([mode,i,k])=>{
    const row=data.retrieval[mode].rows[i];
    const ranked=row.loaded.slice(0,+k), hits=ranked.filter(v=>row.gold.includes(v));
    show([['目标证据',row.gold.join('、')],['当前命中',hits.length+'/'+row.gold.length]],
      '<p>'+esc(row.query)+'</p>'+table(['实际加载位置','证据','符合金标'],ranked.map((v,j)=>[j+1,v,row.gold.includes(v)?'是':'否'])),
      table(['策略','总体已加载证据召回','平均词数'],methods.map(m=>[retrievalLabels[m],pct(data.retrieval[m].recall),fmt(data.retrieval[m].words)])));
  });
  define('evidence','证据完整性与任务正确性','4.2-1b · 可执行算法实验',[selectQuery,opt('对照策略',methods,'Dense')],([i,mode])=>{
    const baseline=data.retrieval[methods[0]].rows[i], newer=data.retrieval[mode].rows[i];
    const compact=r=>r.loaded.filter(v=>v.startsWith('o-active')).join(' → ')||r.loaded.slice(0,4).join(' → ');
    show([['验收值',newer.expected.join('、')],['选中策略验收',newer.complete?'通过':'失败']],
      '<p>'+esc(newer.query)+'</p>'+table(['策略','相关证据顺序','抽取','召回'],[[methods[0],baseline],[mode,newer]].map(([m,r])=>[retrievalLabels[m],compact(r),r.answer.join('、')||'未抽取',pct(r.recall)])),
      table(['策略','实际证据序列'],[[methods[0],baseline],[mode,newer]].map(([m,r])=>[retrievalLabels[m],r.loaded.join(' → ')])));
  });
}
define('prefix','上下文管理与缓存复用','4.2-2 · 数学算例',[opt('重写轮可复用前缀 / K token',seq(0,20,5),0),opt('压缩器额外输入 / K token',seq(0,30,5),10),opt('窗口上限 / K token',[32,48,64],64)],([reused,overhead,cap])=>{
  const r=M.prefixRounds(+reused,+overhead), xs=seq(1,5);
  show([['重写轮逻辑输入',r.logical[2]+'K → '+r.compressed[2]+'K'],['重写轮未命中',r.newFull[2]+'K → '+r.newCompact[2]+'K']],
    chart(xs,[line('保留历史',r.logical),line('压缩',r.compressed),line('窗口上限',xs.map(()=>+cap),M.colors[2])],{axis:'调用轮次',unit:'逻辑输入 / K token',marker:3,height:178})+
    chart(xs,[line('保留历史',r.newFull),line('压缩后未命中',r.newCompact),line('压缩器额外输入',r.compression,M.colors[2])],{axis:'调用轮次',unit:'新增输入 / K token',marker:3,height:178}),
    '<p>缓存失效由第 3 轮重写触发。窗口线只用于识别超窗，曲线没有模拟超窗后的截断策略。压缩器输入单列，不能直接换算为主模型 FLOP 倍数。</p>');
});
define('memory','跨会话记忆与版本更新','4.2-3 · 可执行规则实验',[opt('事实生效日',seq(1,20),15),opt('系统已知截至日',seq(1,20),20),opt('报告用途',['internal','external']),opt('记忆策略',['日志','摘要','版本化'],'版本化')],([valid,known,scope,mode])=>{
  const r=M.readMemory(+valid,+known,scope,mode);
  const tracks=M.preferences.map((p,i)=>({label:'偏好 '+(i+1),events:[{id:p.lang.slice(0,2),start:p.start,finish:Math.min(p.end+1,21),color:p===r.chosen?M.colors[1]:M.colors[0]}]}));
  show([['选中语言',r.chosen?.lang??'未知'],['事实日 / 已知日',valid+' / '+known]],
    gantt(tracks,21,[],'日')+table(['记录日','生效日','结束日','用途','语言','读取判断'],r.rows),
    '<p>Day 5 交付历史报告，Day 10 内部偏好生效，Day 12 系统收到更正，Day 15 交付新报告，Day 18 有单日例外，Day 20 查询。日志取最后可见条目，摘要保留初始偏好，版本化查询同时检查两条时间轴与用途。</p>');
});

let H;
if(['checkpoint','retry','external','restore'].includes(id)){
  await import('../../03-AgentApplications/images/harness-lab.js');
  H=globalThis.HarnessLab;
}
define('checkpoint','检查点间隔与恢复成本','4.3-1 · 解析仿真与故障注入',[opt('任务步数',[30,60,90],60),opt('每步中断概率 / %',[0,2,5,8,10],5),opt('保存成本 / 步',[.1,.25,.5,1,2],.5),opt('视图',['解析曲线','参数热图'])],([n,p,c,view])=>{
  const xs=seq(1,Math.min(+n,18));
  const evaluate=(k,rate=+p/100,save=+c)=>H.checkpoint(+n,k,rate,save);
  const best=(rate,save)=>seq(1,+n).reduce((a,k)=>evaluate(k,rate,save)<evaluate(a,rate,save)?k:a,1);
  const peak=best(+p/100,+c);
  const displayed=Array.from(new Set([...xs,peak,+n])).sort((a,b)=>a-b);
  const end=displayed.findIndex(k=>evaluate(k)>evaluate(1)*1.55&&k>Math.max(peak,14));
  const scan=displayed.slice(0,end<0?displayed.length:end);
  const samples=scan.map(k=>[1,peak,10].includes(k)?H.monteCarlo(+n,k,+p/100,+c,30000,431+k):null);
  const grid=seq(0,10,2).map(rate=>[rate,...[.1,.25,.5,1,2].map(save=>best(rate/100,save))]);
  const xAxis='检查点间隔 / 步';
  const heat=(rows)=>{
    const w=size(),left=60,cell=(w-left-8)/5,h=183;
    return svg(w,h,'不同中断率和保存成本下的最优间隔',rows.map((row,i)=>row.map((value,j)=>{
      const x=left+(j-1)*cell,y=21+i*23;
      if(!j)return `<text x="4" y="${y+17}">${value}%</text>`;
      return `<rect x="${x}" y="${y}" width="${cell-2}" height="22" fill="hsl(210 61% ${94-42*Math.sqrt(value/n)}%)"/><text x="${x+cell/2}" y="${y+16}" text-anchor="middle" style="fill:${value/n>.65?'white':'#33465a'}">${value}</text>`;
    }).join('')).join('')+[.1,.25,.5,1,2].map((v,i)=>`<text x="${left+(i+.5)*cell}" y="${h-6}" text-anchor="middle">${v}</text>`).join(''));
  };
  show([['最优间隔',peak+' 步'],['期望完成成本',fmt(evaluate(peak),2)+' 步'],['每一步保存',fmt(evaluate(1),2)+' 步']],
    view==='参数热图'?'<p>纵轴：中断概率。横轴：保存成本（步）。格内为最优间隔。</p>'+heat(grid):
      chart(scan,[line('解析期望',scan.map(k=>evaluate(k))),{...line('30,000 次注入均值',samples.map(s=>s?.mean??null)),points:true}],{axis:xAxis,unit:'期望成本 / 步',min:Math.max(0,+n*.83),marker:peak}),
    table(['间隔','解析成本','注入均值','均值标准误'],scan.map((k,i)=>[k,fmt(evaluate(k),3),fmt(samples[i]?.mean??null,3),fmt(samples[i]?.standardError??null,3)]))+
    '<p><a href="../../03-AgentApplications/images/harness-check.cjs">原解析与故障注入校验</a></p>');
});
define('recovery','持久执行与重复提交','4.3-2 · 故障注入与规则执行',[opt('第几步完成后中断',seq(1,6),4),opt('恢复策略',['从头执行','仅会话历史','任务检查点','持久操作标识'],'任务检查点')],([k,method])=>{
  const r=M.recover(reports,+k,method);
  show([['重做步骤',r.repeated],['重复提交',r.duplicates],['恢复后验收',r.accepted?'通过':'失败']],
    table(['阶段','步骤','报告','动作','外部累计提交'],r.events),
    table(['策略','重做','重复提交','恢复点丢失证据','验收','恢复增加 / 秒'],
      ['从头执行','仅会话历史','任务检查点','持久操作标识'].map(mode=>{
        const x=M.recover(reports,+k,mode);return [mode,x.repeated,x.duplicates,x.lost,x.accepted?'通过':'失败',x.seconds];
      })));
});
define('retry','多模态生成与局部重试','4.3-3 · 离散事件仿真',[opt('并发生成资源',seq(1,8),2),opt('后续依赖镜头',[0,1,2,3],0),opt('每次生成 / 秒',[15,30,45],30)],([workers,deps,seconds])=>{
  workers=+workers;seconds=+seconds;
  const affected=[3,...[4,2,1].slice(0,+deps)], all=[1,2,3,4];
  const xs=seq(1,8);
  const times=n=>{const first=Math.ceil(4/n)*seconds;return [first*2,first+Math.ceil(affected.length/n)*seconds];};
  const [full,local]=times(workers);
  function tracks(label,retry){
    const initial=Math.ceil(4/workers)*seconds;
    return M.range(Math.min(workers,4)).map(slot=>({label:label+(slot+1),events:[...all.flatMap((shot,i)=>i%workers===slot?[{id:String(shot),start:Math.floor(i/workers)*seconds,finish:(1+Math.floor(i/workers))*seconds}]:[]),
      ...retry.flatMap((shot,i)=>i%workers===slot?[{id:String(shot),start:initial+Math.floor(i/workers)*seconds,finish:initial+(1+Math.floor(i/workers))*seconds,color:M.colors[2]}]:[])]}));
  }
  show([['全量 / 局部',full+' / '+local+' 秒'],['生成作业节省',pct((4-affected.length)/8)]],
    gantt([...tracks('全量 ',all),...tracks('局部 ',affected)],full)+chart(xs,[line('全量重试',xs.map(x=>times(x)[0])),line('局部重试',xs.map(x=>times(x)[1]))],{axis:'生成资源数',unit:'完成时间 / 秒',marker:workers,step:true}),
    '<p>初次生成全部镜头后统一重试。依赖镜头以失效闭包计入重试批次，每个镜头同耗时，重试一次即通过。</p>');
});
define('external','文件外置与按需回读','解析仿真',[
  opt('全文回填前缀利用 / %',[0,25,50,75,100],100),
  opt('文件外置前缀利用 / %',[0,25,50,75,100],50),
  opt('累计额外回读 / token',[0,1000,4000,6050,8575,12000,24000])
],([fullReuse,fileReuse,read])=>{
  const full=H.tokenCost(H.full,+fullReuse/100);
  const file=H.tokenCost(H.external,+fileReuse/100);
  const balance=full.fresh-file.fresh;
  const domain=Math.ceil(Math.max(12000,+read,balance)/4000)*4000;
  const xs=[...new Set([...seq(0,domain,domain/6),+read,...(balance>0?[balance]:[])])].sort((a,b)=>a-b);
  show([['全文回填未命中',fmt(full.fresh)],['文件外置未命中',fmt(file.fresh+ +read)],
    ['回读持平点',balance<0?'无':fmt(balance)+' token']],
    chart(xs,[line('全文回填',xs.map(()=>full.fresh)),line('文件外置',xs.map(x=>file.fresh+x))],
      {axis:'累计额外回读 / token',unit:'累计未命中 / token',marker:+read}),
    table(['策略','逻辑输入','前缀命中','未命中'],[
      ['全文回填',fmt(full.logical),fmt(full.hit),fmt(full.fresh)],
      ['文件外置',fmt(file.logical+ +read),fmt(file.hit),fmt(file.fresh+ +read)],
    ])+'<p>首轮冷启动，额外回读全部计入未命中。利用比例作用于各组相邻请求的前缀上界。</p>');
});
define('schedule','任务依赖与协作调度','4.4-1 · 离散事件仿真',[opt('Worker 数',seq(1,6),3),opt('串行协调 / 秒',[0,.5,1,2,3],1),opt('Orion 提取 / 秒',[8,12,16,20],12),opt('同步方式',['异步就绪','分层屏障'])],([slots,fee,imbalance,mode])=>{
  const r=M.schedule(+slots,+fee,+imbalance,mode==='分层屏障');
  const tracks=M.range(+slots).map(i=>({label:'槽 '+(i+1),events:r.events.filter(e=>e.worker===i).map(e=>({...e,critical:r.critical.has(e.id)}))}));
  if(+fee) tracks.push({label:'协调者',events:r.events.map(e=>({id:e.id,start:e.issue,finish:e.start,color:M.colors[2]}))});
  const graphed=r.events.map(e=>({id:e.id,x:e.id==='V'?.95:e.id===e.id.toUpperCase()?.08:.52,y:e.id==='V'?.5:'ABC'.indexOf(e.id.toUpperCase())/2}));
  show([['完成时间',fmt(r.makespan)+' 秒'],['加速比',fmt(r.busy/r.makespan,2)+'×'],['槽利用率',pct(r.utilization)]],
    graph(graphed,r.events.flatMap(e=>e.deps.map(dep=>[dep,e.id])),r.critical)+gantt(tracks,r.makespan,[...r.critical]),
    table(['节点','Worker','派发','开始','完成','约束来源'],r.events.map(e=>[e.id,e.worker+1,e.issue,e.start,e.finish,e.cause??'初始就绪']))+
    '<p>A / B / C 是 Zenith、Orion、Vesta 的提取节点，小写节点是各自复核，V 是统一验收。图高亮含资源约束的关键链，边显示所选同步规则规定的依赖。</p>');
});
define('topology','协作拓扑与通信扩展','4.4-2 · 图算法与数学算例',[opt('活跃配置节点数',[4,8,16,32],8),opt('拓扑',['Star','Chain','Fully Connected','Hierarchical','Sparse Dynamic']),opt('移除节点',['不移除','中心 0','末端节点']),opt('每边每轮 / token',[100,500,1000],500)],([n,mode,removed,length])=>{
  n=+n;
  const r=M.topology(n,mode,removed==='中心 0'?0:removed==='末端节点'?n-1:-1);
  const xs=[4,8,16,32], options=['Star','Chain','Fully Connected','Hierarchical','Sparse Dynamic'];
  const shown=n<=16?M.range(n).filter(i=>!(removed==='中心 0'&&i===0)&&!(removed==='末端节点'&&i===n-1)):null;
  const positions=shown?.map((i,index)=>({id:i,x:.5+.45*Math.cos(index*Math.PI*2/shown.length),y:.5+.48*Math.sin(index*Math.PI*2/shown.length)}));
  show([['通信量',fmt(3*r.edges.length*length)+' token'],['全网送达',r.diameter===null?'不可全达':r.diameter+' 轮'],['可达率',pct(r.reach)]],
    (positions?graph(positions,r.edges):'<p>32 节点在下表查看边数和每轮中心负载。</p>')+
    chart(xs,[line('全连接',xs.map(x=>3*M.topology(x,'Fully Connected',-1).edges.length*length/1000)),
      line(mode,xs.map(x=>3*M.topology(x,mode,-1).edges.length*length/1000),M.colors[1])],{axis:'节点数（未移除节点）',unit:'3 轮通信 / K token',marker:n}),
    table(['拓扑','有向边','每轮中心接收 / token','最远轮数','可达率'],options.map(option=>{
      const row=M.topology(n,option,removed==='中心 0'?0:removed==='末端节点'?n-1:-1);
      return [option,row.edges.length,row.center*length,row.diameter??'不可全达',pct(row.reach)];
    }))+'<p>Sparse Dynamic 使用固定教学快照，每三个节点增加一条连向中心的边。送达轮数按每轮过一跳估计。</p>');
});
define('scaling','故障压力下的协作策略对照','4.4-3 · 可执行规则对照',[opt('比较口径',['预算','时限']),opt('预算 / 成本单位',[12,16,20,24,28,36],24),opt('时限 / 秒',[6,8,10,14,18,24],14)],([mode,limit,deadline])=>{
  const rows=M.scaling(reports,+limit,+deadline,mode);
  const pairs=rows.filter(r=>r.cost!==null).sort((a,b)=>a.cost-b.cost||b.pass-a.pass);
  const frontier=pairs.filter((row,i)=>!pairs.slice(0,i).some(previous=>previous.pass>=row.pass));
  show([['故障压力任务数',42],['当前最高通过率',pct(Math.max(...rows.map(r=>r.pass)))]],
    table(['策略','合成通过率','每次成功成本','平均用时 / 秒'],rows.map(row=>[row.label,pct(row.pass),fmt(row.cost),fmt(row.delay)]))+
    (pairs.length>1?chart(pairs.map(r=>r.cost),[{...line('规则对照结果',digits(pairs.map(r=>r.pass))),points:true},
      line('非支配前沿',pairs.map(r=>frontier.includes(r)?100*r.pass:null),M.colors[1])],{axis:'每次成功成本 / 教学单位',unit:'通过率 / %',max:100,height:181}):'')+
    '<p>先计算完整路径，再按所选上限判定验收并截断对应统计量。未模拟在线取消。</p>',
    '<p>42 个任务中的每份报告都注入故障。三策略投票共用部分输入信号；专业分工与验收比较整套配置。实验先计算完整路径，再按照所选上限判定验收并截断对应统计量。未模拟在线取消。</p>');
});
define('archive','搜索、归档与分支继承','4.5-1 · 多种子搜索仿真',[opt('搜索预算',[8,12,20,32],20),opt('起始位置',[.12,.26,.45,.65],.26),opt('变异幅度',[.08,.16,.28,.45],.28),opt('档案格数',[2,4,6,10],6)],([budget,start,scale,capacity])=>{
  const methods=['贪心','档案','随机'];
  const xs=seq(0,+budget);
  const runs=methods.map(mode=>seq(101,140).map(seed=>M.explore(mode,+budget,+start,+scale,+capacity,seed)));
  const quantile=(values,q)=>values.sort((a,b)=>a-b)[Math.floor(q*(values.length-1))];
  const bands=runs.map((set,i)=>({...line(methods[i],xs.map(j=>quantile(set.map(r=>r.trend[j]),.5))),
    band:{low:xs.map(j=>quantile(set.map(r=>r.trend[j]),.1)),high:xs.map(j=>quantile(set.map(r=>r.trend[j]),.9))}}));
  const example=runs[1][0];
  const ancestral=new Set();
  for(let i=example.best;i>=0;i=example.nodes[i].parent) ancestral.add(i);
  const depth=[0];
  for(let i=1;i<example.nodes.length;i++)depth[i]=depth[example.nodes[i].parent]+1;
  const display=xs.filter(i=>i<=11||ancestral.has(i));
  const tree=graph(display.map(i=>({id:i,x:i/+budget,y:depth[i]/Math.max(1,...depth),title:'候选 '+i+' 得分 '+fmt(example.nodes[i].y,3),
    color:`hsl(142 48% ${93-35*example.nodes[i].y}%)`})),display.filter(i=>i>0).map(i=>[example.nodes[i].parent,i]),ancestral);
  const axis=seq(0,1,.025);
  const trace=chart(axis,[line('双峰目标',axis.map(M.fitness)),
    ...runs.map((set,i)=>({...line(methods[i],axis.map(x=>{
      const found=set[0].nodes.filter(p=>Math.abs(p.x-x)<.0126);
      return found.length?Math.max(...found.map(p=>p.y)):null;
    }),M.colors[i]),points:true}))],{axis:'搜索位置',unit:'目标得分',max:1,height:180});
  show(methods.map((label,i)=>[label+'末轮中位数',fmt(bands[i].values.at(-1),3)]),
    trace+chart(xs,bands,{axis:'候选预算（初始版本为 0）',unit:'历史最佳分',max:1,height:182}),
    '<p>实线为 40 个种子的中位数，半透明带为第 10–90 百分位。下图为种子 101 的教学档案树，展示前 11 个候选和当前最佳路径。绿色深浅是得分，橙色边是最佳继承路径。</p>'+tree+
    table(['候选','父本','得分'],example.nodes.map((n,i)=>[i,n.parent<0?'—':n.parent,fmt(n.y,3)])));
});
define('noise','评价噪声与选择偏差','4.5-2 · 解析估计与抽样',[opt('预算模式',['固定每候选题数','固定总评价次数']),opt('每候选测试题数',[20,30,40,50,75,100,150],50),opt('候选数',[10,25,50,100,200],100),opt('总评价次数',[1000,2500,5000,10000],5000)],([mode,n,m,total])=>{
  n=+n;m=mode==='固定总评价次数'?Math.floor(+total/n):+m;
  const p=.6, rng=M.random(452), sampled=M.range(120).map(()=>M.sum(M.range(n).map(()=>+(rng()<p)))/n);
  const observed=sampled[0], z=1.96, denom=1+z*z/n;
  const center=(observed+z*z/(2*n))/denom;
  const radius=z*Math.sqrt(observed*(1-observed)/n+z*z/(4*n*n))/denom;
  const runs=sampled.sort((a,b)=>a-b);
  const offsets=mode==='固定总评价次数'?[20,30,40,50,75,100,150]:[1,10,25,50,100,150,200];
  const expected=offsets.map(x=>100*(mode==='固定总评价次数'?M.selectionBias(p,x,Math.floor(total/x)):M.selectionBias(p,n,x)));
  show([['最佳观测期望',pct(M.selectionBias(p,n,m))],['独立抽样得分',pct(observed)],['Wilson 95% 区间',pct(center-radius)+'–'+pct(center+radius)]],
    chart(offsets,[line('选择集最高分期望',expected),line('独立集真实期望',offsets.map(()=>60))],
      {axis:mode==='固定总评价次数'?'每候选题数':'候选数',unit:'通过率 / %',min:45,max:100,marker:mode==='固定总评价次数'?n:m}),
    '<p>所有候选真实通过率均为 60%。Wilson 区间针对当前一次独立样本的成功概率。120 次独立样本得分的经验 95% 分位区间为 '+pct(runs[3])+'–'+pct(runs[116])+'。选择集最高分来自精确二项尾和。</p>');
});
define('recursive','改进机制与跨任务迁移','4.5-3 · 可执行策略对照',[opt('最多改版轮数',seq(2,10),7),opt('目标任务分布',['相近报告','故障类型变化']),opt('配对种子',[41,52,63,74],41)],([rounds,transfer,seed])=>{
  const output=M.improve(reports,+rounds,transfer,+seed);
  const xs=output[0].source.map(p=>p.budget);
  const label={固定:'固定规则',提示:'提示可改',工作流:'工作流可改',递归:'改进器可改'};
  show([['工作流达到 10 点迁移收益',output[2].first??'预算内未达到'],['改进器达到 10 点迁移收益',output[3].first??'预算内未达到']],
    chart(xs,output.map(o=>line(label[o.group],digits(o.source.map(p=>p.test)))),{axis:'累计评价任务数',unit:'留出通过率 / %',max:100,height:178})+
    chart(xs,output.map(o=>line(label[o.group],digits(o.target.map(p=>p.gain)))),{axis:'从共同初始策略开始的评价任务数',unit:'迁移收益 / 百分点',height:178}),
    table(['组别','累计评价','候选开关','候选验证分','留出分','累计接受','下一轮提案顺序'],output.flatMap(o=>o.source.map(p=>[
      label[o.group],p.budget,p.candidate,p.validation===undefined?'—':pct(p.validation),pct(p.test),p.accepted??0,p.order.join(' → ')
    ])))+
    '<p>每轮候选评估 24 个任务，基线得分可以从缓存复用。阶段结束后才在每个冻结版本上评价 36 道独立任务。迁移时四组从同一初始任务策略出发，只继承提案顺序。这里的提示是可执行规则开关，改进器只改候选排序。结果是这个封闭搜索空间中的实验读数。</p>');
});
define('structures','参考模型的 Prefill 与状态容量','扩展数学算例',[opt('参考模型',['dense','moe']),opt('前缀已缓存 / %',[0,50,90],0)],([model,percentage])=>{
  const modelData=data.models[model];
  const series=modelData.prefix[String(percentage)];
  const rows=series.map(r=>[r.length,r.new,r.total,r.main_kv_bytes+r.index_key_bytes+r.recurrent_state_bytes+r.convolution_state_bytes]);
  const display=rows.find(r=>r[0]===2048)??rows[0];
  show([['模型',modelData.name],['示例工作点',fmt(display[0])+' token'],['状态',fmt(display[3]/2**20,2)+' MiB']],
    table(['输入 token','新增 token','Prefill / TFLOP','状态 / MiB'],rows.map(r=>[fmt(r[0]),fmt(r[1]),fmt(r[2]/1e12,3),fmt(r[3]/2**20,2)])),
    table(['输入 token','线性 / TFLOP','Attention / TFLOP','索引 / TFLOP','主 KV / MiB','Index Key / MiB','GDN 等固定状态 / MiB'],series.map(r=>[
      fmt(r.length),fmt(r.linear/1e12,3),fmt(r.attention/1e12,3),fmt(r.index/1e12,3),fmt(r.main_kv_bytes/2**20,2),fmt(r.index_key_bytes/2**20,2),fmt((r.recurrent_state_bytes+r.convolution_state_bytes)/2**20,2)
    ])));
});

const active=lab[id];
if(active){
  document.querySelector('h1').textContent=active.title;
  document.querySelector('#type').textContent=active.type;
  const queryText=data?.retrieval?.['All evidence']?.rows;
  const inputs = active.params.map((parameter,index)=>{
    const field=document.createElement('div'), caption=document.createElement('div');
    const label=document.createElement('label'), output=document.createElement('output');
    const input=document.createElement('input');
    field.className='control';
    caption.className='control-caption';
    input.type='range';
    input.id='control-'+index;
    input.min='0';
    input.max=parameter.values.length-1;
    input.step='1';
    input.value=parameter.values.indexOf(parameter.value);
    label.htmlFor=input.id;
    label.textContent=parameter.name;
    output.htmlFor=input.id;
    caption.append(label,output);
    field.append(caption,input);
    controls.append(field);

    const valueLabel=value=>{
      if(parameter.name==='查询'&&queryText) {
        const text=queryText[value].query;
        return String(Number(value)+1)+' · '+(text.includes('Top-k')?'Cygnus Top-k 勘误':text.split(' ').slice(0,3).join(' '));
      }
      return String(retrievalLabels[value]||value);
    };
    function update(){
      const value=parameter.values[Number(input.value)];
      output.value=valueLabel(value);
      input.setAttribute('aria-valuetext',output.value);
      return value;
    }
    return {input,update};
  });
  const render=()=>active.run(inputs.map(({update})=>update()));
  let animation=0;
  controls.addEventListener('input',()=>{
    for(const {update} of inputs) update();
    if(animation) cancelAnimationFrame(animation);
    animation=requestAnimationFrame(()=>{animation=0;render();});
  });
  controls.addEventListener('change',()=>{
    if(animation) cancelAnimationFrame(animation);
    animation=0;
    render();
  });
  controls.addEventListener('submit',event=>event.preventDefault());
  let width=0;
  new ResizeObserver(entries=>{
    const next=Math.round(entries[0].contentRect.width);
    if(next>0&&next!==width){width=next;render();}
  }).observe(plots);
  render();
} else {
  document.querySelector('h1').textContent='第四章交互实验';
  plots.innerHTML='<p>从书中对应小节打开实验。</p>';
}

const frame = window.frameElement;
if(frame) {
  const main=document.querySelector('main');
  const fit=()=>{frame.height=String(Math.ceil(main.getBoundingClientRect().height));};
  new ResizeObserver(fit).observe(main);
  fit();
}
