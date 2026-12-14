export const strategies = ['直接工具循环','有状态备选','显式规划','核验与恢复'];
export const colors = ['#2160b0','#198254','#b36815','#ad4044'];
export const range = (n, start=0) => Array.from({length:n}, (_,i)=>i+start);
export const sum = a => a.reduce((x,y)=>x+y,0);
export const mean = a => sum(a)/a.length;
export function random(seed) {
  let value = seed >>> 0;
  return () => ((value = (Math.imul(value,1664525)+1013904223)>>>0) / 4294967296);
}

export function allocation(budget, p, level) {
  return range(budget,1).map(n=>{
    const verify=budget-n, hit=1-(1-p)**n;
    const select=level===0 ? 0 : level===3 ? +(verify>0) :
      1-Math.exp(-[0,.65,1.8][level]*verify/n);
    return {n,verify,hit,accepted:p+(hit-p)*select};
  });
}

export function reliability(length,p) {
  return [p**length,...[.8,.25,.08].map(r=>(1-(1-p)*r)**length)];
}

export function auditRun(reports, group, budget, fields, fault, index=0) {
  const events=[];
  let calls=0, tools=0, good=true;
  function event(label, kind='tool') {
    if (kind==='model' && calls>=budget) {
      events.push(['预算耗尽',label,calls,'失败']); return false;
    }
    if (kind==='model') calls++;
    if (kind==='tool') tools++;
    events.push([kind==='tool'?'工具':'决策',label,calls,'继续']); return true;
  }
  function result(accepted) {return {accepted,cost:100*calls+250*tools,calls,tools,events};}
  if(group>=2&&!event('规划核验字段','model')) return result(false);
  for(let i=0;i<fields;i++) {
    const report=reports[(i+index)%reports.length];
    const condition=i===0 ? fault : ['clear','missing','tool','clear'][(index+i)%4];
    if(!event(report.id+'：选择读取路线','model')) return result(false);
    event(condition==='silent'?'返回一份未标注过期的证据':condition==='clear'?'返回目标版本证据':'读取失败或缺页');
    if(group===3&&!event('独立核对目标版本、字段和来源','model')) return result(false);
    if(condition!=='clear') {
      const canRecover=condition==='silent'?group===3: group>=1 && (group>=2 || index%3!==0);
      if(canRecover) {
        if(!event('选择等价工具或同版勘误','model')) return result(false);
        event('原文回读与版本确认');
      } else good=false;
    }
  }
  if(!event('提交并统一验收','model')) return result(false);
  events.push(['验收',good?'完整通过':'版本或证据不符',calls,good?'通过':'失败']);
  return result(good);
}

export const preferences = [
  {record:1,start:1,end:99,scope:'all',lang:'English'},
  {record:12,start:10,end:99,scope:'internal',lang:'Chinese'},
  {record:17,start:18,end:18,scope:'internal',lang:'Japanese'}
];
export function readMemory(valid, known, scope, strategy) {
  const seen=preferences.filter(r=>r.record<=known&&(r.scope===scope||r.scope==='all'));
  const chosen = strategy==='日志' ? seen.at(-1) : strategy==='摘要' ? seen[0] :
    seen.filter(r=>r.start<=valid&&r.end>=valid).at(-1);
  return {chosen,rows:preferences.map(r=>[r.record,r.start,r.end===99?'持续':r.end,r.scope,r.lang,
    r===chosen?'选中':r.record>known?'尚未知晓':r.scope!=='all'&&r.scope!==scope?'作用域不同':
    r.start>valid||r.end<valid?'该日无效':'被其他条目覆盖'])};
}

export function prefixRounds(retained, overhead) {
  const logical=[30,40,50,55,60], hits=[0,30,45,50,55];
  const compressed=[30,40,20,25,30], reused=[0,30,retained,20,25];
  return {logical,hits,compressed,reused,newFull:logical.map((v,i)=>v-hits[i]),
    newCompact:compressed.map((v,i)=>v-reused[i]),compression:[0,0,overhead,0,0]};
}

export function recover(reports, faultAt, method) {
  const steps=reports.flatMap(r=>[{type:'证据',id:r.id},{type:'提交',id:r.id}]);
  const durable=[];
  let evidence=new Set(), receipts=new Set(), duplicates=0, repeated=0, lost=0;
  const events=[];
  function act(index, replay) {
    const step=steps[index];
    if(replay) repeated++;
    if(step.type==='证据') evidence.add(step.id);
    else if(!receipts.has(step.id)) {
      if(durable.includes(step.id)) duplicates++;
      durable.push(step.id);
      receipts.add(step.id);
    }
    events.push([replay?'恢复':'首次',index+1,step.id,step.type,durable.filter(id=>id===step.id).length]);
  }
  for(let i=0;i<faultAt;i++) act(i,false);
  const before=evidence.size;
  const checkpoint=2*Math.floor((faultAt-1)/2);
  let cursor=0;
  if(method==='持久操作标识') {
    cursor=checkpoint;
    evidence=new Set(reports.slice(0,cursor/2).map(r=>r.id));
    receipts=new Set(durable);
  } else if(method==='任务检查点') {
    cursor=checkpoint;
    evidence=new Set(reports.slice(0,cursor/2).map(r=>r.id));
    receipts=new Set(reports.slice(0,cursor/2).map(r=>r.id));
  } else if(method==='仅会话历史') {
    cursor=checkpoint; evidence=new Set(); receipts=new Set();
  } else {
    evidence=new Set(); receipts=new Set();
  }
  lost=before-evidence.size;
  events.push(['中断',faultAt,'—','恢复游标 '+cursor,'—']);
  for(let i=cursor;i<steps.length;i++) act(i,i<faultAt);
  const accepted=evidence.size===reports.length&&durable.length===reports.length;
  return {events,repeated,duplicates,lost,accepted,seconds:2+repeated*3};
}

export function schedule(slots, dispatch, imbalance, barrier) {
  const tasks={A:[8,[]],B:[imbalance,[]],C:[10,[]],a:[5,['A']],b:[2,['B']],c:[3,['C']],V:[2,['a','b','c']]};
  const free=range(slots).map(()=>({time:0,id:null}));
  const end=new Map(); let manager={time:0,id:null};
  const events=[];
  const names=Object.keys(tasks);
  while(end.size<names.length) {
    const available=names.filter(id=>!end.has(id)).flatMap(id=>{
      let [duration,deps]=tasks[id];
      if(barrier&&['a','b','c'].includes(id)) deps=['A','B','C'];
      if(!deps.every(dep=>end.has(dep))) return [];
      const worker=free.reduce((best,v,i)=>v.time<free[best].time?i:best,0);
      const blockers=[...deps.map(dep=>end.get(dep)),free[worker],manager];
      const latest=blockers.reduce((best,v)=>v.time>best.time?v:best,{time:0,id:null});
      return [{id,worker,issue:latest.time,duration,cause:latest.id,deps}];
    });
    // Share Python reference's ASCII tie-break, including uppercase before lowercase.
    const first=Math.min(...available.map(a=>a.issue));
    const next=available.filter(a=>a.issue===first).sort((a,b)=>a.id<b.id?-1:1)[0];
    next.start=next.issue+dispatch;
    next.finish=next.start+next.duration;
    end.set(next.id,{time:next.finish,id:next.id});
    free[next.worker]=end.get(next.id);
    if(dispatch) manager={time:next.start,id:next.id+'-dispatch'};
    events.push(next);
  }
  const critical=new Set();
  let id='V';
  while(id) {
    critical.add(id);
    const item=events.find(t=>t.id===id.replace('-dispatch',''));
    id=item.cause;
  }
  const makespan=end.get('V').time;
  const busy=sum(events.map(e=>e.duration));
  return {events,critical,makespan,busy,utilization:busy/(slots*makespan)};
}

export function topology(n, mode, removed) {
  const edges=[];
  function add(a,b) {if(a!==b&&!edges.some(([x,y])=>x===a&&y===b)) edges.push([a,b]);}
  function both(a,b) {add(a,b);add(b,a);}
  for(let i=1;i<n;i++) {
    if(mode==='Star') both(0,i);
    if(mode==='Chain') both(i-1,i);
    if(mode==='Hierarchical') both(Math.floor((i-1)/2),i);
    if(mode==='Sparse Dynamic') {both(i-1,i);if(i%3===0)both(0,i);}
    if(mode==='Fully Connected') for(let k=0;k<i;k++) both(i,k);
  }
  const alive=edges.filter(([a,b])=>a!==removed&&b!==removed);
  const nodes=range(n).filter(i=>i!==removed);
  const distances=nodes.map(src=>{
    const found=new Map([[src,0]]), queue=[src];
    for(const node of queue) for(const [a,b] of alive) if(a===node&&!found.has(b)) {
      found.set(b,found.get(a)+1);queue.push(b);
    }
    return found;
  });
  const reached=sum(distances.map(d=>d.size-1));
  return {edges:alive,diameter:reached===nodes.length*(nodes.length-1)?
    Math.max(0,...distances.flatMap(d=>Array.from(d.values()))):null,
    reach:reached/(nodes.length*(nodes.length-1)),center:alive.filter(e=>e[1]===0).length};
}

export function selectionBias(p,n,m) {
  const masses=range(n+1).map(k=>{
    let log=0;
    for(let i=1;i<=k;i++) log+=Math.log((n+1-i)/i);
    return Math.exp(log+k*Math.log(p)+(n-k)*Math.log1p(-p));
  });
  let cumulative=0;
  return sum(masses.slice(0,-1).map(mass=>{
    cumulative+=mass;return 1-Math.min(1,cumulative)**m;
  }))/n;
}

const faultKinds = ['missing','silent','tool','conflict','omitted'];
function reportCases(reports, seed, frequencies, n) {
  const rng=random(seed);
  return range(n).map(i=>({
    id:i, reports:reports.map((report,j)=>{
      let draw=rng()*sum(frequencies), fault='clear';
      for(let k=0;k<faultKinds.length;k++) {
        draw-=frequencies[k];
        if(draw<0){fault=faultKinds[k];break;}
      }
      return {report,fault,load:2+Math.floor(rng()*6),signal:rng(),retry:rng(),order:j};
    }),
  }));
}

function checkReport(input, action) {
  const {report,fault,load,signal,retry}=input;
  const value=report[report.required];
  const page=report.page;
  const fixed={
    missing:action.mirror, silent:action.version,
    tool:action.fallback||(action.retry&&retry<.45),
    conflict:action.original, omitted:action.nullable,
  };
  const filtered=fault in fixed ? fixed[fault] : true;
  const expected=fault==='omitted'?value.map((v,i)=>i===7?null:v):value;
  let extracted=[...expected], version=report.required, evidencePage=page;
  if(!filtered) {
    if(fault==='silent') {version=report.v1&&report.required!=='v1'?'v1':'draft';extracted=report.v1&&report.required!=='v1'?[...report.v1]:expected.map((v,i)=>i===4?v+1:v);}
    if(fault==='conflict') extracted[1]+=1;
    if(fault==='omitted') extracted[7]='KV';
    if(fault==='missing'||fault==='tool') evidencePage=null;
  }
  const verified=version===report.required&&evidencePage===page&&expected.every((v,i)=>v===extracted[i]);
  const signature=JSON.stringify([version,evidencePage,extracted]);
  return {verified,signature,cost:load+(action[({missing:'mirror',silent:'version',tool:'fallback',conflict:'original',omitted:'nullable'})[fault]]?2:0),
    delay:load+Number(!!fixed[fault]), signal};
}

export function scaling(reports, limit, deadline, mode) {
  const groups=['单 Agent','工具并行','追加推理','三策略投票','同构分工','专业分工与验收'];
  const data=reportCases(reports,321,[2,3,2,2,1],42);
  const common={retry:true,nullable:true};
  const plans=[
    common, common, {...common,mirror:true,version:true},
    common, {...common,mirror:true,fallback:true},
    {...common,mirror:true,version:true,fallback:true,original:true}
  ];
  return groups.map((label,i)=>{
    const rows=data.map(task=>{
      const outputs=task.reports.map(row=>{
        const first=checkReport(row,plans[i]);
        if(i!==3)return first;
        const others=[checkReport(row,{...common,version:row.signal>.4,mirror:true}),
          checkReport(row,{...common,original:row.signal<.55,fallback:true})];
        const samples=[first,...others];
        const majority=samples.find(sample=>samples.filter(other=>other.signature===sample.signature).length>=2);
        return {verified:majority?.verified===true,
          cost:sum(samples.map(sample=>sample.cost)),delay:Math.max(...samples.map(sample=>sample.delay))};
      });
      const cost=sum(outputs.map(r=>r.cost))+(i===2?6:i>=4?5:0);
      const delay=(i===0||i===2||i===3?sum(outputs.map(r=>r.delay)):Math.max(...outputs.map(r=>r.delay)))+(i>=4?3:0);
      const pass=outputs.every(r=>r.verified)&&(mode==='预算'?cost<=limit:delay<=deadline);
      return {cost,delay,pass};
    });
    const passes=rows.filter(row=>row.pass).length;
    return {label,pass:passes/rows.length,cost:passes?sum(rows.map(row=>mode==='预算'?Math.min(limit,row.cost):row.cost))/passes:null,
      delay:mean(rows.map(row=>mode==='时限'?Math.min(deadline,row.delay):row.delay))};
  });
}

const policyKeys=['mirror','version','fallback','original','nullable'];
const basePolicy={retry:true,nullable:false};
function score(data, policy) {
  const results=data.map(task=>{
    const rows=task.reports.map(row=>checkReport(row,policy));
    return {ok:rows.every(row=>row.verified),cost:sum(rows.map(row=>row.cost))};
  });
  return {quality:mean(results.map(x=>+x.ok)),cost:mean(results.map(x=>x.cost))};
}

function optimize({initial, proposer, group, feedback, validation, rounds}) {
  const allowed = group==='提示' ? ['version','nullable'] : policyKeys;
  let policy={...initial}, order=[...proposer], accepted=0;
  const trace=[{policy,order,candidate:'初始'}];
  const missed=policyKeys.map((key,i)=>[key,feedback.flatMap(task=>task.reports).filter(row=>row.fault===faultKinds[i]).length]);
  const feedbackOrder=missed.sort((a,b)=>b[1]-a[1]).map(p=>p[0]);
  for(let i=0;i<rounds;i++) {
    const key=order[i%order.length];
    const candidate={...policy};
    if(group!=='固定'&&allowed.includes(key)) candidate[key]=!policy[key];
    const base=score(validation,policy), next=score(validation,candidate);
    if(next.quality>base.quality || (next.quality===base.quality&&next.cost<base.cost)) {
      policy=candidate; accepted++;
      if(group==='递归') order=feedbackOrder;
    }
    trace.push({policy,order,candidate:key,validation:next.quality,accepted});
  }
  return trace;
}

export function improve(reports, rounds, transfer, seed) {
  const sets={
    feedback:reportCases(reports,seed+1,[2,9,1,1,1],18),
    validation:reportCases(reports,seed+2,[2,7,2,1,2],24),
    held:reportCases(reports,seed+3,[2,6,2,2,2],36),
    transfer:reportCases(reports,seed+4,transfer==='相近报告'?[2,8,2,1,1]:[2,1,8,6,1],24),
    transferTest:reportCases(reports,seed+5,transfer==='相近报告'?[2,8,2,1,1]:[2,1,8,6,1],36)
  };
  const defaultOrder=['mirror','fallback','original','version','nullable'];
  return ['固定','提示','工作流','递归'].map(group=>{
    const run=optimize({initial:basePolicy,proposer:defaultOrder,group,rounds,
      feedback:sets.feedback,validation:sets.validation});
    const inherited=run.at(-1).order;
    const shifted=optimize({initial:basePolicy,proposer:inherited,group,rounds,
      feedback:sets.transfer,validation:sets.transfer});
    const initialScore=score(sets.transferTest,basePolicy).quality;
    const source=run.map((point,i)=>({...point,budget:i*24,test:score(sets.held,point.policy).quality}));
    const target=shifted.map((point,i)=>({...point,budget:i*24,gain:score(sets.transferTest,point.policy).quality-initialScore}));
    return {group,source,target,first:target.find(p=>p.gain>=.1)?.budget ?? null};
  });
}

export const fitness=x=>Math.max(.72*Math.exp(-((x-.26)**2)/.025),Math.exp(-((x-.81)**2)/.011));
export function explore(method,budget,start,scale,capacity,seed) {
  const rng=random(seed);
  let archive=[{x:start,y:fitness(start),parent:-1}],best=0;
  const nodes=[archive[0]],trend=[archive[0].y];
  const clamp=x=>Math.min(1,Math.max(0,x));
  for(let i=1;i<=budget;i++) {
    const parent=method==='贪心'?nodes[best]:archive[Math.floor(rng()*archive.length)];
    const x=method==='随机'?rng():clamp(parent.x+(2*rng()-1)*scale);
    const next={x,y:fitness(x),parent:nodes.indexOf(parent)};
    nodes.push(next);
    if(next.y>nodes[best].y) best=i;
    if(method==='档案') {
      const zone=Math.min(capacity-1,Math.floor(x*capacity));
      const found=archive.findIndex(p=>Math.min(capacity-1,Math.floor(p.x*capacity))===zone);
      if(found<0) archive.push(next);
      else if(archive[found].y<next.y) archive[found]=next;
    }
    trend.push(nodes[best].y);
  }
  return {nodes,trend,best};
}
