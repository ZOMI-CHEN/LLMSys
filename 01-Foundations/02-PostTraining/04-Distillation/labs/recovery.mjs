// Run node recovery.mjs. The page executes the same experiment in-browser.
// Environment v1, with a separate paired evaluation. Integer order IDs are disjoint. A typed error code, not the
// wording of the diagnostic, is the observation available to the policy.
const range = n => Array.from({length:n},(_,i)=>i)
const groups = ['A 最终回答','B 成功轨迹','C 离线纠错','D 在线软目标','E 固定软目标']
const names = ['类型错误','字段改名','可重试超时']
const train = range(120).map(i=>i+1)
const test = range(300).map(i=>1001+i)
function random(seed){
  return ()=>((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/4294967296)
}
function soft(z){
  const v=z.map(Math.exp),sum=v.reduce((a,b)=>a+b)
  return v.map(x=>x/sum)
}
// First actions: valid request, wrong type, obsolete field.
// Retry actions: cast, rename, repeat. Answer: copy returned state or guess.
function call(id,action,retry=-1){
  const key=action===2?'order':'order_id'
  const params={[key]:action===1?id:String(id)}
  const error=key!=='order_id'?1:typeof params[key]!=='string'?0:id%5===0?2:-1
  if(error>=0 && retry!==error) return {error}
  return {status:['运输中','已签收','已到站'][id%3]}
}
const initial=()=>[[0,.2,-.2],[0,0,0],[0,0,0],[0,0,0],[0,0]]
const cases=test.map(id=>[0,1,2].map(a=>call(id,a).error))
function evaluate(z){
  const [first,...rest]=z.map(soft),reply=rest[3][0]
  let hit=0,recovered=0
  for(const errors of cases) first.forEach((p,a)=>{
    const error=errors[a]
    if(error===undefined) hit+=p
    else recovered+=p*rest[error][error]
  })
  const success=(hit+recovered)*reply
  return [100*success/test.length,100*hit/test.length,100*recovered/(test.length-hit),
    (2*test.length-hit)/success,100*reply,...names.map((_,i)=>100*rest[i][i]),
    (2*test.length-hit)/test.length,(test.length+2*(2*test.length-hit))/success]
}
// A paired snapshot is a fixed queue of validation failures. The next
// validation runs only after its predecessor has been fixed. Enumerate
// actions exactly; do not multiply probabilities averaged across seeds.
function paired(z,first,variant,limit){
  const queue=variant?[first,(first+1)%3]:[first]
  function solve(index,left){
    if(index===queue.length)return 1
    if(!left)return 0
    const error=queue[index],p=soft(z[error+1])[error]
    return p*solve(index+1,left-1)+(1-p)*solve(index,left-1)
  }
  const fix=soft(z[first+1])[first]
  return [100*fix,100*solve(0,limit),100*(1-fix)]
}
function pairedMean(g,cap,steps,error,variant,limit){
  const samples=data[g].map(rows=>{
    const row=rows.findLast(r=>(steps?r.units[0]:r.cost)<=cap)
    return paired(row.policy,error,variant,limit)
  })
  return [0,1,2].map(i=>samples.reduce((s,p)=>s+p[i],0)/samples.length)
}
function run(g,seed){
  const z=initial(),rng=random(seed),softLabel=g>=3
  const ledger=[0,0,0,0] // updates, teacher, rollout, tool
  const rows=[]
  function record(){
    rows.push({cost:ledger.reduce((a,b)=>a+b),units:ledger.slice(),metrics:evaluate(z),policy:z.map(row=>row.slice())})
  }
  record()
  for(let i=0;ledger[0]<360 || ledger.reduce((a,b)=>a+b)<1500;i++){
    const id=train[i%train.length],events=[]
    if(g>0){
      let a=0
      if(g===2||g===4) a=i%2?1:2 // fixed errors; every fifth slot injects a timeout
      if((g===2||g===4)&&id%5===0) a=0
      if(g===3){
        const u=rng(),p=soft(z[0])
        a=u<p[0]?0:u<p[0]+p[1]?1:2
      }
      // B retains successful calls only, other groups see the fault schedule.
      const {error}=call(id,a)
      if(g===1 && error!==undefined){ledger[1]+=2; ledger[3]++; continue}
      events.push([0,0])
      if(error!==undefined){
        // Only the correction is a target at the failed prefix.
        events.push([1+error,error])
      }
    }
    events.push([4,0])
    for(const [s,target] of events){
      const p=soft(z[s]),eps=softLabel ? .06 : 0
      for(let j=0;j<p.length;j++){
        const q=j===target?1-eps:eps/(p.length-1)
        z[s][j]+=.12*(q-p[j])
      }
      ledger[0]++
      ledger[1]+=softLabel?1:2
      if(g===3 && s===0) ledger[2]++
      if(s!==4) ledger[3]++
      record()
    }
  }
  return rows
}
const data=groups.map((_,i)=>range(i===3?12:1).map(j=>run(i,2026+j)))
function average(g,cap,equalSteps=false){
  const rows=data[g].map(rows=>rows.findLast(r=>(equalSteps?r.units[0]:r.cost)<=cap))
  return rows[0].metrics.map((_,i)=>rows.reduce((sum,r)=>sum+r.metrics[i],0)/rows.length)
}
function breakdown(g,cap,steps){
  const rows=data[g].map(rows=>rows.findLast(r=>(steps?r.units[0]:r.cost)<=cap))
  return rows[0].units.map((_,i)=>rows.reduce((sum,r)=>sum+r.units[i],0)/rows.length)
}
if(typeof document==='undefined'){
  const {default:assert}=await import('node:assert/strict')
  for(let i=0;i<3;i++){
    assert.equal(paired(initial(),i,true,1)[1],0)
    assert.ok(Math.abs(paired(initial(),i,true,2)[1]-100/9)<1e-9)
    assert.ok(Math.abs(paired(initial(),i,false,2)[1]-500/9)<1e-9)
  }
  assert.equal(call(17,1,0).status,'已到站')
  for(const [a,id,err] of [[1,17,0],[2,17,1],[0,20,2]]){
    assert.equal(call(id,a).error,err)
    assert.ok(call(id,a,err).status)
    assert.equal(call(id,a,(err+1)%3).error,err)
  }
  assert.deepEqual(groups.map((_,g)=>average(g,360,true)[0].toFixed(2)),['50.27','82.87','91.30','85.74','86.51'])
  assert.deepEqual(groups.map((_,g)=>average(g,1000)[0].toFixed(2)),['50.22','81.35','88.73','85.14','86.81'])
  for(const g of groups.keys()){
    assert.equal(breakdown(g,360,true)[0],360)
    assert.ok(breakdown(g,1000,false).reduce((a,b)=>a+b)<=1000)
  }
  for(const g of groups.keys()){
    console.log('paired',groups[g],pairedMean(g,1000,false,0,true,2))
    for(const [n,s] of [[360,true],[1000,false]])console.log(groups[g],n,average(g,n,s).map(x=>x.toFixed(2)).join(' '))
  }
}else{
  const $=s=>document.querySelector(s),canvas=$('canvas')
  const colors=['#757575','#b75021','#2167ad','#12845d','#863cb9']
  function render(){
    const limit=+$('#budget').value,steps=$('select').value==='steps'
    $('#value').textContent=limit+(steps?' 次更新':' 单位')
    const stats=groups.map((_,g)=>average(g,limit,steps))
    const trials=data[3].map(rows=>rows.findLast(r=>(steps?r.units[0]:r.cost)<=limit).metrics[0])
    $('#spread').innerHTML='自然运行成功率 · D 组 12 个种子　'+Math.min(...trials).toFixed(2)+'% – '+Math.max(...trials).toFixed(2)+'%'+
      '<div style="display:flex;gap:4px;align-items:end;height:56px">'+trials.map((v,i)=>'<div title="'+(2026+i)+' · '+v.toFixed(2)+'%" style="flex:1;background:#137e67;height:'+v+'%"></div>').join('')+'</div>'+
      '<small>种子 2026–2037，每柱从 0 起算。A–E 依次为 '+stats.map(r=>r[0].toFixed(2)+'%').join('、')+'。</small>'
    function table(id,rows,labels,digits){
      $(id).innerHTML=rows.map((row,g)=>'<tr><th style="color:'+colors[g]+'">'+groups[g]+'</th>'+row.map((v,i)=>'<td data-label="'+labels[i]+'">'+v.toFixed(digits[i])+(digits[i]===1?'%':'')+'</td>').join('')+'</tr>').join('')
    }
    table('#natural',stats.map(row=>[0,1,2,8,3,9,4].map(i=>row[i])),
      ['任务成功','首次成功','条件恢复','调用/请求','调用/成功','成本/成功','答复正确'],[1,1,1,2,2,2,1])
    const error=$('#which').selectedIndex,variant=$('#variant').selectedIndex===1,tries=+$('#limit').value
    $('#limitValue').textContent=tries+' 次'
    $('#fault').textContent='相同失败前缀 · '+names[error]+(variant?' → '+names[(error+1)%3]:'')+'。修正后'+(variant?'还需处理第二个故障。':'工具即返回成功。')
    table('#paired',groups.map((_,g)=>pairedMean(g,limit,steps,error,variant,tries)),['下一步修正','限次恢复','重复报错'],[1,1,1])
    $('#ledger').innerHTML=groups.map((name,g)=>{
      const units=breakdown(g,limit,steps)
      return '<tr><th>'+name[0]+'</th>'+[...units,units.reduce((a,b)=>a+b)].map((x,i)=>'<td data-label="'+['学生更新','教师','学生采样','工具','总计'][i]+'">'+Number(x.toFixed(1))+'</td>').join('')+'</tr>'
    }).join('')
    const w=canvas.clientWidth,r=devicePixelRatio
    canvas.width=w*r;canvas.height=265*r
    const ctx=canvas.getContext('2d');ctx.scale(r,r)
    const X=n=>40+(w-62)*n/1500,Y=y=>222-y*1.88
    ctx.font='12px system-ui';ctx.fillStyle='#354e59';ctx.fillText('任务成功率 (%)',4,16)
    for(const n of [0,25,50,75,100]){
      ctx.fillStyle='#dfebea';ctx.fillRect(40,Y(n),w-62,1)
      ctx.fillStyle='#354e59';ctx.fillText(n,8,Y(n)+4)
    }
    ctx.textAlign='center'
    for(const n of [0,500,1000,1500])ctx.fillText(n,X(n),240)
    ctx.fillText('累计训练总成本（教学单位）',w/2,261)
    for(const g of groups.keys()){
      ctx.beginPath();ctx.lineWidth=2;ctx.strokeStyle=ctx.fillStyle=colors[g]
      for(let n=0;n<=1500;n+=15)ctx.lineTo(X(n),Y(average(g,n)[0]))
      ctx.stroke()
      if(!steps){ctx.beginPath();ctx.arc(X(limit),Y(stats[g][0]),4,0,7);ctx.fill()}
    }
  }
  $('select').onchange=()=>{
    const steps=$('select').value==='steps'
    $('#budget').max=steps?360:1500;$('#budget').value=steps?360:1000;render()
  }
  $('#budget').oninput=$('#which').onchange=$('#variant').onchange=$('#limit').oninput=render
  new ResizeObserver(render).observe(canvas)
  new ResizeObserver(()=>{if(window.frameElement)window.frameElement.style.height=document.body.offsetHeight+4+'px'}).observe(document.body)
  render()
}
