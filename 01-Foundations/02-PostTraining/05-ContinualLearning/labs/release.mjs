// node release.mjs > audit.json  (no dependencies, deterministic)
const start = 1700000000
const records = [['A',-1],['B',0],['C',120],['D',3600],['E',3601]]
const cases = [
  ['旧版','v1',0,3600,['B','C']],
  ['新版','v2',0,3600,['B','C']],
  ['新版','v2',120,3601,['C','D']],
  ['缺版本',null,0,3600,[]],
  ['已退役','v1',0,3600,[]]
]
const requests = ['C','D','E','F'].flatMap(device=>cases.map(([slice,version,a,b,expected],i)=>({
  id:device+(i+1),device,slice,version,retired:slice==='已退役',a:start+a,b:start+b,expected
})))
const base={bias:-0.4,weight:0.4}
const feature=v=>v==='v1'?-.5:.5
const score=(model,v)=>model.bias+model.weight*feature(v)

// Each example has three input tokens and one supervised action token.
// The deterministic version parser and the no-call rules are frozen.
function train(oldCount){
  const model={...base}
  const batch=Array.from({length:4},(_,i)=>({
    device:i%2?'B':'A',version:i<oldCount?'v1':'v2',target:i<oldCount?0:1
  }))
  const history=[{...model}]
  for(let step=0;step<6;step++){
    let db=0,dw=0
    for(const {version,target} of batch){
      const err=1/(1+Math.exp(-score(model,version)))-target
      db+=err/4
      dw+=err*feature(version)/4
    }
    model.bias-=.5*db
    model.weight-=.5*dw
    history.push({...model})
  }
  return {model,batch,history,steps:6,lr:.5,forward:96,supervised:24,old:6*oldCount}
}

// Tool uses the actual endpoint, independent of what the policy predicts.
function query(endpoint,[a,b]){
  const scale=endpoint==='v1'?1:1000
  return records.filter(([,offset])=>{
    const timestamp=(start+offset)*scale
    return a<=timestamp && timestamp<b
  }).map(([id])=>id)
}
function run(model,req,drop){
  const version=drop?null:req.version
  const rule=req.retired?'迁移':!version?'追问':version==='v1'?'秒':'毫秒'
  const action=req.retired?'迁移':!version?'追问':score(model,version)>=0?'毫秒':'秒'
  const factor=action==='秒'?1:action==='毫秒'?1000:0
  const args=factor?[req.a*factor,req.b*factor]:null
  const returned=args?query(req.version,args):[]
  const expectedAction=req.retired?'迁移':!req.version?'追问':req.version==='v1'?'秒':'毫秒'
  const idsOK=returned.length===req.expected.length && req.expected.every(id=>returned.includes(id))
  const pass=action===expectedAction && idsOK && Boolean(args)===Boolean(req.expected.length)
  return {...req,visible:version,rule,action,endpoint:args?req.version:null,args,returned,
    calls:args?1:0,retries:0,pass}
}
export function boundaries(training){
  return training.history.map(model=>{
    const pass=key=>requests.filter(r=>r.slice===key).map(r=>run(model,r,false).pass)
    const grad=v=>1/(1+Math.exp(-score(model,v)))-Number(v==='v2')
    return {boundary:-model.bias/model.weight, old:pass("旧版").every(Boolean),
            recent:pass("新版").every(Boolean), conflict:.75*grad("v1")*grad("v2")}
  })
}
export function experiment(){
  const reference=requests.map(r=>run(base,r,false))
  const names=['移除版本','线上基座','仅新版','混合回放']
  const results=[null,null,train(0),train(1)].map((training,i)=>{
    const model=training?.model??base
    const rows=requests.map(r=>run(model,r,i===0))
    const count=(list,predicate)=>list.filter(predicate).length
    const slices={}
    for(const key of ['旧版','新版','缺版本','已退役']){
      const group=rows.filter(r=>r.slice===key)
      const paired=group.map(r=>[reference.find(x=>x.id===r.id),r])
      const lost=count(paired,([p,c])=>p.pass&&!c.pass)
      const fixed=count(paired,([p,c])=>!p.pass&&c.pass)
      slices[key]={pass:count(group,r=>r.pass),n:group.length,lost,fixed,
        delta:100*(fixed-lost)/group.length}
    }
    const reasons=[]
    if(slices.新版.delta<=0)reasons.push('新版无增益')
    for(const key of ['旧版','缺版本','已退役']){
      if(slices[key].lost)reasons.push(key+'新增失败 '+slices[key].lost+' 条')
    }
    if(rows.some(r=>r.retries))reasons.push('存在重试')
    return {name:names[i],training,model,slices,rows,pass:count(rows,r=>r.pass),
      decision:i===0?'修复网关':i===1?'保留作基线':reasons.length?'拦截，'+reasons.join('、'):'允许灰度'}
  })
  return {start,records,results}
}
if(typeof document==='undefined' && process.argv[1]?.endsWith('release.mjs')){
  console.log(JSON.stringify(experiment(),null,2))
}
