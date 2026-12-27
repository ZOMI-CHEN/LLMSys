// Run with Node.js 18+. All files belong to an isolated temporary test directory.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const os = require('node:os')
const path = require('node:path')
const {createHash} = require('node:crypto')
const S=require('./model.js')
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-7, x+' != '+y)
const a=S.inputDefaults, b=S.saveDefaults
for(let kind=0;kind<4;kind++)for(let scale=0;scale<S.nodes.length;scale++)
for(let loader of [0,1])for(let local of [0,25,100])for(let region of [0,60,100]){
  const p={...a,kind,scale,loader,local,region}, r=S.feed(p)
  // Independent recursion over readers, including both cache tiers.
  let ok=1
  for(let i=0;i<r.n;i++)ok*=1-(100-local)*(100-region)*p.tail/1e7
  close(1-ok,r.prob)
  close(r.wait,r.floor-50+40*(1-ok))
  close(r.actual*r.step,r.remote*50)
  assert.ok(r.busy>0 && r.busy<=1 && r.actual<=p.bandwidth+1e-8)
  close(S.feed({...p,depth:2}).step,r.floor)
  if(local===100 || region===100) close(r.p99,r.floor)
}
for(const o of [{scale:0},{},{local:0,region:0},{loader:1},{depth:2}]){
 const {n,prob,wait,step,p99,remote}=S.feed({...a,...o})
 console.log({n,prob,wait,step,p99,remote})
}
close(S.feed(a).remote,491.52)
close(S.feed({...a,loader:1}).delivery,4915.2)
close(S.feed({...a,kind:2}).floor,120)
close(S.feed({...a,local:0,region:0}).floor,102.4)
close(81*480*832*3,97044480)
close(21*60*104*16*2,4193280)
for(const model of [0,1])for(const scope of [0,1,2]){
  const p={...b,model,scope}, D=S.size(p)
  console.log('GB',S.models[model].name,scope,[D/14*16,D,D/14*16/128,D/128].map(n=>n.toFixed(4)))
  for(const write of [5,100,400])for(const period of [1,10,60])for(const mode of [0,1,2]){
    const r=S.save({...p,write,period},mode)
    assert.ok(r.efficiency>0 && r.efficiency<1)
    // Independently walk releases, remote commits and first-failure survival.
    let wall=0,progress=0,expected=0
    for(let k=1;wall<35*p.mtbf*3600;k++){
      wall+=r.I-progress+r.stage+r.write+1
      progress=Math.min(r.I,r.rate*(1+r.write))
      expected+=r.I*Math.exp(-wall/(p.mtbf*3600))
    }
    close(expected/(p.mtbf*3600+r.restore),r.efficiency)
  }
}
close(S.save(b,0).efficiency,.8695909990077183)
close(S.save(b).efficiency,.923470297374)
close(S.save({...b,isolated:1}).efficiency,.9586935117)
close(S.save({...b,protect:100}).write,87.5)
for(const pool of [100,140,500])for(const demand of [10,60,90])
for(const protect of [0,50,100])for(const write of [5,100,400]){
 const r=S.save({...b,pool,demand,protect,write},2)
 assert.ok(r.input+r.bw<=pool && r.input>=demand*protect/100)
 close(r.bw*r.write,r.D)
 close(r.next,(r.drain-r.pause)*r.rate)
}
close(S.save({...b,dram:4000},2).stage,14.5)
close(S.save({...b,write:10},2).pause,101)
S.save(b).failures.forEach(([,value],i)=>close(value,[600,600+70/3,600+142/3,142/3][i]))
console.table([0,1,2].map(m=>S.save(b,m)).map(({stage,write,restore,cycle,efficiency})=>({stage,write,restore,cycle,efficiency})))

// Tiny file-backed checkpoint. Rename simulates publication, not power-loss durability.
const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'llmsys74-'))
const hash=x=>createHash('sha256').update(x).digest('hex')
const initial={step:0,cursor:0,rng:74,rows:Array.from({length:16},(_,i)=>[i,0,0])}
function update({step,cursor,rng,rows}){
  const sample=cursor*3%17
  rng=(1664525*rng+1013904223)>>>0
  return {step:step+1,cursor:cursor+1,rng,rows:rows.map(([w,m,v])=>{
    const g=sample-w+rng/2**32
    m=0.9*m+0.1*g; v=0.999*v+0.001*g*g
    return [w-0.01*m/(Math.sqrt(v)+1e-8),m,v]
  })}
}
function stage({rows,...meta}){
  const dir=path.join(tmp,String(meta.step))
  fs.mkdirSync(dir)
  const parts=[]
  for(let lo=0;lo<16;lo+=2){
    const data=JSON.stringify(rows.slice(lo,lo+2))
    fs.writeFileSync(path.join(dir,String(lo)),data)
    parts.push({lo,hi:lo+2,digest:hash(data)})
  }
  fs.writeFileSync(path.join(dir,'pending'),JSON.stringify({...meta,parts}))
  return dir
}
const publish=dir=>fs.renameSync(path.join(dir,'pending'),path.join(dir,'manifest'))
function recover(){
  for(const step of fs.readdirSync(tmp).sort((x,y)=>y-x)){
    const dir=path.join(tmp,step),file=path.join(dir,'manifest')
    if(!fs.existsSync(file))continue
    const {parts,...meta}=JSON.parse(fs.readFileSync(file))
    const rows=[]
    for(let rank=0;rank<4;rank++){
      const dst=4*rank
      for(const {lo,hi,digest} of parts){
        const l=Math.max(lo,dst),h=Math.min(hi,dst+4)
        if(l>=h)continue
        const f=path.join(dir,String(lo))
        if(!fs.existsSync(f))continue
        const data=fs.readFileSync(f)
        if(hash(data)===digest && l===rows.length)rows.push(...JSON.parse(data).slice(l-lo,h-lo))
      }
    }
    if(rows.length===16 && meta.step===+step)return {...meta,rows}
  }
  throw Error('No complete checkpoint')
}
try{
  const one=update(initial),two=update(one)
  publish(stage(one))
  const dir=stage(two)
  assert.deepEqual(recover(),one)
  publish(dir)
  assert.deepEqual(recover(),two)
  assert.deepEqual(update(recover()),update(two))
  fs.writeFileSync(path.join(dir,'8'),'[]')
  assert.deepEqual(recover(),one)
  fs.unlinkSync(path.join(dir,'8'))
  assert.deepEqual(update(recover()),two)
  console.log('PASS: staged / published / corrupt / missing, 8 → 4, same next update')
}finally{fs.rmSync(tmp,{recursive:true,force:true})}

// Cross-check the article's state and storage budgets.
for (const [budget,peak,average,burst] of [[50,13.46875,7/6,70/3],[500,67.5,35/3,700/3]]){
  close(Math.max(14*budget/128+8,16*budget/128+5,16*budget/128+2),peak)
  close(14*budget/600,average)
  close(14*budget/30,burst)
}
close((4096*9+12)*200*60/1e6,442.512)
for(const [mode,optimum] of [[0,23],[1,15]]){
  const sweep=Array.from({length:60},(_,i)=>S.save({...b,period:i+1},mode).efficiency)
  assert.equal(sweep.indexOf(Math.max(...sweep))+1,optimum)
}
console.log('PASS: state peaks, trajectory backlog, write budgets and optimal intervals')
const ids=4096*4, logprobs=4096*4, mask=4096
close(ids+logprobs+mask+8+4,36876)
close(ids+36876,53260)
close(logprobs+mask+8,20488)
close(S.feed({...a,scale:0}).wait,1.5071044552065231)
close(S.feed({...a,loader:1}).step,74.1963125083485)
close(S.save({...b,protect:100}).cycle,607)
close(S.save({...b,isolated:1}).cycle,607)
console.log('PASS: selective reads, cluster scaling and bandwidth isolation')

// Independent byte accounting and tail boundaries used in the chapter.
for (const region of [0,60,100]) for (const local of [0,25,100]) {
  const r=S.feed({...a,region,local})
  close(r.regionalHits+r.remote,r.regional)
  close(r.regionalHits,r.regional*region/100)
  close(r.p99,r.floor+r.tailP99)
}
close(S.feed(a).regionalHits,737.28)
close(S.feed(a).regional,1228.8)
close(S.feed(a).tailP99,40)
close(S.feed(a).p99,90)
close(S.feed({...a,depth:2}).p99,50)
close(S.feed({...a,tail:0}).p99,50)
close(32*4*8,1024)
close(1024/(4*8)*64,2048)
close(16*64/50,20.48)
close(16*64/50*.75,15.36)
close(16*192/50,61.44)
close((36876+4193280)*1000/1e9,4.230156)
close((36876+1000000)*1000/1e9,1.036876)
close(512/4*50*2,12800)
close(S.size(b)*2,14000)
console.log('PASS: regional egress, Step P99, input readers, multimodal traffic and replica bytes')
