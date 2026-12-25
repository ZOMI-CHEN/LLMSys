const fs=require('node:fs'), vm=require('node:vm'), assert=require('node:assert/strict')
const context=vm.createContext({})
for(const file of ['inputs.js','model.js'])
  vm.runInContext(fs.readFileSync(__dirname+'/'+file,'utf8'),context)
const {cases,net}=vm.runInContext('DATA',context)
const close=(a,b)=>assert(Math.abs(a-b)<1e-7*Math.max(1,b),a+' vs '+b)
for(const [args,expected] of cases){
  const v=context.decode(...args)
  if(!expected){ assert.equal(v,null);continue }
  const {size,spill,read,cold,work,dma,t}=v
  ;[size,spill,read,cold,work,dma,t].forEach((x,i)=>close(x,expected[i]))
}
for(const {links,flows,total} of Object.values(net)){
  close(total,flows.reduce((s,f)=>s+f[2],0))
  for(const [a,b,c,f,r] of links)assert(Math.max(f,r)<=c && Math.min(f,r)>=0)
}
close(context.transfer(4096,55,1,32,512,.5,true)[2],4.096/1.125)
close(context.transfer(55000,55,1,1,128,2,false)[2],27.5)
for(const j of [0,1])for(const b of [1,8,32])for(const bw of [16,32,64,128]){
  const sim=(d,h)=>context.decode(j,131072,b,d,bw,h)
  const a=sim(2,0),v=sim(4,0)
  if(v){
    assert(v.t<=a.t+1e-9)
    assert(sim(4,100).t<=v.t+1e-9)
    if(!j)close(sim(4,100).cold,v.cold)
  }
}
console.log('Verified Python / JS cases, capacity bounds, traffic and overlap.')
const {match,delay}=vm.runInContext('DATA',context)
for(const [args,y] of match)close(context.limits(...args).peak,y)
for(const [args,y] of delay)close(context.latency(...args),y)
for(const bw of [16,32,64,128]){
  const get=mode=>context.decode(1,131072,8,mode,bw,0)
  const b=get(5)
  close(b.cold,400*2**20)
  close(b.dma,.002+b.cold/12/Math.min(55,bw)/1e6)
  close(b.work,get(2).work)
  assert(get(3).t<=b.t && b.t<=get(2).t)
  console.log(bw,'GB/s · A / B / C / prefetch',...[2,5,3,4].map(m=>get(m).t.toFixed(3)))
}
console.log('Verified',match.length,'bandwidth and',delay.length,'latency cases.')
// Reconstruct both directions of each link from the same routes used for highlighting.
for(const {links,flows,routes} of Object.values(net)){
  const totals=new Map()
  for(const [i,[a,b,r]] of flows.entries()){
    const path=routes[i]
    assert.equal(path[0],a)
    assert.equal(path.at(-1),b)
    assert.equal(new Set(path).size,path.length)
    for(let j=1;j<path.length;j++){
      const key=path[j-1]+'/'+path[j]
      totals.set(key,(totals.get(key)||0)+r)
    }
  }
  for(const [a,b,,f,r] of links){
    for(const [key,v] of [[a+'/'+b,f],[b+'/'+a,r]]){
      assert(Math.abs((totals.get(key)||0)-v)<0.0001)
      totals.delete(key)
    }
  }
  assert.equal(totals.size,0)
}
// Max-min progressive filling starts at the most congested directed edge.
// For equal-size flows only, this also gives the serialization lower bound.
for (const v of Object.values(net)) {
  const r=context.roundMetrics(v,64*2**20)
  assert(r.count>0 && r.capacity>0 && r.min>0)
  close(r.ms,64*2**20/(r.min*1e6))
  close(context.roundMetrics(v,0).ms,0)
}
for(const [k,count] of [[1,7],[3,16]]){
  const r=context.roundMetrics(net['8/'+k+'/3'],64*2**20)
  close(r.total,440)
  close(r.min,55/count)
  close(r.ms,count*64*2**20/55e6)
  assert.equal(r.count,count)
}
close(context.limits(512,1,1,96,128,160).peak,64)
close(context.limits(512,1,2,96,128,160).peak,96)
close(context.limits(512,1,2,96,128,48).peak,48)
for(const n of [2,4,8,16])for(let k=0;k<6;k++){
  const scenario=w=>net[n+'/'+k+'/'+w]
  const ingress=scenario(8), duplex=scenario(9)
  close(ingress.total,55)
  close(duplex.total,k===2?87:110) // Cross-socket inbound traffic shares 32 GB/s.
  close(scenario(10).total,55)
  close(scenario(11).total,55)
  assert.equal(ingress.routes[0][0],'D')
  assert.equal(duplex.routes[2].at(-1),'N')
  assert(duplex.routes[0].includes(String(n-1))===false)
}
console.log('Verified all routes, mixed flows and directional loads.')

// Sweep every selectable decode state, including infeasible capacity and no remote reads.
const {models,param}=vm.runInContext('DATA',context)
let tested=0, infeasible=0
for (const [j,m] of models.entries()) {
  for(let s=1024;s<=m.limit;s*=2) for(let b=1;b<=32;b++)
    for(let d=0;d<6;d++) for(const bw of [16,32,64,128])
      for(const h of j?[0,25,50,75,80,90,100]:[0]){
        tested++
        const v=context.decode(j,s,b,d,bw,h)
        const pin=b*(m.fixed+s*m.index), spill=Math.max(0,pin+b*s*m.main-param.hbm)
        if(pin>param.hbm || spill>param.remote[d]*2**30){
          assert.equal(v,null)
          infeasible++
          continue
        }
        assert(v && [v.size,v.spill,v.read,v.cold,v.dma,v.work,v.t].every(x=>Number.isFinite(x)&&x>=0))
        assert(v.cold<=Math.min(v.spill,v.read) && v.t>=param.compute-1e-8)
        // Each staged byte incurs one HBM write and one consumer read.
        const g=m.groups
        const resident=v.read-v.cold+b*(m.fixed+m.main+m.index)
        const hbm=resident+(d===3?0:2*v.cold)
        close(g*v.work,param.compute+hbm/(param.local*1e6))
        const rates=[[],[param.h2d],[bw,param.h2d],[bw],[bw,param.h2d],[Math.min(bw,param.h2d)]][d]
        const copies=v.cold?rates.length:0
        const dataTime=rates.reduce((ms,r)=>ms+v.cold/(r*1e6),0)
        close(g*v.dma,dataTime+g*copies*param.startup)
        const serial=g*(v.dma+v.work)
        const overlap=d===4?(g-1)*Math.min(v.dma,v.work):0
        close(v.t,serial-overlap)
        for(const [start,ready,compute,end] of v.trace)
          assert(start>=0 && start<=ready && ready<=compute && compute<=end)
        close(v.t,v.trace.at(-1)[3])
      }
}
console.log('Checked',tested,'decode states, including',infeasible,'over capacity.')
