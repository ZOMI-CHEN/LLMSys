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
close(context.limits(512,1,1,96,128,160).peak,64)
close(context.limits(512,1,2,96,128,160).peak,96)
close(context.limits(512,1,2,96,128,48).peak,48)
console.log('Verified all routes and directional loads.')
