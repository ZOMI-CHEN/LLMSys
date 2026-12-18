// Run with node check.js. Reference LRU uses distinct keys since the last use.
const assert=require('node:assert/strict')
const {cache,expert,video,ports,dies}=require('./model')
for(const [k,g] of [1,2,4,8,16].entries()){
  const trace=[]
  for(let t=0;t<512;t++){
    const row=Math.floor(t/(32*g))*g+t%g,col=Math.floor(t/g)%32
    trace.push(row,16+col)
  }
  const distances=trace.map((key,i)=>{
    const prev=i?trace.lastIndexOf(key,i-1):-1
    return prev<0?Infinity:new Set(trace.slice(prev+1,i)).size
  })
  for(let c=1;c<=48;c++){
    const a=cache(g,c)
    assert.deepEqual(a.miss,[0,1].map(side=>distances.filter((d,i)=>i%2===side&&d>=c).length))
    assert.equal(new Set(a.order).size,512)
    if(c===8)assert.equal(a.mib,[8.25,4.25,2.25,9,8.5][k])
  }
}
for(let t=0;t<=128;t++)for(const m of [32,64,128]){
  const a=expert(m,t)
  assert.equal(a.rows.reduce((a,b)=>a+b),512)
  assert(a.fill<=1&&a.cta>=68)
}
assert.equal(expert(128,32).cta,85)
assert.equal(video(4,128).total,16)
assert.equal(video(16,128).total,64)
assert.equal(ports(8,.5).eta,2/9)
assert.equal(dies(.5,.5,.4).eta,.8)
assert.equal(dies(.8,.1,.4).eta,.625)
for(let i=0;i<=100;i++){
  for(const n of [2,4,8,16]){
    const a=ports(n,i/100)
    assert(Math.abs(n*a.eta*a.peak-1)<1e-12)
  }
  for(let p=50;p<=100;p++)for(let z=5;z<=100;z+=5){
    const a=dies(p/100,i/100,z/100)
    assert(Math.abs(Math.max(a.eta*i/z,a.eta*p/50)-1)<1e-12)
  }
}
assert.equal(512*32/1024,16)
assert.equal(3e12*400e-9/128,9375)
assert.equal(5120*5.2/8,3328)
const {bandwidth}=require('./model')
assert.equal(bandwidth(9375,400,128).limit,3000)
assert.equal(bandwidth(9375,400,128).knee,10400)
assert.equal(bandwidth(32000,400,64).limit,3328)
const {dispatch,placement}=require('./model')
for(let n=1;n<=12;n++){
  const a=dispatch(n,1)
  assert.equal(a.network+a.local,144)
  assert.equal(a.fanout.reduce((x,y)=>x+y),12)
  assert.equal(a.local,a.fanout.reduce((total,g)=>total+12*(g-1),0))
}
assert.equal(dispatch(3,1).network,36)
for(const [m,total] of [['全局',6],['对齐窗口',0],['错位窗口',2]]){
  const a=placement(m,4,128)
  assert.equal(a.received,total)
  assert.equal(a.cells.filter(Boolean).length,a.links)
}

const {projection,multicast,tensor,training,inference,routing}=require('./systems')
for(const [m,cta,i] of [[1,32,1],[32,32,31.51],[2048,512,1024]]){
  const a=projection(m)
  assert.equal(a.cta,cta)
  assert.equal(+a.intensity.toFixed(2),i)
}
for(const m of [1,32,128,129,2048]){
  for(const r of [1,2,4])for(const c of [1,2,4]){
    const a=multicast(m,r,c)
    const blocks=new Set()
    for(let i=0;i<Math.ceil(m/128);i++)for(let j=0;j<32;j++){
      blocks.add('A'+i+':'+Math.floor(j/c))
      blocks.add('B'+j+':'+Math.floor(i/r))
    }
    assert.equal(a.source,blocks.size*16)
    assert(a.source<=a.target)
    assert.equal(a.target,projection(m).cta*32)
  }
}
assert.equal(multicast(2048,2,2).first,64)
for(const [op,mib] of [['AllReduce',28],['AllGather',14],['ReduceScatter',14]]){
  assert.equal(tensor(2048,8,100,op).bytes,mib*2**20)
  assert.equal(tensor(2048,1,100,op).us,0)
}
const ar=(bw,o)=>training(8,16,2,3125,bw,o,0)
const close=(a,b)=>assert(Math.abs(a-b)<1e-7)
assert.equal(ar(100,100).gb,23.4375)
close(ar(100,0).tail,234.375+.08)
close(ar(100,100).tail,234.375/4+.02)
close(ar(50,100).tail,288.75+.08)
for(const p of [1,2,8,16,64])for(const cap of [25,3125,12500]){
  const run=o=>training(8,p,2,cap,200,o,50)
  assert(run(100).ms<=run(0).ms+1e-6)
  if(p===1)assert.equal(run(100).eff,1)
}
assert.equal(inference(1,8192,2,0,100).kv,2**30)
close(inference(1,131072,2,0,100).handoff,171.79869184)
assert.equal(inference(64,8192,2,100,100).transfer,0)
assert.equal(inference(64,8192,2,0,0).handoff,0)
assert.equal(48*(64*128*128*4+12288*4*2)/2**20,196.5)
assert.equal(8192*2*(48*576+12*128)/2**20,456)
for(const k of [1,4,16])for(const l of ['连续','轮转'])for(const hot of [0,50,100]){
  const route=mode=>routing(k,l,hot,4,mode)
  const a=route('按域聚合'),d=route('逐分支')
  const sum=x=>x.reduce((n,v)=>n+v,0)
  assert.equal(sum(a.tx),sum(a.rx))
  assert.equal(sum(a.load),400*k)
  assert(a.flow.every((x,i)=>x<=d.flow[i]&&(i%5!==0||x===0)))
}
assert.equal(9*3*18*4,1944)
assert.equal(36*54,18*108)
console.log('All seven groups passed')
