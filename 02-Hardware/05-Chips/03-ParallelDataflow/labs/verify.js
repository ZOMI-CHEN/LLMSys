// Run with node verify.js. The oracle enumerates events, not formula terms.
const assert = require('node:assert/strict')
const {branch, shape, wave, traffic, route} = require('./model')
const near = (a,b) => assert.ok(Math.abs(a-b)<1e-10, a+' != '+b)

for (const w of [4,8,16]) {
  for (const p of [0,.1,.5,.9,1]) {
    let cycles=0
    for (let mask=0;mask<2**w;mask++) {
      let prob=1
      for (let i=0;i<w;i++) prob*=mask&(1<<i)?p:1-p
      cycles+=prob*((mask!==0)+(mask!==2**w-1))
    }
    near(branch(w,p),1/cycles)
  }
}
for (let p=2;p<=8;p++) for (let q=2;q<=8;q++) for (let k=1;k<=16;k++) {
  const steps=Array(p*q).fill(0)
  for (let t=0;t<p+q+k-2;t++) {
    wave(p,q,k,t).forEach((index,i)=>{
      if (index>=0) assert.equal(index,steps[i]++)
    })
  }
  assert.ok(steps.every(v=>v===k))
}
assert.deepEqual(Array.from({length:7},(_,t)=>wave(3,3,3,t).filter(v=>v>=0).length),[1,3,6,7,6,3,1])
assert.equal(shape(129,256,128,128,128).cycles,1528)
assert.equal(shape(129,256,128,64,256).cycles,1338)

// For each resident group, collect distinct tile addresses. A C tile read
// is needed only if the tile has already been written by an earlier group.
function trace(m,n,k,{mode,a,b,size}) {
  const axes={OS:[0,1,2],WS:[2,1,0],IS:[0,2,1]}[mode]
  const [X,Y,Z]=axes.map(i=>[m,n,k][i])
  const written=new Set(), bytes=[0,0,0]
  let peak=0
  for(let x=0;x<X;x+=a) for(let y=0;y<Y;y+=b) {
    const seen=new Set()
    for(let z=0;z<Z;z++) {
      const live=new Set()
      let used=0
      for(let i=x;i<Math.min(x+a,X);i++) for(let j=y;j<Math.min(y+b,Y);j++) {
        const coords=[]
        axes.forEach((axis,t)=>coords[axis]=[i,j,z][t])
        const [r,c,h]=coords
        const tiles=['A'+r+','+h,'B'+h+','+c,'C'+r+','+c]
        tiles.forEach((addr,t)=>{
          if(!live.has(addr)) used+=t===2?4:2
          live.add(addr)
          if(seen.has(addr)) return
          seen.add(addr)
          bytes[t]+=t===2?(written.has(addr)?8:4):2
          if(t===2) written.add(addr)
        })
      }
      peak=Math.max(peak,used)
    }
  }
  assert.equal(peak,size)
  return bytes
}
for (const dims of [[32,32,32],[256,256,512],[1024,64,256],[64,1024,256],[96,160,224]]) {
  let prev=[Infinity,Infinity,Infinity]
  for (const S of [8,12,16,24,32,48,64,96,128,192,256,512]) {
    traffic(...dims,S).forEach((plan,i)=>{
      assert.ok(plan.size<=S && plan.total<=prev[i])
      assert.deepEqual(plan.parts,trace(...dims.map(x=>x/32),plan))
      prev[i]=plan.total
    })
  }
}
assert.deepEqual(traffic(256,256,512,64).map(p=>p.total),[1536,2048,2048])
assert.deepEqual(traffic(1024,64,256,64).map(p=>p.total),[960,800,1280])
for(const [hot,u] of [[0,.5],[50,.4],[100,1]]) {
  const s=route(512,256,16,hot,64)
  assert.equal(s.use,u)
  assert.equal(s.loads.reduce((x,y)=>x+y),8192)
  assert.ok(s.peak<=512)
}
console.log('PASS: masks, PE timelines, tile traces, tail rows')
const {masks,ports,supply}=require('./model')
for(const w of [4,8,16,32,64]){
  assert.equal(masks(w,false).cycles,2)
  assert.equal(masks(w,true).cycles,4)
}
assert.equal(supply(64,256),.8)
assert.equal(supply(128,256),1)
for(const [swap,parts,t] of [[false,[512,768,256],96],[true,[768,512,256],64]]){
  const plan=traffic(256,256,512,64,swap)[0]
  assert.deepEqual(plan.parts,parts)
  assert.equal(ports(plan,16,8),t)
  assert.equal(ports(plan,16,16),48)
}
console.log('PASS: permutation, steady supply and port bounds')
