// node labs/check.js
const assert=require('node:assert/strict')
const {traffic,signal,lineRate,budget,route}=require('./model')
const close=(x,y)=>assert(Math.abs(x-y)<1e-8, x+' vs '+y)
close(budget({count:32}).density,17*112*.9/8/5)
close(budget({grade:2,reach:2}).density,0)
close(lineRate(8,53.125,1,256/257*514/544),100)
close(lineRate(16,32,1,236/256),118)
close(lineRate(16,32,0,128/130),63.01538461538462)
for(const [params,count] of [[{},59],[{ffe:0,ctle:0,dfe:0},1975],[{relay:1},33],[{pam:0},0]]){
 const z=signal(params)
 assert.equal(z.errors,count)
 assert(z.eyes.flat().every(Number.isFinite))
}
for(const p of [4,8,16])for(const layout of [0,1])for(const hot of [0,25,50,75,100]){
 const z=traffic({p,layout,hot})
 for(const row of z.matrix)assert.equal(row.reduce((a,b)=>a+b),4096)
 close(z.remote,1-1/p)
 if(layout||hot===0)close(z.peak,4096*(1-1/p))
}
close(lineRate(4,106.25,1,16/17),100)
close(lineRate(16,64,1,1),256)
const first=signal().miss
const early=signal({sample:.5})
assert.equal(early.errors,184)
close(early.openings[1].height,.024098150364357807)
close(early.miss.phase,first.phase-.25)
for(const sample of [.25,.5,.75,23/24]){
 const point=signal({sample})
 close(point.nominal,sample)
 assert.deepEqual(point.bits,early.bits)
 assert.deepEqual(point.eyes[1],early.eyes[1])
}
close(signal().openings[1].height,.1298823553421808)
close(signal().openings[1].width,4/24)
assert(signal({ffe:0,ctle:0,dfe:0}).openings.every(o=>o.height===0&&o.width===0))
assert.equal(first.index,0)
close(first.phase,.8005063325219238)
assert(first.value < -2/3 && first.received===-1)
assert.equal(signal({pam:0}).miss,null)
for(const pam of [0,1])for(const relay of [0,1])for(const ffe of [0,1])
 for(const ctle of [0,1])for(const dfe of [0,1]){
  const z=signal({pam,relay,ffe,ctle,dfe})
  assert.equal(z.openings.length,pam?3:1)
  assert(z.openings.every(o=>o.width>=0&&o.width<1&&o.height>=0&&Number.isFinite(o.height)))
  assert.equal(z.eyes[0].length,202*24)
  if(z.miss)assert(z.miss.sent!==z.miss.received && z.miss.trace.length===25)
  if(!relay)assert.equal(Boolean(z.miss),Boolean(z.errors))
 }
const hot=traffic({hot:50}),rotated=traffic({hot:50,layout:1})
for(const [result,mb] of [[hot,27],[rotated,6]]){
 close(result.matrix[1][0]*result.vector,mb*2**20)
 close(result.rx[0],result.matrix.slice(1).reduce((sum,row)=>sum+row[0]*result.vector,0))
}
assert.deepEqual(hot.rx.map(b=>b/2**20),[189,21,21,21,21,21,21,21])
assert.deepEqual(hot.tx.map(b=>b/2**20),[21,45,45,45,45,45,45,45])
assert(rotated.tx.concat(rotated.rx).every(b=>b===42*2**20))
close(hot.offered,3.96461928)
close(rotated.total,901.80584)
for(const path of [1,2]){
 const tp=traffic({kind:1,n:4096,p:4,path})
 close(tp.serial,path===1?1198.08:754.97472)
 close(tp.time,tp.serial+6*(2+20.4/200))
}
close(traffic().time,881.80584)
close(traffic({hot:50}).peak/traffic().peak,4.5)
close(traffic({kind:1,p:4,n:4096}).serial,72*2**20/1e5)
close(traffic({kind:2,n:1}).bytes,57*1024)
close(traffic({kind:3,n:4096}).serial,41.94304)
const io=budget()
close(io.raw,224)
close(io.watts,8.96)
close(io.usedArea,3.12)
close(io.max,17)
close(budget({energy:3.15}).watts,5.6448)
close(budget({grade:2,reach:2}).max,0)
close(budget({grade:2}).max,8)
for(const grade of [0,1,2])for(const count of [1,16,32])for(const reach of [.25,1,3]){
 const z=budget({grade,count,reach})
 assert(z.accepted<=z.net+1e-9)
 if(z.max>0)assert(z.margin>=0&&z.max<=Math.min(...z.limits))
}
for(const path of [0,1,2,3]){
 const opts={path,kind:1,p:4,n:4096}
 const z=traffic(opts)
 close(z.path.segments.length,[1,4,4,2][path])
 close(z.time,[757.98072,1210.692,767.58672,761.09472][path])
 close(z.groupBytes,4*72*2**20)
 close(z.mJ,[12.83457024,50.20581888,51.875720591186436,25.66914048][path])
 close(traffic({...opts,weak:1}).bw,50)
 close(traffic({...opts,weak:2}).bw,50)
 close(traffic({...opts,energy:10}).mJ,2*z.mJ)
}
close(route({path:2,extra:2}).segments.length,6)
close(hot.groupBytes,rotated.groupBytes)
close(hot.groupBytes,672*2**20)
console.error('I/O, paths, energy, PHY, BER, routing, TP and KV checks passed')
if(process.argv.includes('--csv')){
 console.log('snr_db,nrz_raw,nrz_eq,pam4_raw,pam4_eq')
 for(const snr of [8,12,16,20,24,28,32]){
  const counts=[0,1].flatMap(pam=>[0,1].map(i=>signal({pam,snr,ffe:i,ctle:i,dfe:i}).errors))
  console.log([snr,...counts].join(','))
 }
}
