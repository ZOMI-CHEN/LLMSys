// node labs/check.js
const assert=require('node:assert/strict')
const {traffic,signal,lineRate}=require('./model')
const close=(x,y)=>assert(Math.abs(x-y)<1e-8, x+' vs '+y)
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
close(traffic().time,881.82384)
close(traffic({hot:50}).peak/traffic().peak,4.5)
close(traffic({kind:1,p:4,n:4096}).serial,72*2**20/1e5)
close(traffic({kind:2,n:1}).bytes,57*1024)
close(traffic({kind:3,n:4096}).serial,41.94304)
console.error('PHY, BER, routing, TP and KV checks passed')
if(process.argv.includes('--csv')){
 console.log('snr_db,nrz_raw,nrz_eq,pam4_raw,pam4_eq')
 for(const snr of [8,12,16,20,24,28,32]){
  const counts=[0,1].flatMap(pam=>[0,1].map(i=>signal({pam,snr,ffe:i,ctle:i,dfe:i}).errors))
  console.log([snr,...counts].join(','))
 }
}
