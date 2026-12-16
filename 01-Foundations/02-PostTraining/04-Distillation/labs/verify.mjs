import assert from 'node:assert/strict'
import {soft,kl,cost,budget,drift} from './model.mjs'
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-7)
for(const t of [.5,1,2,8]){
 const p=soft([4,3,0],t), z=[3,1,0],q=soft(z,t)
 const loss=h=>t*t*kl(p,soft([3,1,h],t))
 close((loss(1e-5)-loss(-1e-5))/2e-5,t*(q[2]-p[2]))
 close(kl(p,q),p.reduce((s,x,i)=>s-x*Math.log(q[i])+x*Math.log(x),0))
 console.log(t,p,q,kl(p,q),kl(q,p))
}
assert.deepEqual(cost(128000,64,1e9),[256e12,384e9,4e9])
for(const n of [0,1,64,256])close(drift(.02,.1,n)[1],(1-.88**n)/6)
console.log(drift(.02,.1,64),budget(2,1,10,1))
for(let n=1;n<=16;n++)close(((1-1/32)**(32/n))**n,(1-1/32)**32)
console.log((1-1/32)**32)
close(drift(.02,.1,64)[2],.1449713504319183)
close(drift(.02,0,1)[2],0)
assert.equal(cost(128000,64,1e9).slice(1).reduce((x,y)=>x+y),388e9)
