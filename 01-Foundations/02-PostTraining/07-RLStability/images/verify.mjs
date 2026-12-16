// Run from any directory with node verify.mjs. No dependencies.
import {branch} from './branch.mjs'
import assert from 'node:assert/strict'
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-8,[x,y].join(' vs '))
for(const k of [1,2,4,8,16,32])for(let i=0;i<=100;i++)for(let gap=-2;gap<=4;gap++){
 const r=branch(.2+.03*i,k,gap)
 close(r.p.reduce((a,b)=>a+b),1)
 close(r.pass,1-(1-r.p[1])**k)
 assert(r.coverage>=1-1e-10 && r.coverage<=Math.min(k,4)+1e-10)
}
close(branch(1.1,8).pass,.6700806558481374)
const q=(p,g)=>1-p**g-(1-p)**g
for(const g of [4,8,16,32])for(let i=0;i<=100;i++){
 const p=i/100
 close(q(p,g),q(1-p,g))
 assert(q(p,g)<=q(.5,g))
}
for(const [p,count] of [[.33,8540],[.5,8257]])close(Math.round(8192/q(p,8)),count)
for(const [p,tokens] of [[.01,9968500],[.1,54673456],[.5,67106816]])close(Math.round(q(p,16)*2**26),tokens)
close(1-(.5**8+.8**8)/2,.914160795)
close(512/(128+512),.8)
for(const [l,k,b,size] of [[48,16,2,96],[48,16,1,48],[64,8,2,64],[0,0,0,0]]){
 const gib=2**26*l*k*b/2**30
 close(gib,size)
 console.log({l,k,b,gib,seconds:gib/16,minGiBps:gib/4})
}
