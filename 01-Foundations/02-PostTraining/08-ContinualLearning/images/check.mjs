// Run with node check.mjs
import assert from 'node:assert/strict'
import {budget,route,evaluate,filter} from './model.mjs'
const near=(x,y)=>assert(Math.abs(x-y)<1e-8,[x,y].join(' ≠ '))
for(const total of [true,false])for(let r=0;r<=50;r++){
 const [n,o,t,d,m]=budget(100,r/100,total,false)
 near(n+o,t);near(o/t,r/100);near(total?t:n,100)
 near(d,t*.3);near(m,t*.24)
}
near(budget(100,.2,false,true)[3],37.81245696)
near(budget(100,.2,false,true)[4],29.505316608)
for(const k of [4,8,16])for(let i=5;i<=40;i++){
 const [x,y]=route(i/40,k);near(32*x+224*y,k*4096)
}
near(route(.5,16)[3],39.340422144)
near(filter(.2,.05,.9)[2],9/11)
near(evaluate(3,0).mean,5/3)
near(evaluate(5,0).acc,475/6)
near(evaluate(5,10).mean,2)
near(evaluate(5,10).worst,10)
assert.equal(evaluate(0,0).gain,null)
