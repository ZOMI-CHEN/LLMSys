// Run locally with node verify.mjs
import assert from 'node:assert/strict'
import {replay,experts,filter,metrics} from './continual.mjs'
const near=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,[a,b].join(' vs '))
for(let i=0;i<=50;i++) for(const fixed of [true,false]) for(const exact of [true,false]){
  const r=replay(100,i,fixed,exact)
  near(r.fresh+r.old,r.total);near(r.old/r.total,i/100);near(fixed?r.total:r.fresh,100)
}
near(replay(100,20).dense,37.5);near(replay(100,40).moe,40)
near(replay(100,20,false,true).dense,37.81245696)
for(let n=0;n<=64;n+=16) for(let s=10;s<=80;s+=.5){
  const e=experts(n,s);near(e.hot*32+e.cold*(e.count-32),2**20)
  assert.ok(e.ratio>=1 && e.hot<=65536)
}
near(experts(0,40).ratio,3.2);near(experts(32,40).ratio,3.6)
near(filter(20,90,5).precision,900/11);assert.equal(filter(0,90,0).precision,null)
for(let t=0;t<6;t++){
  const r=metrics(t)
  if(t)assert.ok(r.forget>=0 && r.worst>=r.forget)
  console.log(t,r.acc,r.gain,r.forget,r.bwt)
}
near(metrics(3).forget,5/3);near(metrics(5).acc,475/6);near(metrics(5,5).forget,1)
import {train} from './continual.mjs'
for(const p of [0,.2,.4,.5]) for(const isolated of [0,1]){
  train(p,isolated,.2,50).forEach(({x,old},i)=>{
    near(x,isolated?1-(1-.2*(1-p))**i:(1-p)*(1-.8**i))
    near(old,isolated?0:x*x/2)
  })
}
const end=train(.2,false,.2,200).at(-1)
near(end.x,.8);near(end.old,.32);near(end.fresh,.02)
const step10=train(.2,false,.2,10).at(-1)
near(step10.x,.71410065408);near(step10.old,.2549698720787419)
for(const [fixed,total,fresh] of [[true,100,95],[false,100/.95,100]]){
  const r=replay(100,5,fixed)
  near(r.total,total);near(r.fresh,fresh)
}
// One thousand paired requests per slice. All candidates pass the shared gates.
for(const [gain,lost,fixed,missing,hours,pass] of [
  [2.4,2,2,0,12,true],[3.5,10,10,0,108,false],[4.2,4,1,3,120,false]
]){
  const delta=(fixed-lost)/10, regression=lost/10
  assert.equal(gain>=2 && delta>=-.5 && regression<=.5 && missing===0 && hours<=130,pass)
}

import {experiment} from './release.mjs'
const audit=experiment()
const [dropped,online,newOnly,mixed]=audit.results
assert.deepEqual(experiment(),audit)
assert.deepEqual(audit.results.map(r=>r.pass),[8,12,16,20])
for(const r of audit.results){
  assert.equal(r.rows.length,20)
  assert.equal(new Set(r.rows.map(x=>x.id)).size,20)
  assert.ok(r.rows.every(x=>x.retries===0 && !['A','B'].includes(x.device)))
  assert.ok(r.rows.filter(x=>x.retired || !x.version).every(x=>x.pass && !x.calls))
}
assert.deepEqual(dropped.model,online.model)
assert.equal(online.rows[1].rule,'毫秒')
assert.equal(online.rows[1].action,'秒')
assert.deepEqual(newOnly.rows[0].args,[1700000000000,1700003600000])
assert.deepEqual(newOnly.rows[0].returned,[])
assert.deepEqual(mixed.rows[0].returned,['B','C'])
assert.deepEqual(mixed.rows[2].returned,['C','D'])
assert.equal(newOnly.slices.旧版.lost,4)
assert.equal(mixed.slices.旧版.lost,0)
assert.ok(newOnly.decision.startsWith('拦截'))
assert.equal(mixed.decision,'允许灰度')
for(const r of [newOnly,mixed]){
  assert.equal(r.slices.新版.delta,100)
  assert.equal(r.training.supervised,24)
  assert.equal(r.training.forward,96)
}
assert.equal(mixed.training.old,6)
