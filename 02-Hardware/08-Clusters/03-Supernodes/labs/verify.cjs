// node verify.cjs, Node >= 18. Optional cross-check against LLMSys repo.
const s=require('./model.js'), assert=require('node:assert/strict')
const fs=require('node:fs'), path=require('node:path')
const root=path.resolve(__dirname,'../../../..')
const cfg=path.join(root,'configs/llmsys-500b-a40.yaml')
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-8,[a,b].join(' != '))
if(fs.existsSync(cfg)){
  const c=JSON.parse(fs.readFileSync(cfg,'utf8'))
  assert.deepEqual([s.d,s.k,s.L,s.E,s.X],[c.hidden_size,c.ffn.top_k,c.layers,c.ffn.routed_experts,3*c.hidden_size*c.ffn.expert_intermediate_size])
  console.log(c.name,c.model_spec_version)
}else console.log('Standalone run, repository config unavailable.')
// Independent endpoint accounting for the two switch designs.
assert.equal(9*2*72,72*18)
assert.equal(48*7*16,7*16*48)
assert.equal(16*28*7,8*392)
assert.equal(16*4*32,8*2*128)
assert.equal(48*256*s.X*2,985694994432)
assert.equal(2*(48*576+12*128)*1048576/2**30,57)
for(const ep of [32,64,128])for(const place of ['near','random'])for(const b of s.batches){
  const o={ep,place,b},t=s.trace(o)
  assert.equal(new Set(t.order).size,256)
  for(const a of t.matrix)assert.equal(a.reduce((p,x)=>p+x,0),16*b)
  let previous=Infinity
  for(const D of s.domains){
    const r=s.map({...o,D},t)
    assert.equal(r.totals.reduce((p,x)=>p+x),2*128*b*16*6144*2)
    assert(r.totals[2]<=previous)
    if(D>=ep)assert.equal(r.totals[2],0)
    if(D===8&&place==='near')assert.equal(r.totals[2],128*b*16*6144*2)
    previous=r.totals[2]
    if(b===16&&ep===128)console.log(place,D,r.totals.map(x=>x/2**20),r.ms)
  }
}
assert.deepEqual(s.map().peaks,[294912,2002944,1560576])
close(s.map().ms,.16087552)
const run=o=>s.scale({...s.scaling,...o})
for(const D of s.sizes){
  const r=run({D})
  console.log(D,'TPOT',r.ms,'tokens/s',r.rate,'Goodput',r.good)
  const m=Math.min(D,256)
  const q=s.demand({...s.scaling,D})
  close(q.peak[1],(m-1)/16)
  close(q.peak[2],(256-m)/16)
  close(q.leaf,8*(m-8)/16)
  close(q.cut,D===512?0:D*D/64)
  for(const layout of ['packed','striped'])for(const stages of [1,2])
    for(const hot of [0,.05,.2])for(const b of [1,16,64])for(const cut of [.125,.5,1]){
      const o={layout,stages,hot,b,D,cut},a=run(o)
      assert(a.ms>0&&Number.isFinite(a.rate))
      close(a.rate*a.ms,b*512000)
      assert.equal(a.good,a.ms<=25?a.rate:0)
      assert(run({...o,up:800}).ms<=a.ms+1e-9)
      for(const fault of ['switch','link'])assert(run({...o,fault}).ms>=a.ms-1e-9)
    }
}
close(run({}).ms,22.6282418176)
close(run({D:512}).ms,run({D:256}).ms)
close(run({layout:'striped',D:512}).outside,0)
assert(run({layout:'striped',D:256}).outside>0)
assert.equal(run({slo:23,fault:'switch'}).good,0)
assert(run({slo:23}).good>0)
close(run({layout:'striped',D:512}).ms,22.6754277376)
console.log('OK')
