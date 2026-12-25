// From this directory: node verify.cjs (no packages or network required).
const assert=require('node:assert/strict')
const {traffic,dense,video,link,handoff}=require('./model.js')
const read=name=>JSON.parse(require('node:fs').readFileSync(__dirname+'/../../../../configs/llmsys-'+name+'.yaml'))
const d=read('50b'),e=read('500b-a40'),v=read('video')
assert.deepEqual([d.hidden_size,d.layers,d.ffn.intermediate_size,d.attention.gated_gqa.kv_heads,d.attention.gated_gqa.head_dim],[6144,64,30720,4,256])
assert.deepEqual([e.hidden_size,e.layers,e.ffn.top_k,e.ffn.routed_experts],[6144,48,16,256])
assert.deepEqual([v.dit.layers,v.dit.hidden_size,v.vae.temporal_compression,...v.vae.spatial_compression],[40,6144,4,8,8])
const MB=2**20,base={mode:'EP',p:4,n:64,b:2,group:2,k:16,route:0}
const a=traffic(base),hot=traffic({...base,route:1})
assert(a.m.flat().every(x=>x===3*MB))
assert.deepEqual([a.cross,a.cut,a.wire,hot.cut,hot.cross],[24*MB,12*MB,36*MB,15495168,19918848])
for(const p of [2,4,8])for(const k of [1,2,4,8,16])for(const group of [1,2,4,8])
for(const stripe of [0,1])for(const route of [0,1,2]){
  const r=traffic({...base,p,k,group,stripe,route,n:17})
  assert.equal(new Set(r.token).size,k)
  assert(r.m.every(row=>row.reduce((x,y)=>x+y)===17*k*12288))
  if(route===2)assert.equal(r.cross,0)
}
for(const [mode,bytes] of Object.entries({TP:72*MB,PP:48*MB,CP:12*MB,DP:50416609280*3})){
  assert.equal(traffic({...base,mode,n:4096}).peak,bytes)
}
const job={batch:1,n:4096,p:4,b:2,step:1}
const z=dense(job)
assert.deepEqual([z.live,z.kv,z.fixed,z.send],[452.5*MB+65536,256*MB,196.5*MB,9*1024*MB+2.25*MB])
assert.equal(dense({...job,b:1}).kv+z.fixed,324.5*MB)
const clip={frames:120,width:1280,patch:2,steps:30,axis:0,mask:0}
assert.equal(video(clip).total,108000*3*24576*1200)
assert.equal(video({...clip,mask:1}).total,6*3600*24576*1200)
// Independent token-by-token mask on 4 x 5 x 8; do not reuse plane aggregation.
for(const axis of [0,1,2])for(const mask of [0,1,2]){
  const ref=Array.from({length:4},()=>[0,0,0,0]),tokens=[]
  for(let t=0;t<4;t++)for(let y=0;y<5;y++)for(let x=0;x<8;x++)tokens.push([t,y,x][axis])
  const rank=x=>Math.floor(x*4/[4,5,8][axis])
  for(const s of tokens){
    const dst=new Set(tokens.filter(q=>!mask||Math.abs(q-s)<=2-mask).map(rank))
    dst.delete(rank(s))
    for(const j of dst)ref[rank(s)][j]+=24576
  }
  assert.deepEqual(video({...clip,width:128,frames:16,axis,mask}).m,ref)
}

// Independent counts from the frozen layer pattern, with replicated residuals.
const pattern=d.attention.pattern
const counts=pattern.map(kind=>d.layers/pattern.length)
const gdn=counts.reduce((acc,n,i)=>acc+(pattern[i]==='gdn'?n:0),0)
const gqa=d.layers-gdn
assert.deepEqual([gdn,gqa],[48,16])
for(const p of [2,4,8]){
  const {key_heads,value_heads}=d.attention.gdn
  assert.equal(key_heads%p+value_heads%p+d.attention.gated_gqa.query_heads%p,0)
  for(const replica of [0,1]){
    const r=dense({...job,p,replica})
    assert.equal(r.reductions,d.layers+gqa+(replica?0:gdn))
    assert.equal(r.send,r.reductions*2*(p-1)/p*4097*d.hidden_size*2)
  }
}
const tokens=4096*d.hidden_size
assert.equal(tokens/32,0.75*MB)
for(const b of [2,1,.5]){
  const r=traffic({...base,mode:'TP',n:4096,b})
  assert.deepEqual([r.peak,r.wire,r.cut],[36*b,144*b,36*b].map(x=>x*MB))
}
assert.equal(traffic({...base,n:1,split:true}).wire*2*e.layers/base.p,18*MB)
assert.equal(traffic({...base,n:1}).wire/base.p,144*1024)
for(const route of [0,1,2]){
  const one=traffic({...base,route,n:256})
  const tail=traffic({...base,route,n:1})
  const large=traffic({...base,route,n:1048577})
  large.m.forEach((row,i)=>row.forEach((cell,j)=>assert.equal(cell,4096*one.m[i][j]+tail.m[i][j])))
}
assert.deepEqual([hot.cuts[0][1],hot.cuts[1][0],hot.rx[0]],[4423680,15495168,19783680])
const fixed=(v,digits=2)=>Number(v.toFixed(digits))
assert.equal(fixed(link(hot.cut,hot.peak,100,400,5).transfer),154.95)
assert.equal(fixed(link(hot.cut,hot.peak,100,100,5).transfer),197.84)
assert.equal(link(0,0,100,400,5).time,0)
assert.equal(link(65536,0,100,400,5).time,5.65536)
const payload=z.kv+z.fixed
assert.equal(fixed(payload/5e6),94.9)
for(const [rate,ms] of [[400,11.16],[800,5.58],[1600,2.79]]){
  const h=handoff(payload,rate,85,5)
  assert.equal(fixed(h.ms),ms)
  assert.equal(fixed(h.required,1),893.1)
  assert.equal(fixed(link(payload,payload/4,h.bw,400,0,80).time/1000),Math.max(ms,5.93))
}
const {distribution,reduction,stateTransfer}=require('./model.js'),spec=require('./spec.js')
assert.deepEqual([spec.H,spec.M,spec.k,spec.experts,spec.gqa,spec.gdn,spec.layers,spec.shape],[d.hidden_size,d.ffn.intermediate_size,e.ffn.top_k,e.ffn.routed_experts,16,48,64,[30,45,80]])
const sample={batch:1,n:spec.N,p:spec.p,b:2,bw:spec.bw,alpha:spec.alpha}
const pre=reduction({...sample,budget:40}),dec=reduction({...sample,budget:1,decode:true})
assert.deepEqual([pre.size,pre.volume,pre.count,pre.us.toFixed(2),pre.stage.toFixed(3)],[48*MB,72*MB,128,'310.99','39.807'])
assert.deepEqual([dec.size,dec.volume,dec.window,dec.required,dec.stage.toFixed(3)],[12288,18432,7.8125,Infinity,'1.161'])
assert.equal(reduction({...sample,decode:true,budget:1,alpha:5}).required,6.5536)
assert.equal(reduction({...sample,budget:40,replica:true}).count,80)
for(const clip of [0,1])for(const variant of [0,1])for(const stripe of [0,1]){
  const x=distribution({clip,variant,stripe,up:100,out:200,alpha:0})
  assert.equal(x.total,x.rx.reduce((a,b)=>a+b))
  assert.equal(x.total,clip?(variant?6:90)*3600*24576:36*MB)
  assert.equal(x.peak,clip?(variant?2:24)*3600*24576:variant?1963*12288:9*MB)
  assert(x.m.every((row,i)=>!row[i]))
  if(!clip)assert(x.tx.every(x=>x%12288===0&&x<=64*16*12288))
  assert(x.time>=x.peak/1e5 && x.time>=x.cut/2e5)
}
// Independent checks for the printed examples, including asymmetric MoE transfers.
const gibibyte=2**30
assert.equal(spec.params,50416609280)
const shard=spec.params*2/4
assert.equal(fixed(shard/gibibyte),23.48)
assert.equal(fixed(shard/.5/1e9),50.42)
assert.equal(traffic({...base,mode:'DP',p:2,n:1,b:2}).peak/4,shard)
const g=d.attention.gdn
assert.deepEqual([g.conv_kernel,g.conv_cache_slots,g.state_dtype,g.conv_cache_dtype],[4,4,'fp32','bf16'])
for(const [n,mb] of [[1024,260.5],[4096,452.5],[16384,1220.5]]){
  const state=dense({...job,n,step:0})
  assert.equal(state.fixed/MB,196.5)
  assert.equal(state.live/MB,mb)
}
const msg=e.ffn.top_k*e.hidden_size*2
assert.equal(fixed(2*msg/(1000/e.layers-2*5)/1000,1),36.3)
assert.equal(fixed(16*1024*2*50/1e6),1.64)
assert.equal(traffic({...base,n:1,b:1}).wire/4,72*1024)
for(const [variant,out,endpoint,cut] of [[0,200,94.37,62.91],[1,200,241.21,83.87],[0,50,94.37,251.66]]){
  const params={clip:0,variant,stripe:0,up:100,out,alpha:0}
  const full=distribution(params),half=distribution({...params,b:1})
  assert.equal(fixed(full.endpoint),endpoint)
  assert.equal(fixed(full.out),cut)
  assert.equal(half.total,18*MB)
  assert.equal(half.time,full.time/2)
  assert.deepEqual(half.m,full.m.map(row=>row.map(x=>x/2)))
  assert.equal(distribution({...params,b:1,alpha:5}).time,half.time+5)
  assert.equal(distribution({...params,clip:1,b:1}).total,distribution({...params,clip:1}).total)
}
assert.equal(pre.window,312.5)
assert.deepEqual(spec.contexts,[1024,4096,16384])
assert.deepEqual([spec.recurrent,spec.history,spec.slots],[192*MB,4.5*MB,4])
assert.equal(spec.recurrent+spec.history,spec.fixed)
for(const n of spec.contexts)for(const b of [1,2]){
  const z=stateTransfer({n,b,bw:spec.handoffBW})
  assert.equal(z.kv,n*32768*b)
  assert.equal(z.live,z.kv+196.5*MB)
  assert.equal(z.ms,z.live/1e8)
  assert.equal(z.required,z.live/5e6)
}
const fourK=bw=>stateTransfer({n:4096,b:2,bw})
assert.equal(fourK(100).ms.toFixed(3),'4.745')
assert.equal(fourK(100).required.toFixed(2),'94.90')
assert(fourK(90).ms>spec.handoffBudget)
console.log('PASS: configuration, 360 routing cases, TP, deadlines, P/D, A/F, DiT, endpoint and cut bounds')
