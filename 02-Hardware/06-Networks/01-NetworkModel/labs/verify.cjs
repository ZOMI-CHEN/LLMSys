// From this directory: node verify.cjs (no packages or network required).
const assert=require('node:assert/strict')
const {traffic,dense,video}=require('./model.js')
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
console.log('PASS: V1.2, 360 routing cases, 4 Dense partitions, P/D, DiT masks and chapter examples')
