// From labs/: node check.cjs [--csv > sweep.csv]. Requires Node.js 18+.
const m=require('./memory.js'), assert=require('node:assert/strict'), p=m.defaults;
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-7*Math.max(1,b),a+' != '+b);
const csv=process.argv.includes('--csv');
if(csv)console.log('model,batch,context_K,architecture,local_GB,external_GB,step_GB,ms_if_fit,energy_J_if_fit');
let count=0;
for(const model of ['Dense','MoE'])for(const context of [4,8,16,32,64,128]){
 let previous=0;
 for(let batch=1;batch<=128;batch++){
  const a={...p,model,batch,context}, w=m.workload(a);
  assert(w.D>previous);previous=w.D;
  close(w.D,w.weights+w.read+w.write);
  close(w.C,w.W+w.state+8e9);
  for(let arch=0;arch<6;arch++){
    const r=m.system({...a,arch});
    close(r.ms,Math.max(...r.paths.map(t=>t.ms)));
    close(r.paths.reduce((v,t)=>v+t.bytes,0),r.D);
    const J=r.energy.reduce((v,t)=>v+t,0);
    close(J,r.paths.reduce((v,t)=>v+t.bytes*8*(t.array+t.io+.1)*1e-12,0));
    if(csv)console.log([model,batch,context,r.name,w.C/1e9,0,w.D/1e9,r.fit?r.ms:'',r.fit?J:''].join(','));
    count++;
  }
  if(model!=='MoE')continue;
  for(const hot of [0,224,240,256]){
    const b={...a,hot}, q=m.hybrid(b);
    assert.equal(q.flash.fit,hot<=q.maxHot);
    for(const r of [q.all,q.host,q.flash]){
      close(r.need+r.away,w.C);close(r.ms,r.base+r.service-r.overlap);
      assert(r.ms>=r.base&&r.overlap<=q.local);
      if(csv&&hot===224)console.log([model,batch,context,r.name,r.need/1e9,r.away/1e9,w.D/1e9,r.fit?r.ms:'',''].join(','));
    }
    if(hot===256)close(q.flash.ms,q.all.ms);
    for(const [bw,ms] of [[q.goal,p.target],[q.parity,q.all.ms]]){
      if(bw>0&&isFinite(bw))close(m.hybrid({...b,bw}).flash.ms,ms);
    }
    assert(m.hybrid({...b,use:25}).flash.ms>=q.flash.ms);
    assert(m.hybrid({...b,window:0}).flash.ms>=q.flash.ms);
    count++;
  }
 }
}
close(m.workload({...p,batch:1}).weights,39340422144/2-131072*6144/2+4096);
close(m.system(p).ms,4.880754666);
close(m.hybrid({...p,batch:12}).flash.ms,9.2777143);
const sparsePages=m.hybrid({...p,batch:12,use:50});
close(sparsePages.flash.ms,12.881076117);
assert(sparsePages.flash.fit && sparsePages.flash.ms>p.target);
close(m.hybrid({...p,batch:16,hot:240}).flash.ms,7.76655146);
assert.equal(m.hybrid({...p,batch:16}).maxHot,246);
console.error(count+' configurations passed');
