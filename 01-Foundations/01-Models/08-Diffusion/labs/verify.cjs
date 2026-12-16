// Run with node verify.cjs in this directory. No packages or network needed.
const assert=require('node:assert/strict'),fs=require('node:fs');
const core=fs.readFileSync(__dirname+'/generation-lab.html','utf8').split('<script id="core">')[1].split('</script>')[0];
const {config,calculate}=Function(core+';return {config,calculate}')();
const run=(scenario,options={})=>{
 const c=config[scenario], [w,h]=c.size.split('x').map(Number);
 return calculate({scenario,...c,w,h,seconds:2,power:400,bandwidth:1200,memory:8,batch:1,...options});
};
for(const k in config){
 const r=run(k);
 console.log(k,...[r.F/1e12,r.compute,r.band,r.capacity,r.secondsLower*1000,r.D/1e9].map(x=>x.toFixed(3)));
 assert(r.F>0&&r.D>0&&r.V>=r.W+r.C);
 if(config[k].cfg===2){
  const s=run(k,{split:true});
  assert.equal(s.F,r.F);assert.equal(s.D-r.D,20*r.W);assert(s.V<r.V);
 }
}
assert.equal(run('offline').n,13*45*80);
assert.equal(run('offline',{seconds:5}).n,31*45*80);
assert.equal(run('factor').pairs,13*3600*(3600+13)/2);
assert.equal(run('window',{w:64,h:48}).pairs,25*144);
assert.equal(run('text').rounds,160);
assert.equal(run('ar').rounds,512);
assert(run('stream',{nfe:2}).feasible&&!run('stream',{nfe:3}).feasible);
assert.equal(run('image',{patch:4}).n,1024);
