// Run with node verify.cjs in this directory. No packages or network needed.
const assert=require('node:assert/strict'),fs=require('node:fs');
const core=fs.readFileSync(__dirname+'/generation-lab.html','utf8').split('<script id="core">')[1].split('</script>')[0];
const {config,calculate,delivery}=Function(core+';return {config,calculate,delivery}')();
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
assert.equal(run('image',{patch:4}).n,256);
const serial=run('serial'), factor=run('factor'), full=run('offline');
assert.equal(serial.pairs,2*factor.pairs);
assert.equal(serial.F,40*24*(32*46800*1536**2+4*1536*serial.pairs));
assert.equal(serial.W,16*24*1536**2*2);
assert.equal(factor.D,full.D);
assert.equal(factor.V,full.V);
assert.equal(Math.floor(full.F/run('offline',{seconds:5,nfe:1}).F),3);
for (const options of [{w:512,h:512},{w:512,h:512,split:true},{seconds:5},{historyFrames:0}]) {
 const r=run(options.w?'image':options.seconds?'offline':'stream',options);
 console.log(options, r.F/1e12, r.D/1e9, r.capacity, r.secondsLower);
}
const base={scenario:'stream',...config.stream,w:1280,h:720,seconds:2,power:400,bandwidth:1200,memory:8,batch:1,decode:53,startup:30,chunk:2,historyFrames:4};
const blocks=delivery(base);
assert.deepEqual(blocks.map(b=>b.frames),[5,8,8,8,8,8,3]);
assert.equal(Math.round(blocks.at(-1).elapsed),2749);
assert.equal(Math.round(blocks[0].elapsed),301);
for(const seconds of [2,5,10])for(const chunk of [1,2,4]){
 const timeline=delivery({...base,seconds,chunk});
 assert.equal(timeline.reduce((s,b)=>s+b.frames,0),24*seconds);
}
const csv=fs.readFileSync(__dirname+'/nfe.csv','utf8').trim().split(/\r?\n/).slice(1);
assert.equal(csv.length,24);
const observations=csv.map(line=>{
  const [seed,nfe,seconds,file,cosine]=line.split(',').slice(-5);
  const prompt=line.split(',')[0];
  assert.equal(file,prompt+'-'+seed+'-'+nfe+'.png');
  assert(+seconds>0&&Math.abs(+cosine)<=1);
  return {nfe:+nfe,seconds:+seconds,cosine:+cosine,file};
});
assert.equal(new Set(observations.map(r=>r.file)).size,24);
for(const nfe of [2,4,8,16]){
  const group=observations.filter(r=>r.nfe===nfe).sort((a,b)=>a.seconds-b.seconds);
  assert.equal(group.length,6);
  console.log('NFE',nfe,'median s',(group[2].seconds+group[3].seconds)/2,
    'mean cosine',group.reduce((a,b)=>a+b.cosine,0)/group.length);
}
