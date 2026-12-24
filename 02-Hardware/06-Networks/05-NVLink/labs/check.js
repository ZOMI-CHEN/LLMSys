// Run node check.js. No packages or GPU required.
const assert=require('node:assert/strict'),v=require('./engine.js');
const close=(x,y)=>assert(Math.abs(x-y)<1e-6,x+' ≠ '+y);
for(const fixed of [true,false]) for(let i=0;i<v.systems.length;i++){
  const g=v.topology(i,fixed),{n}=g.s;
  assert.equal(v.sum(g.hops),n*(n-1));
  assert.equal(v.sum([...g.edges.values()].map(e=>e.width)),[32,288,288,2592,192,5184][i]);
  for(let j=0;j<n;j++) {
    for(let k=0;k<n;k++){
      const routes=g.routes[j][k];
      if(!routes)continue;
      close(v.sum(routes.map(r=>r.part)),1);
      for(const {path} of routes)assert(path.every(e=>g.edges.has(e.key)));
      close(g.pairs[j][k],i?g.B:g.B/4);
    }
  }
  close(g.cut,fixed?[80,640,320,2880,320,2880][i]:[80,1200,1800,32400,1200,54000][i]);
  close(v.read(g,1,2,512,1).path*n/2,g.cut);
  if(!i)assert.equal(v.read(g,7,0,1,1),null);
  else close(v.read(g,2,1,1,1).path,g.B/(n-1));
  const r=v.read(g,1,0,1,1);close(r.win,4.096);
  console.log(g.s.id,g.B,g.hops,g.cut,r.need);
}
console.log('DGX-2 nominal 2.4 TB/s; raw',2*48*25.78125/1000,'TB/s; 80%',2*48*25.78125*.8/1000);
const p={ep:32,gen:1,tokens:16384,hot:0,util:100,gate:400,merge:0,precision:0,tf:250};
for(const hot of [0,6.25,12.5,25,50,75,100])for(let i=0;i<256;i++){
  const a=v.experts(i,hot);
  assert.equal(new Set(a).size,v.m.K);assert(a.every(e=>e>=0&&e<v.m.E));
}
for(const ep of [8,16,32,64]) for(const hot of [0,25,100]) for(const merge of [0,1]){
  const s={...p,ep,hot,merge},a=v.evaluate(s),{d,c,T}=a;
  assert.equal(v.sum(T.count),p.tokens*v.m.K);
  assert.equal(d.total,T.ds*T.copies);
  assert.equal(d.total,c.total);
  assert.equal(d.cross,c.cross);
  assert.deepEqual(d.tx,c.rx);assert.deepEqual(d.up,c.down);
  assert(a.single<=a.split);close(a.d.single,a.d.laneBytes/a.d.laneRate/1000);
  if(ep>8)close(v.evaluate({...s,gate:a.threshold},T).split,a.single);
  if(!merge) {
    assert.equal(d.total/2**20,3072*(1-1/ep));
    assert.equal(d.cross/2**20,3072*(1-8/ep));
    if(!hot)close(d.port.bytes,d.total/ep);
  }
  const f=v.evaluate({...s,precision:1});
  close(f.d.total,d.total/2);close(f.c.total,c.total);
  console.log({ep,hot,merge,portMB:d.port.bytes/2**20,gateMB:d.bridge.bytes/2**20,single:a.single,split:a.split,compute:a.compute,gate:a.threshold});
}
const a=v.evaluate(p);
close(a.d.total/2**20,2976);close(a.d.cross/2**20,2304);
close(a.single,216.70570667);close(a.split,3019.89888);


// Verify the four hardware budgets and the book's worked examples.
assert.equal(9*2*72,72*18);
assert.equal(9*4*72,72*36);
assert.equal(32*72,18*2*64);
assert.equal(2*20+2*16,18*4);
const cross=v.read(v.topology(1,false),8,0,128,1);
close(cross.alpha,1.2);
assert.equal(cross.bandwidth(4096).toFixed(2),'3.34');
assert.equal(cross.bandwidth(4*2**20).toFixed(2),'143.83');
assert.deepEqual(v.specs.map((_,gen)=>v.evaluate({...p,gen}).single.toFixed(2)),
                 ['433.41','216.71','130.02','108.35']);
const hot=v.evaluate({...p,hot:25});
const grouped=v.evaluate({...p,hot:25,merge:1});
assert.deepEqual(v.experts(8192,25).slice(0,4),[0,1,2,3]);
close(hot.d.port.bytes/2**20,268.1015625);
close(grouped.d.port.bytes/2**20,113.34375);
close(grouped.compute,hot.compute);
for (const ep of [8,16,32,64]) for(const tokens of [4096,8192,16384,32768,65536]){
  const t=v.traffic({...p,ep,tokens});
  assert.equal(t.local+t.copies,v.m.K*tokens);
  assert.equal(v.sum(t.count),tokens*v.m.K);
}
// One fabric, one batch, two different numbers of tokens per sequence.
const pre=v.evaluate({...p,alpha:5});
const dec=v.evaluate({...p,tokens:256,alpha:5});
close(pre.meanBytes,3*2**20); close(dec.meanBytes,48*1024);
close(pre.kneeBytes,4500000); close(pre.singleTime,226.70570667);
close(dec.singleTime,13.38602667); close(dec.splitTime,57.67744);
close(dec.d.port.bytes,1523712);
close(v.evaluate({...p,tokens:256,alpha:5,hot:25}).singleTime,19.14773333);
for(const tokens of [64,128,256,512,1024]) for(const hot of [0,6.25,12.5,25,50,75,100]) {
  let forced=0;
  for(let i=0;i<tokens;i++){
    const list=v.experts(i,hot,tokens);
    assert.equal(new Set(list).size,v.m.K);
    if(list.slice(0,4).join(',')==='0,1,2,3')forced++;
  }
  assert.equal(forced,tokens*hot/100);
  for(const ep of [8,16,32,64]) for(const merge of [0,1]){
    const b=v.evaluate({...p,tokens,hot,ep,merge,alpha:5});
    close(b.singleTime,b.single+10); close(b.splitTime,b.split+10);
    assert.equal(v.sum(b.T.count),tokens*v.m.K);
    assert.deepEqual(b.d.tx,b.c.rx);assert.deepEqual(b.d.rx,b.c.tx);
    assert(b.singleTime<=b.splitTime && b.meanBytes>0);
    if(ep===8)close(b.single,b.split);
  }
}
assert.equal(4*36,2*72); assert.equal(4*18,72);
assert.equal(256*18,2*32*72);
// NVLink bisections exclude InfiniBand. Use the port budget of each design.
const cuts=[4*20,48*25,4*300,4*450,16*72*25,128*450,36*900,36*1500];
assert.deepEqual(cuts,[80,1200,1200,1800,28800,57600,32400,54000]);
assert.equal(36*128,256*18);assert.equal(cuts[5]*2+12800,128000);
assert.equal(pre.singleLayer.toFixed(2),'2855.23');
assert.equal(pre.splitLayer.toFixed(2),'5658.42');
assert.equal(pre.commRatio.toFixed(2),'13.36');assert.equal(pre.layerRatio.toFixed(2),'1.98');
const fast=v.evaluate({...p,alpha:5,tf:500});
close(pre.commRatio,fast.commRatio); assert(fast.layerRatio>pre.layerRatio);
console.log({singleLayer:pre.singleLayer,splitLayer:pre.splitLayer,commRatio:pre.commRatio,layerRatio:pre.layerRatio});
// Figure read-curve: the same route and destination clamping as the UI.
const readings=v.systems.map((s,i)=>v.read(v.topology(i,false),Math.min(8,s.n-1),0,128,1));
assert.equal(readings[0],null);
assert.equal(readings[5].need,367);
for (let j=0;j<11;j++) {
  const size=1024*4**j;
  close(readings[3].bandwidth(size),readings[5].bandwidth(size));
}
close(93*2**20/900000,pre.d.single);
close(576*2**20/400000,pre.d.split);
console.log('All checks passed.');
