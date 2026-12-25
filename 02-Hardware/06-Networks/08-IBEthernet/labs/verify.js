// Run through verify.py to include the independent repository estimators.
const M=require('./network'),assert=require('node:assert/strict');
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-6,[x,y].join(' != '));
const cfg={size:M.kv*1024,mtu:4096,rate:400,eff:95,extra:0,nic:2,fabric:1};
for(const size of M.messages) for(const mtu of [1024,2048,4096]) for(const extra of [0,64]){
  for(const p of [0,1,2]){
    const c={...cfg,size,mtu,extra}, v=M.transfer(c,p);
    const n=Math.ceil(size/mtu);
    assert.equal(v.wire,size+[42,98,122][p]+(n-1)*[26,82,122][p]+extra*n);
    close(v.time,3+v.wire/47500);
    close(v.payload,size/47500);
    close(v.fixed+v.payload+v.overhead,v.time);
    close(M.transfer({...c,nic:3},p).time-v.time,1);
    close(M.transfer(c,1).time-M.transfer(c,0).time,56*n/47500);
    close(v.time+3,2*M.transfer({...c,rate:800},p).time);
    assert.ok(v.bw<=v.limit && v.tail>0 && v.tail<=mtu);
  }
}
// Independently assign blocks round-robin and check the slowest port.
for(const count of M.nicCounts) for(const rate of [400,800]) for(const size of M.messages){
  for(const p of [0,1,2]){
    const c={...cfg,count,rate,size},a=M.injection(c,p);
    const jobs=Array(count).fill(0);
    for(let k=0;k<32;k++) jobs[k%count]++;
    const waves=Math.max(...jobs);
    assert.equal(a.last,jobs.filter(v=>v===waves).length);
    assert.equal(a.active,jobs.filter(Boolean).length);
    assert.equal(a.rounds,waves);
    assert.equal(a.bytes,32*size);
    close(a.time,waves*M.transfer(c,p).time);
    close(a.bw*a.time*1000/a.bytes,1);
    assert.ok(a.bw<=a.peak && a.peak===rate*count/8);
  }
}
const wire=[0,1,2].map(i=>M.transfer(cfg,i));
assert.equal(wire[1].wire,60965392);
const small=M.transfer({...cfg,size:8192},1);
close(small.fixed/small.time,142500/(142500+8372));
close(small.overhead,180/47500);
assert.equal(Math.round((small.time-M.transfer({...cfg,size:8192},0).time)/small.time*100000),74);
// 8,192 B Write. MAC frames exclude the preamble and interframe gap.
const lastFrame=14+20+8+12+cfg.mtu+4+4, firstFrame=lastFrame+16;
assert.deepEqual([firstFrame,lastFrame],[4174,4158]);
assert.equal(firstFrame+lastFrame+2*(8+12),small.wire);
// Times in ns relative to the common pipeline delay. No queueing in M.transfer.
const startNs=(bytes,freeNs)=>Math.max(8*bytes/cfg.rate,freeNs);
close(startNs(firstFrame,0),83.48);
close(startNs(64,0),1.28);
close(startNs(firstFrame,0)-startNs(64,0),82.20);
close(startNs(firstFrame,100)-startNs(64,100),0);
const portBytesPerUs=cfg.rate*1000/8;
const backlog=(2*portBytesPerUs-portBytesPerUs)*4;
assert.equal(backlog,200000);
close(backlog/portBytesPerUs,4);
// A 32768-token handoff pays the fixed cost for each of 32 consecutive writes.
assert.equal(cfg.size*32,1912602624);
const ms400=32*wire[1].time/1000, ms800=32*M.transfer({...cfg,rate:800},1).time/1000;
// Same 32 blocks, two simultaneous 400 Gb/s paths. The busier path finishes last.
const blockMs=wire[1].time/1000;
const pairMs=k=>Math.max(k,32-k)*blockMs;
close(pairMs(16),M.injection({...cfg,count:2},1).time/1000);
assert.equal(pairMs(16).toFixed(2),'20.58');
assert.equal(pairMs(20).toFixed(2),'25.73');
assert.equal((12*blockMs).toFixed(2),'15.44');
assert.equal(Math.floor(25/blockMs),19);
assert.equal((25-pairMs(19)).toFixed(2),'0.56');
assert.equal(ms400.toFixed(2),'41.17');
assert.equal(ms800.toFixed(2),'20.63');
assert.equal((25-ms800).toFixed(2),'4.37');
assert.equal((cfg.size*32/25e6).toFixed(2),'76.50');
const results=[];
for(const stripe of [0,1]) {
  const pool=M.candidates(68);
  for(let h=0;h<=8;h++){
    const dispatch=M.traffic(pool,h,stripe,false),combine=M.traffic(pool,h,stripe,true);
    assert.deepEqual(dispatch.routes,M.traffic(pool,h,!stripe,false).routes);
    dispatch.routes.forEach((a,i)=>{
      assert.equal(new Set(a).size,16);
      for(const e of a) assert.notEqual(M.placement(e,stripe),i>>5);
    });
    const total=dispatch.matrix.reduce((a,b)=>a+b);
    assert.equal(total,192*1024**2);
    dispatch.matrix.forEach((b,i)=>assert.equal(b,combine.matrix[(i%32)*32+(i>>5)]));
    for(const [phase,{matrix}] of Object.entries({dispatch,combine})){
      for(let p=0;p<4;p++){
        const {loads,parts,flows}=M.allocate(matrix,p,68);
        const sum=(i,j)=>loads.slice(i,j).reduce((a,b)=>a+b);
        assert.equal(sum(0,32),total);assert.equal(sum(32,64),total);
        const cross=matrix.reduce((a,b,i)=>a+((i>>7)!==((i%32)>>2)?b:0),0);
        assert.equal(sum(64,96),cross);assert.equal(sum(96,128),cross);
        const bytes=new Uint32Array(1024);
        for(const a of parts) bytes[a.f.id]+=a.left;
        assert.deepEqual(bytes,matrix);
        const r=M.simulate(matrix,p,68,2);
        assert.ok(r.total+1e-6>=Math.max(r.access,r.fabric,r.p99));
        assert.ok(Math.max(...r.util)<=1+1e-8);
        assert.equal(flows.length,r.fct.length);
        if(phase==='dispatch'&&[0,4,8].includes(h)){
          const fine=M.simulate(matrix,p,68,2,.25);
          results.push({stripe,h,p,n:flows.length,access:r.access,fabric:r.fabric,total:r.total,p99:r.p99,fine:fine.total});
        }
      }
    }
  }
}
const delta=[];
for(let seed=63;seed<=73;seed++){
  const {matrix}=M.traffic(M.candidates(seed),0,false,false);
  delta.push(M.simulate(matrix,0,seed,2).total/M.simulate(matrix,3,seed,2).total);
}
console.log(JSON.stringify({spec:M.spec,kv:M.kv,bytes:M.tokens*M.N*M.unit*M.spec.k,wire,results,delta}));
