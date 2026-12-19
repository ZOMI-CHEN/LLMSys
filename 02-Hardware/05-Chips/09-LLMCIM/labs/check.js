// Run with Node.js >=18: node labs/check.js from the chapter directory.
// No browser, package installation or external model weights required.
const assert=require("node:assert/strict");
const {projection,network,pipeline,workers}=require("./model");
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-7, x+" != "+y);
const K=6144, N=30720, KiB=1024, MiB=KiB**2;
assert.equal(K*N,180*MiB);
assert.equal(K*N/256**2,2880);
assert.equal(K*N/32*33/32,6082560);
assert.equal(K*128**2,100663296);
assert.equal(50416609280/2,25208304640);
close(25208304640/153600000,164.11656666666667);
assert.equal(256**2/32,2048);
assert.equal(24*N*4,2.8125*MiB);
assert.equal(N*4*4,480*KiB);
assert.equal(N*2,60*KiB);
assert.equal(K*120,720*KiB);
assert.deepEqual([1,4,32,196,512,1568].map(m=>m*(K+2*N)/KiB),
                 [66,264,2112,12936,33792,103488]);
assert.equal(8*16*(6144+2*2176),1312*KiB);
assert.equal(pipeline(true).time,60);
assert.deepEqual(pipeline(false).events.map(row=>row[2][1]),[15,23,31,39]);

// Independently check resource exclusion, bytes, output cadence and idle slots.
let paths=0, links=0;
for(const b of [1,2]) for(const n of [64,128,256,512])
for(const c of [256,1024,2048,16384]) for(const p of [1,8,16,64])
for(const m of [1,64,512]) for(const bw of [32,256,2048]) {
  const t=projection(bw,c,p,n,b,m,true);
  assert.equal(t.bytes,K*N);
  assert.equal(t.commands,24*Math.ceil((N/n)/Math.min(p,Math.floor(c*KiB/(b*256*n)))));
  assert.ok(t.lanes<=p && t.lanes*n*256*b<=c*KiB);
  assert.ok(t.utilization>0 && t.utilization<=100);
  assert.ok(t.time>=K*N/(bw*1000)+0.1*t.commands-1e-6);
  let writes=0,reads=0,outputs=0,last=0;
  for(const [i,[dma,write,mac,out]] of t.events.entries()){
    const prev=t.events[i-1];
    assert.ok(dma[0]>=(prev?.[0][1]??0));
    assert.ok(dma[0]>=(t.events[i-b]?.[1][1]??0));
    assert.ok(write[0]>=dma[1] && write[0]>=(prev?.[2][1]??0));
    assert.equal(write[1],mac[0]);
    close(mac[1]-mac[0],m*n/16000);
    writes+=write[1]-write[0];
    reads+=dma[1]-dma[0];
    assert.equal(Boolean(out),i%24===23);
    if(out){
      assert.ok(out[0]>=mac[1] && out[0]>=last);
      outputs+=out[1]-out[0];last=out[1];
    }
  }
  close(writes,K*N/1024000);
  close(reads,K*N/(1000*bw)+0.1*t.commands);
  close(outputs,m*N*2/256000);
  close(last,t.time);
  paths++;
}
for(const [b,s,expected] of [[1,2048,942.848],[2,2048,759.04],[2,1024,775.84]]){
  const t=projection(256,s,16,256,b,64);
  close(t.time,expected);
  if(b===2 && s===2048) {
    close(t.crossover,1048576/1948);
    close(t.time,projection(256,s,32,256,b,64).time);
    close(t.utilization,24.283305227655884);
  }
  console.log({buffers:b,kib:s,commands:t.commands,us:t.time.toFixed(3)});
}
for(const p of workers) for(const m of [1,4,16,32,64,128,256,512])
for(const bw of [16,32,64,128,256]) for(const route of ["N","集中","本地","分层"]){
  const t=network(p,bw,m,route);
  const baseline=m*(2*K*N/32e6+23*N/256000);
  const chunks=route==="N"?120:24;
  const loads=Array.from({length:p},(_,i)=>Math.floor((chunks+p-1-i)/p));
  assert.deepEqual(t.loads,loads);
  const nonlocal=loads.slice(1).reduce((a,b)=>a+b,0);
  const sums=route==="N"?0:route==="集中"?nonlocal:p-1;
  const bytes=route==="N"?m*(K*(p-1)+512*nonlocal):m*(256*nonlocal+4*N*sums);
  assert.equal(t.traffic,bytes);
  assert.ok(t.critical<=t.traffic);
  close(t.speed,baseline/t.time);
  if(p===1) {close(t.speed,1);assert.equal(t.traffic,0)}
  if(Number.isFinite(t.breakeven)) close(network(p,t.breakeven,m,route).time,baseline);
  assert.ok(t.time>=t.mac+t.add && t.efficiency<=100+1e-7);
  links++;
}
for(const [r,time,bytes] of [["N",4.73156,94.5],["集中",47.43856,2525.25],
                             ["本地",17.47856,845.25],["分层",8.91856,845.25]]){
  const t=network(8,64,1,r);
  close(t.time,time);close(t.traffic,bytes*KiB);
  console.log({route:r,us:t.time,totalKiB:bytes,criticalKiB:t.critical/KiB});
}
console.log("PASS",paths,"projection and",links,"interconnect configurations");
