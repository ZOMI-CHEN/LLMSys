"use strict";
// Storage estimates in decimal GB. One serving copy per node.
// One background update is charged eight 4096-byte writes at the SSD interface.
function budget({updates=0, iops, origin=Infinity}) {
  const ops=updates*8, writeMB=ops*4096/1e6;
  if(updates<0 || ops>=iops || writeMB>=origin) throw new RangeError("SSD budget exhausted");
  return {readIOPS:iops-ops, readMB:origin-writeMB, writeMB};
}
function indexCost(p) {
  const {n,d,type,replicas,ram,hit,latency,visits}=p;
  const {readIOPS}=budget(p);
  const bytes = {FP32:4, FP16:2, INT8:1}[type];
  const vector = d * bytes;
  const record = vector + 4 + 64 * 4;
  const pages = Math.ceil(record / 4096);
  const raw = n * vector / 1e9;
  const logical = n * (record + 64) / 1e9;
  const pq = n * 32 / 1e9;
  const cached = Math.min(n, Math.max(0, Math.floor((ram - pq) * 1e9 / record)));
  const miss = (100 - hit) / 100;
  const reads = visits * miss * pages;
  return {vector, record, pages, raw, logical, total:logical * replicas, pq, cached,
    mean:(1-miss)*0.1 + miss*latency, reads, qps:reads ? readIOPS/reads : Infinity,
    mode:logical <= ram ? "全量驻留可行" : pq <= ram ? "可驻留 PQ 码" : "PQ 码也需分片"};
}

// The snapshot includes the entire state through its step. The log is written
// at every step, including snapshot boundaries. Retention does not undo writes.
function recovery({fault, interval, snapshot, event, lag, step, replay, load}) {
  const count = Math.floor(fault / interval);
  const last = count * interval;
  const tail = fault - last;
  const logged = Math.max(0, tail - lag);
  const writes = count * snapshot;
  function cost(label, base, applied, kb) {
    const redo = fault - base - applied;
    const ms = [(base ? load : 0), applied * replay, redo * step];
    return {label, base, applied, redo, kb, ms, time:ms.reduce((a,b)=>a+b)};
  }
  return [cost("从头执行",0,0,0),cost("周期快照",last,0,writes),
          cost("快照 + 日志",last,logged,writes + fault * event)];
}
if (typeof module !== "undefined") module.exports = {indexCost, recovery};

// One task = one evidence check, presented to the system at a target rate.
// Use the same ordered trace of uniforms for every policy, including misses.
function traffic(p, policy, count=4096) {
  const rate=p.agents*p.rate, queries=rate*p.lookups;
  const hit=([0,0.6,1][policy])*p.reuse/100;
  const idx=indexCost(p);
  const {readIOPS,readMB,writeMB}=budget(p);
  const service=Math.max(idx.reads*1000/readIOPS, p.payload/readMB);
  const readLatency=idx.reads*p.latency/1000;
  const burst=Math.min(p.agents,p.burst);
  let seed=77, source=0, network=0, passed=0, last=0, misses=0;
  const ready=[];
  for(let i=0;i<count;i++){
    const arrive=Math.floor(i/burst)*burst*1000/rate;
    for(let k=0;k<p.lookups;k++){
      seed=(1664525*seed+1013904223)>>>0;
      if(seed/4294967296<hit){
        ready.push([policy===1? -1:arrive+0.6,i,arrive]);
      } else {
        misses++;
        source=Math.max(source,arrive)+service;
        ready.push([source+readLatency+1,i,arrive]);
      }
    }
  }
  // A result hit can overtake an earlier miss on the way back to the worker.
  ready.sort((a,b)=>a[0]-b[0]);
  const lat=[],finish=new Float64Array(count);
  for(const [at,id,arrival] of ready) {
    const end=at<0?arrival+0.1:(network=Math.max(network,at)+p.payload/1000);
    lat.push(end-arrival);
    finish[id]=Math.max(finish[id],end+20);
  }
  for(let i=0;i<count;i++){
    last=Math.max(last,finish[i]);
    if(finish[i]-Math.floor(i/burst)*burst*1000/rate<=p.slo)passed++;
  }
  lat.sort((a,b)=>a-b);
  const window=Math.max(count/rate,last/1000);
  return {readIOPS,readMB,writeMB,queries,hit,misses,sourceMB:queries*(1-hit)*p.payload/1000,
    networkMB:queries*(policy===1?1-hit:1)*p.payload/1000,
    logMB:rate*4/1000, p99:lat[Math.ceil(.99*lat.length)-1],
    passed,good:passed/window,throughput:count/window};
}

// A simultaneous wave, with a finite KV pool, four compute lanes and one
// bidirectional copy engine. Each event also records the occupied interval.
function wave(p,policy) {
  const remote=policy===3, spill=policy===1 || remote;
  const n=p.jobs, cap=Math.floor(p.hbm*1000/p.kv), copy=p.kv/(remote?p.remoteBW:p.bw);
  if(remote && !(copy>0 && Number.isFinite(copy) && p.remoteHit>=0 && p.remoteHit<=100))
    throw new RangeError("Invalid remote cache configuration");
  let hits=0;
  // Look up only published blocks, after the tool returns. Directory probes overlap.
  function restore(id){
    if(remote) start(id,"lookup",1);
    else resume.push(id);
  }
  if(cap<1) throw new RangeError("KV budget below one sequence");
  const jobs=Array.from({length:n},()=>[]);
  let next=0,used=0,peak=0,cpu=0,busy=false,t=0,passed=0,completed=0;
  const events=[],resume=[],compute=[],dma=[];
  function start(id,kind,duration){
    jobs[id].push([kind,t,t+duration]);
    events.push({id,kind,end:t+duration});
  }
  while(completed<n){
    // Returned tasks reserve a free slot before fresh admissions.
    while(used<cap && (resume.length || (next<n && cpu+compute.length<4))){
      used++;
      if(resume.length) {
        const id=resume.shift();
        if(policy===1 || jobs[id].hit) dma.push([id,"in"]);
        else compute.push([id,"redo"]);
      } else compute.push([next++,"pre"]);
    }
    peak=Math.max(peak,used);
    if(!busy && dma.length){
      const [id,kind]=dma.shift();
      busy=true;start(id,kind,copy);
    }
    while(cpu<4 && compute.length){
      const [id,kind]=compute.shift();
      cpu++; start(id,kind,kind==="redo"?p.rebuild:kind==="pre"?30:20);
    }
    if(!events.length) throw new Error("scheduler stalled");
    t=Math.min(...events.map(e=>e.end));
    for(let i=events.length-1;i>=0;i--) {
      if(events[i].end!==t)continue;
      const {id,kind}=events.splice(i,1)[0];
      if(["pre","redo","decode"].includes(kind))cpu--;
      if(kind==="pre"){
        start(id,"tool",p.wait);
        if(spill)dma.push([id,"out"]);
        if(policy===2)used--;
      } else if(kind==="tool"){
        if(policy===0)compute.push([id,"decode"]);
        else if(policy===2 || jobs[id].sent)restore(id);
        else jobs[id].returned=true;
      } else if(kind==="out"){
        busy=false;used--;jobs[id].sent=true;
        if(jobs[id].returned)restore(id);
      } else if(kind==="lookup"){
        // Stable, evenly spread hit ranks; no random variation between sweeps.
        jobs[id].hit=((id*37)%n+0.5)*100/n < p.remoteHit;
        if(jobs[id].hit)hits++;
        resume.push(id);
      } else if(kind==="in" || kind==="redo"){
        if(kind==="in")busy=false;
        compute.push([id,"decode"]);
      } else {
        used--;completed++; if(t<=p.deadline)passed++;
      }
    }
  }
  return {jobs,peak:peak*p.kv/1000,elapsed:t,passed,good:1000*passed/t,
          hits,transferred:remote?(n+hits)*p.kv:policy===1?2*n*p.kv:0};
}
if(typeof module!=="undefined") Object.assign(module.exports,{traffic,wave});
