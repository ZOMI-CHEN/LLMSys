'use strict';
// Bytes, microseconds, decimal GB/s. All constants are teaching assumptions.
const paths = [
  {name:'Host Staging', post:1.2, rate:6, stage:true},
  {name:'GPUDirect RDMA', post:1, rate:12},
  {name:'GPU-Initiated', post:0.25, rate:40}
];
const base = {gen:5, nic:800, bytes:4096, depth:32, hbm:180, share:1};
function roof(c, index) {
  const m=paths[index], S=c.bytes, pcie=({4:31.5,5:63,6:120})[c.gen]*.85;
  const nic=c.nic/8*.94, hbm=c.hbm;
  const link=Math.min(pcie,nic,hbm), copy=Math.min(pcie,hbm,42);
  // Two non-overlapped host copies, each incurs additional fixed launch time.
  const stage=m.stage ? S/(copy*1000) : 0;
  const stages=[['GPU','Produce',.25], [index===2?'GPU':'CPU','Post',m.post],
    ['DMA','D2H',m.stage ? .55+stage : 0], ['NIC','Transport',1+S/(link*1000)],
    ['DMA','H2D',m.stage ? .55+stage : 0], ['GPU','Sync',.5]].filter(a=>a[2]>0);
  const latency=stages.reduce((a,b)=>a+b[2],0);
  const B=1/(1/link+(m.stage?2/copy:0)), fixed=latency-S/(1000*B);
  // Throughput across equally active GPU producers sharing a single RNIC.
  const slot=m.rate*S/1000, window=c.depth*S/(latency*1000);
  const bounds=[B,slot,window], effective=Math.min(...bounds);
  const knee=c.depth===1?Infinity:Math.max(1000*B/m.rate,1000*B*fixed/(c.depth-1));
  return {pcie,nic,hbm,link,copy,B,slot,window,fixed,latency,effective,perGPU:effective/c.share,
    knee,bottleneck:['数据路径','提交速率','并发窗口'][bounds.indexOf(effective)],stages};
}

// Store-and-forward switch, discrete packets. One source or egress serves
// one 4 KB payload per slot. The simulation follows each distinct packet.
const P=4096, blocks=1024, ppb=16, total=blocks*ppb, dt=P/50000;
const ticks=us=>Math.ceil(us/dt);
const defaults={sources:4,skew:4,gap:0,delay:8,mark:128,mode:3,buffer:4096};
const modes=['无控制','PFC','ECN 调速','PFC + ECN'];
function matrix({sources,skew}) {
  const cold=(blocks/sources)*(8-skew)/32;
  return Array.from({length:sources},()=>[blocks/sources-3*cold,cold,cold,cold]);
}
function dispatch(c, trace=true, detailStart=0) {
  const firstTick=Math.floor(detailStart/dt), lastTick=firstTick+ticks(64);
  const route=matrix(c), N=c.sources, ecn=!!(c.mode&2), pfc=!!(c.mode&1);
  const capacity=c.buffer/4, xoff=96, xon=48, stop=ticks(2), feedback=ticks(c.delay);
  const fifo=Array.from({length:4},()=>({packets:[],head:0,served:0,last:0}));
  const arrivals=new Uint8Array(blocks), complete=[], ready=[0,0,0,0];
  const events=[], delayed=[], series=[], opening=[], marks=[], bySource=Array(N).fill(0);
  let peak=0, drops=0, retries=0, pauses=0, cnps=0, ce=0, sent=0, done=0, now=0, id=0;
  let marker=-1, reaction=-1, pauseAt=-1, retryAt=-1;
  const sources=route.map((row,i)=>({
    start:ticks(i*c.gap), pending:0, paused:false, target:false, apply:-1, cursor:i%4,
    flows:row.map((size,j)=>{
      const first=id;id+=size*ppb;
      return {i,j,next:first,end:id,replay:[],rate:1,credit:1,alpha:1,target:1,
        allowed:0,decay:ticks(50),recover:Infinity,round:0,count:0};
    })
  }));
  // A hard CE threshold, a coalescing notification point, and a reduced
  // DCQCN-style reaction point. Each source/destination is a separate QP.
  function decrease(f){
    f.target=f.rate;
    f.rate=Math.max(.01,f.rate*(1-f.alpha/2));
    f.alpha+= (1-f.alpha)/16; f.decay=now+ticks(50);
    f.recover=now+ticks(55); f.round=f.count=0;
    if(reaction<0)reaction=now;
    cnps++;
  }
  function tick(f){
    if(ecn){
      if(now>=f.decay){f.alpha*=15/16;f.decay+=ticks(50);}
      if(now>=f.recover || f.count>=256){
        if(f.round>=5)f.target=Math.min(1,f.target+.025);
        f.rate=(f.target+f.rate)/2;
        f.recover=now+ticks(55);f.count=0;f.round++;
      }
    }
    f.credit=Math.min(1.999999,f.credit+f.rate);
  }
  function unpause(s) {
    if(s.apply===now){s.paused=s.target;s.apply=-1;}
    if(s.apply>=0)return;
    if((!s.paused && s.pending>=xoff)||(s.paused && s.pending<=xon)){
      s.target=!s.paused;s.apply=now+stop;
      if(s.target){pauses++;if(pauseAt<0)pauseAt=now;}
    }
  }
  while(done<total){
    if(now>total*160)throw Error('queue did not drain');
    if(events[now])for(const f of events[now])decrease(f);
    if(delayed[now])for(const a of delayed[now])a.f.replay.push(a.id);
    // Rotating source order avoids a fixed winner when the buffer is full.
    for(let k=0;k<N;k++){
      const s=sources[(now+k)%N];
      if(now<s.start)continue;
      if(pfc)unpause(s);
      for(const f of s.flows)tick(f);
      if(s.paused)continue;
      for(let q=0;q<4;q++){
        const j=(s.cursor+q)%4, f=s.flows[j];
        if(f.credit<1 || (f.next===f.end && !f.replay.length))continue;
        s.cursor=(j+1)%4;f.credit--;f.count++;
        let packet;
        if(f.replay.length){packet=f.replay.pop();retries++;if(retryAt<0)retryAt=now;}
        else packet=f.next++;
        sent++;bySource[f.i]++;
        const out=fifo[j], depth=out.packets.length-out.head;
        if(depth>=capacity){
          drops++;(delayed[now+ticks(40)]??=[]).push({id:packet,f});
        }else{
          const marked=ecn && depth+1>=c.mark/4;
          if(marked){ce++;if(marker<0)marker=now;}
          out.packets.push({id:packet,f,marked});s.pending++;
          peak=Math.max(peak,depth+1);
        }
        break;
      }
    }
    for(const out of fifo){
      if(out.head===out.packets.length)continue;
      const {id:p,f,marked}=out.packets[out.head++];
      sources[f.i].pending--;out.served++;done++;
      out.last=now+1;
      if(marked && now>=f.allowed){
        (events[now+1+feedback]??=[]).push(f);f.allowed=now+ticks(8);
      }
      if(++arrivals[Math.floor(p/ppb)]===ppb){
        ready[f.j]=(now+1)*dt;complete.push(ready[f.j]);
      }
    }
    now++;
    if(trace && now>=firstTick && now<=lastTick){
      opening.push([now*dt,(fifo[0].packets.length-fifo[0].head)*4]);
    }
    if(trace && (now%64===0||done===total)){
      const a=fifo[0], period=now-(series.at(-1)?.tick||0);
      const first=sources[0].flows[0];
      series.push({tick:now,t:now*dt,q:(a.packets.length-a.head)*4,
        input:(sent-(series.at(-1)?.sent||0))*400/period,
        src:(bySource[0]-(series.at(-1)?.count||0))*400/period,
        out:(a.served-(series.at(-1)?.served||0))*400/period,
        cap:first.rate*400,sent,count:bySource[0],served:a.served});
    }
  }
  for(const [t,name] of [[marker,'CE'],[reaction,'CNP'],[pauseAt,'Xoff'],[retryAt,'Retry']])
    if(t>=0)marks.push([t*dt,name]);
  const end=now*dt, bytes=total*P;
  return {series,opening,route,ready,marks,complete,bySource,peak:peak*4,drops,retries,cnps,ce,pauses,
    p99:complete[Math.ceil(.99*blocks)-1],end,goodput:bytes/(end*1000),
    lower:Math.max(route.reduce((v,r)=>v+r[0],0)*ppb*dt,(N-1)*c.gap+total/N*dt),
    layer:20+end+4+180+90,done,sent};
}
const api={paths,base,roof,defaults,matrix,dispatch,modes,dt,total,blocks,ppb};
if(typeof module!=='undefined')module.exports=api;
