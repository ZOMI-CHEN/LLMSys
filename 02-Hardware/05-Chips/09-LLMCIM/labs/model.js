// Each call is one BF16 projection. Decimal TFLOP/s and TB/s, times in us.
function timing(shape, m, reuse, internal, peak, reduce, cache=0) {
  const {k,n} = shape, w = 2*k*n, x = 2*m*k, y = 2*m*n, flop = 2*m*k*n;
  const io = (x+y)/4e6, read = w/(internal*1e6), compute = flop/(peak*1e6);
  const baseRead = (w*(1-cache/100)+x+y)/4e6, baseCompute = flop/1e9;
  const base = 2+Math.max(baseRead,baseCompute);
  const fixed = 6+io+Math.max(read,compute)+reduce;
  const load = w/4e6/reuse, pim = fixed+load;
  const minReuse = base>fixed ? Math.floor((w/4e6)/(base-fixed))+1 : Infinity;
  const remaining = base-pim, budget = remaining+reduce;
  return {remaining,budget,w,x,y,io,read,compute,baseRead,baseCompute,base,load,pim,minReuse,speed:base/pim};
}

// Capacity in GB, time in ms. The table is a storage choice, never a dense scan.
function memory(moe,bits,table,batch,len,cap,bw,local,sram,rate) {
  const weights=(moe?501384950784:50416609280)*bits/8e9;
  const lookup=table?80*bits/8:0;
  const state=batch*(moe?[48*576*2*len,12*128*2*len]:[16*4096*len,48*(64*128**2*4+12288*4*2)])
    .reduce((a,b)=>a+b)/1e9;
  // Independent, uniformly routed rows. Exclude both embedding lookups.
  const active=moe?256*(1-(15/16)**batch):0;
  const scan=weights-((moe?131072:248320)*6144+(moe?48*(256-active)*40108032:0))*bits/8e9;
  const hit=Math.min(1,sram/weights);
  const ext=scan*(1-hit), off=1000*ext/bw, on=1000*scan/local, math=2*batch*(scan*8/bits-(moe?48*(active-16)*40108032/1e9:0))/rate;
  const ms=Math.max(off,on,math);
  return {weights,lookup,state,active,scan,hit,ext,off,on,math,ms,tps:batch*1000/ms,
    free:cap-weights-lookup-state,knee:ext*1000/Math.max(on,math),
    need:weights*Math.max(0,1-bw*Math.max(on,math)/1000/scan)};
}

// Cyclic toy routing. Count whole cycles before the tail to keep long prompts cheap.
function experts(rows,hot,offset=0){
  const fixed=hot?4:0, pool=256-fixed, total=rows*(16-fixed);
  const start=offset*(16-fixed)%pool;
  return Array.from({length:256},(_,i)=>i<fixed?rows:
    Math.floor(total/pool)+Number((i-fixed-start+pool)%pool<total%pool));
}

// A dependency schedule in microseconds. Split by request, then issue the earliest
// ready operation across chains. Each engine owns one serial resource.
function schedule({moe,hot,batch,len,chips,engine,split,hit,fuse,link,depth},prefill){
  const d=6144, w=moe?2176:30720, seq=prefill?len:1;
  const b=split&&batch>1?batch/2:batch;
  const m=b*seq, streams=batch/b, routes=experts(m*streams,hot);
  const jobs=Array.from({length:streams},(_,s)=>{
    const tasks=[], counts=experts(m,hot,m*s), used=counts.filter(Boolean).length;
    const matrix=engine?'CIM':'AI', vec=engine?'VPU':'AI', att=engine===2?'PIM':'AI';
    // INT8 weights, BF16 activations. One traffic ledger per operator group.
    const task=(name,unit,flops,weight=0,act=0,kv=0)=>{
      const peak={AI:100,CIM:200,VPU:10,PIM:25}[unit]*1e6*chips;
      const bw=(unit==='PIM'?2:1)*1e6*chips;
      const dt=1+Math.max(flops/peak,(weight+act+kv)/bw);
      tasks.push({name,unit,dt,weight,act,kv,wire:0});
    };
    function reduce(){
      if(chips===1)return;
      const wire=2*(chips-1)/chips*m*d*2;
      tasks.push({name:'AllReduce',unit:'Link',dt:2*(chips-1)*0.5+wire/(link*1000),wire,weight:0,act:0,kv:0});
    }
    const norm=()=>task('RMSNorm',vec,4*m*d,0,4*m*d);
    function project(name,k,n){task(name,matrix,2*m*k*n,k*n,2*m*(k+n))}
    norm();
    project('Q, K, V, gate',d,18432);
    const pairs=prefill?b*len*(len+1)/2:b*len;
    // Prefill reads a KV sequence once (ideal tiled reuse). Decode appends one.
    task('RoPE + KV',vec,6*m*36*64,0,4*m*36*256,4096*m);
    task('Attention',att,pairs*32*(4*256+5),0,4*m*8192,4096*b*len);
    task('Gate',vec,5*m*8192,0,6*m*8192);
    project('O',8192,d);
    reduce();
    task('Residual',vec,m*d,0,6*m*d);
    norm();
    if(moe)project('Router',d,256);
    const copies=moe?17:1;
    const loaded=moe?1+used*(1-hit/100):1;
    // Fused SwiGLU keeps both wide branches local. Unfused writes & reads
    // U, G and their product. Fusion does not remove the vector computation.
    task('Up + Gate',matrix,4*m*copies*d*w,2*d*w*loaded,2*m*copies*(d+(fuse?0:2*w)));
    task('SiLU × Up',vec,6*m*copies*w,0,fuse?0:6*m*copies*w);
    task('Down',matrix,2*m*copies*d*w,d*w*loaded,2*m*copies*(d+(fuse?0:w)));
    reduce();
    task(moe?'Combine + residual':'Residual',vec,m*d*(2*copies-1),0,2*m*d*(copies+2));
    return {tasks,ready:0,i:0,s};
  });
  const end={}, events=[], totals={weight:0,act:0,kv:0,wire:0};
  while(true){
    let pick=null, start=Infinity;
    for(const job of jobs){
      if(job.i>=depth*job.tasks.length)continue;
      const task=job.tasks[job.i%job.tasks.length];
      const time=Math.max(job.ready,end[task.unit]||0);
      if(time<start){pick=job;start=time}
    }
    if(!pick)break;
    const op=pick.tasks[pick.i++%pick.tasks.length];
    end[op.unit]=pick.ready=start+op.dt;
    events.push({...op,start,s:pick.s});
    for(const k in totals)totals[k]+=op[k];
  }
  const us=Math.max(...Object.values(end)), tps=batch*1e6/us;
  return {us,events,totals,routes,tps,joule:tps/(40+100*chips)};
}
