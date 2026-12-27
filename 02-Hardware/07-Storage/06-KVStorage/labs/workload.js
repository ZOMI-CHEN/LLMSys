// Binary tensor sizes, decimal bytes/s. The two studies use different models.
const Work = (() => {
  const MB=2**20;
  function batch(model,b,s,ms) {
    const dense=model==='dense', index=model==='full'?12:3;
    const experts=256*(1-(15/16)**b);
    // One BF16 copy of each touched row/matrix; V1.2 table itself is on host.
    // Disabling index sharing adds 36 independent indexer parameter sets.
    const params=dense?50416609280:501384950784+(model==='full'?36*9371904:0);
    const fixed=params-(dense?248320:131072)*6144+b*6144;
    const weights=2*(fixed-(dense?0:48*(256-experts)*40108032));
    const state=b*(dense?s*65536+196.5*MB:s*(54+index)*1024);
    const history=b*(dense?s*65536:(54*Math.min(s,2048)+s*index)*1024);
    const read=history+(dense?b*196.5*MB:0);
    const write=b*(dense?65536+192*MB+48*12288*2:(54+index)*1024);
    return {weights,state,history,read,write,rate:read/1e6/ms,experts};
  }
  // Active payload only. One independent history per query, no page padding.
  // Index keys and recurrent state stay local. Miss rate is a trace input.
  function residency(model,b,s,percent=25,hit=75) {
    const dense=model==='dense', main=dense?65536:54*1024;
    const fixed=batch(model,b,s,20).state-b*s*main;
    const selected=dense?s:Math.min(s,2048);
    const slots=Math.max(dense?1:selected,Math.ceil(s*percent/100));
    const misses=dense?s-slots:slots===s?0:selected*(1-hit/100);
    const raw=b*s*main;
    return [
      {hbm:fixed+raw,host:0,h2d:0,d2h:0},
      {hbm:fixed+raw/2,host:0,h2d:0,d2h:0},
      {hbm:fixed+b*slots*main,host:raw,h2d:b*misses*main,d2h:b*main,slots,selected}
    ];
  }
  const modes=['BF16 回填','压缩回填','完全重算','并行加载与重算'];
  const configs=[
    {name:'单卡',tp:1,groups:1,copies:1,cap:4},
    {name:'节点',tp:4,groups:1,copies:1,cap:32},
    {name:'集群',tp:4,groups:3,copies:64,cap:64}
  ];
  const loads=[.25,.5,1,1.5,2,2.5,3,4,5,6,8], batches=[1,2,4,8,16,24,32,48,64];
  const defaults={load:2,limit:64,hbw:1000,net:96,target:20,first:600,mode:0,ratio:2,unpack:4,shareIO:90};
  // Illustrative 7B GQA, 32 layers, 8 KV heads x 128. One input per output.
  const token=32*2*8*128*2, output=128;
  function step(tp,b,p,age=0) {
    const bytes=7e9+b*(8192+age+1)*token;
    const memory=bytes/(1e6*p.hbw*(tp===1?1:3.2));
    const compute=16e9*b/(1e9*80*tp);
    return (tp===1?.45:1.2)+Math.max(memory,compute);
  }
  // A fixed-rate (open) trace. A cluster consists of identical sharded cells.
  // Prefix fetches and PD transfers share a FIFO. Merge both issue streams.
  // One cell. The prefix is available in the specified stored format.
  // Recompute early chunks in order while the suffix loads from storage.
  function plan(p){
    const load=[1,1,0,p.shareIO/100][p.mode];
    const bytes=7168*token*load/(p.mode===1?p.ratio:1);
    const replay=112*(1-load), unpack=p.mode===1?p.unpack:0;
    const transfer=bytes/1e6/p.net;
    return {bytes,transfer,replay,unpack,critical:Math.max(transfer,replay)+unpack};
  }
  function prepare(arr,p){
    let io=0,pre=0,i=0,j=0;
    const done=[],ready=[],q=plan(p);
    while(j<arr.length) {
      if(i<arr.length && (j>=done.length || arr[i]<done[j])){
        const t=arr[i++];
        const fetch=q.bytes?(io=Math.max(t,io)+q.transfer):t;
        // A single FCFS worker performs replay, any unpack, then the new 1K.
        pre=Math.max(Math.max(pre,t)+q.replay,fetch)+q.unpack+16;
        done.push(pre);
      }else{
        io=Math.max(io,done[j++])+8192*token/1e6/p.net;
        ready.push(io);
      }
    }
    return ready;
  }
  function compare(p=defaults) {
    return modes.map((_,mode)=>{
      const q={...p,mode};
      return {...plan(q),...run(2,q)};
    });
  }
  function run(idx,p=defaults,count=640){
    const {tp,groups,copies,cap}=configs[idx], limit=Math.min(p.limit,cap);
    const devices=tp*(idx===2?groups+1:1), gpus=devices*copies;
    const gap=1000/(p.load*devices);
    const arr=Array.from({length:count},(_,i)=>i*gap);
    let io=0;
    const ready=idx===2?prepare(arr,p):arr.map(t=>{
      if(idx===0)return t;
      io=Math.max(t,io)+7168*token/48e6;
      return io;
    });
    let end=0,steps=0,issued=0,maxB=0;
    const samples=[];
    for(let g=0;g<groups;g++){
      let t=0,next=g,left=0,active=[];
      while(next<count || active.length){
        if(!active.length)t=Math.max(t,ready[next]);
        if(idx===2){
          while(next<count && ready[next]<=t && active.length<limit){
            active.push({id:next,age:0});next+=groups;
          }
        }else if(next<count && ready[next]<=t && active.length<limit){
          // One 4 ms prefill chunk between decode steps, multiple when idle.
          if(!left)left=64/tp;
          t+=4;left-=4;
          if(!left)active.push({id:next++,age:0});
        }
        if(!active.length)continue;
        const b=active.length;
        const age=active.reduce((v,r)=>v+r.age,0)/b;
        t+=step(tp,b,p,age);
        steps++;issued+=b;maxB=Math.max(maxB,b);
        active=active.filter(r=>{
          if(!r.age)r.first=t;
          if(++r.age<output)return true;
          samples.push({ttft:r.first-arr[r.id],tpot:(t-r.first)/(output-1)});
          return false;
        });
      }
      end=Math.max(end,t);
    }
    const good=samples.filter(r=>r.ttft<=p.first && r.tpot<=p.target).length;
    const percentile=k=>samples.map(r=>r[k]).sort((a,b)=>a-b)[Math.ceil(.99*count)-1];
    const gp=good*copies*1000/end;
    return {gpus,limit,count,issued,maxB,mean:issued/steps,end,good,gp,
      offered:p.load*gpus,per:gp/gpus,tokens:gp*output/gpus,
      p99:percentile('ttft'),tail:percentile('tpot')};
  }
  function sweep(p=defaults){
    return configs.map((c,i)=>loads.map(load=>run(i,{...p,load})));
  }
  return {batch,residency,modes,plan,compare,configs,loads,batches,defaults,step,prepare,run,sweep,output};
})();
if(typeof module!=='undefined'){
  module.exports=Work;
  if(require.main===module) {
    const batch32K=['dense','moe','full'].map(model=>({model,
      points:[1,4,16,64,128].map(b=>({b,...Work.batch(model,b,32768,20)}))}));
    const limits=[48,64].map(limit=>Work.run(2,{...Work.defaults,limit,net:192,load:4}));
    console.log(JSON.stringify({batch32K,inputs:Work.defaults,loads:Work.loads,
      systems:Work.sweep(),limits,residency:Work.residency("moe",64,32768),routes:Work.compare()},null,2));
  }
}
