// Decimal MB, GB, ms for batches, seconds for checkpoints. No external dependencies.
const Storage74 = (() => {
  const inputDefaults={kind:1,scale:4,loader:0,local:25,region:60,bandwidth:800,wire:4000,tail:1,depth:1}
  const nodes=[128,256,512,1024,1280,2048]
  const profiles=[
    {name:'文本 · Token ID',mb:4,host:4,decode:4},
    {name:'图像 · JPEG',mb:64,host:192,decode:112},
    {name:'视频 · 压缩片段',mb:128,host:512,decode:480},
    {name:'视频 · 离线 Latent',mb:32,host:32,decode:8}
  ]
  // Steady-state throughput floor plus a binary shock on the slowest reader.
  // All branches are provisioned independently. A prefetched batch buys 50 ms of slack.
  function feed(p){
    const n=nodes[p.scale], {mb,host,decode}=profiles[p.kind]
    const misses=n*(1-p.local/100), cold=misses*(1-p.region/100)
    const stages={
      '容量层':cold*mb/p.bandwidth,'区域出口':misses*mb/2000,
      '解码':decode/(p.loader?12:4),'服务池出口':p.loader?n*host/p.wire:0,
      'H2D':host/24,'计算':50
    }
    const floor=Math.max(...Object.values(stages))
    const prob=-Math.expm1(n*Math.log1p(-cold/n*p.tail/1000))
    const extra=Math.max(0,90-50*p.depth)
    const step=floor+extra*prob
    const tailP99=prob>0.01?extra:0
    return {n,stages,floor,prob,step,wait:step-50,tailP99,p99:floor+tailP99,
      regionalHits:(misses-cold)*mb/50,
      busy:50/step,remote:cold*mb/50,actual:cold*mb/step,regional:misses*mb/50,
      delivery:p.loader?n*host/50:0,buffer:p.depth*host}
  }

  const saveDefaults={model:1,scope:0,write:100,period:10,dram:8000,mtbf:4,read:200,pool:140,demand:60,protect:50,isolated:0}
  const models=[
    {name:'LLMSys-50B Dense',budget:50,exact:50.416609280,layers:'64 层 · GDN / GQA · Dense FFN'},
    {name:'LLMSys-500B-A40 MoE',budget:500,exact:501.384950784,layers:'48 层 · DSA · 256 选 16 + 1 共享专家'}
  ]
  function size(p){
    const m=models[p.model]
    return 14*(p.scope===0?m.budget:m.exact+(p.scope===2?80:0))
  }
  function save(p,mode=1,D=size(p)){
    const I=p.period*60,M=p.mtbf*3600,spill=Math.max(0,D-p.dram)
    const fallback=mode===1 && spill>0, sync=mode===0 || fallback
    // A fixed QoS allocation is held through publication or a blocked boundary.
    const reserve=sync?0:p.demand*p.protect/100
    const bw=p.isolated?p.write:Math.min(p.write,p.pool-reserve)
    const input=sync?0:p.isolated?p.demand:Math.min(p.demand,p.pool-bw)
    const stage=sync?0:D/1000+spill/400, write=D/bw, publish=1
    const drain=write+publish, rate=input/p.demand
    const next=Math.min(I,rate*drain), pause=drain-next/(rate||1)
    const first=I+stage+drain, cycle=stage+drain+I-next
    const restore=30+D/p.read
    // Exponential run length. First durable save occurs later than steady-state saves.
    const efficiency=I*Math.exp(-first/M)/(-Math.expm1(-cycle/M))/(M+restore)
    const lossAt=t=>I+Math.min(I,rate*t)
    return {D,I,bw,input,stage,write,drain,first,cycle,restore,efficiency,next,pause,
      spill:sync?0:spill,fallback,sync,rate,
      failures:[
        ['暂存中',sync?null:I],['写到一半',lossAt(write/2)],
        ['发布前',lossAt(drain)],['发布后',next]
      ]}
  }
  return {nodes,profiles,inputDefaults,feed,models,saveDefaults,size,save}
})()
if(typeof module!=='undefined') module.exports=Storage74
