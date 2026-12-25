// Export reproducible data to stdout without changing the book tree.
const M=require('./network');
const [lab,seedText='68',phase='dispatch',layout='grouped',delayText='2']=process.argv.slice(2);
const seed=Number(seedText),delay=Number(delayText);
if(lab==='transfer'){
  console.log('protocol,rate_Gbps,mtu_B,payload_B,packets,wire_B,serial_us,total_us,effective_GBps,fixed_us,payload_us,overhead_us');
  for(const rate of [400,800]) for(const mtu of [1024,2048,4096]) for(const size of M.messages){
    ['IB','RoCEv2','UET'].forEach((name,i)=>{
      const a=M.transfer({rate,mtu,size,eff:95,nic:2,fabric:1,extra:0},i);
      console.log([name,rate,mtu,size,a.n,a.wire,a.serial,a.time,a.bw,a.fixed,a.payload,a.overhead].join(','));
    });
  }
} else if(lab==='injection'){
  console.log('protocol,rate_Gbps,nics,blocks,block_B,rounds,last_nics,peak_GBps,effective_GBps,total_us');
  for(const rate of [400,800]) for(const count of M.nicCounts) for(const size of M.messages){
    ['IB','RoCEv2','UET'].forEach((name,i)=>{
      const a=M.injection({count,rate,mtu:4096,size,eff:95,nic:2,fabric:1,extra:0},i);
      console.log([name,rate,count,a.blocks,size,a.rounds,a.last,a.peak,a.bw,a.time].join(','));
    });
  }
} else if(lab==='routing' && Number.isInteger(seed) && seed>=63 && seed<=73 &&
    ['dispatch','combine'].includes(phase) && ['grouped','striped'].includes(layout) &&
    Number.isInteger(delay) && delay>=0 && delay<=20) {
  const options={seed,combine:phase==='combine',stripe:layout==='striped',delay};
  const sweep=M.sweep(options).map(({matrix,routes,counts,stats},h)=>({
    h,matrix_B:[...matrix],tokenExperts:routes,expertHits:[...counts],
    strategies:stats.map(({loads,util,access,fabric,total,p99,bw,fct},i)=>({
      name:['ECMP','4QP','Adaptive','Spray'][i],access_us:access,fabric_us:fabric,
      total_us:total,p99_us:p99,goodput_GBps:bw,link_B:[...loads],utilization:[...util],sortedFCT_us:fct
    }))
  }));
  console.log(JSON.stringify({spec:M.spec,options,sweep}));
} else {
  console.error('node replay.js transfer | injection | routing [63..73] [dispatch|combine] [grouped|striped] [0..20]');
  process.exitCode=1;
}
