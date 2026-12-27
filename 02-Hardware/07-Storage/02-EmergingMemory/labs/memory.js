// LLMSys model-spec v1.2. All storage and traffic in bytes, rates in decimal TB/s.
// Run "node check.cjs" here. No dependencies or network access required.
const Memory72 = (() => {
  const G=1e9, experts=256, k=16, layers=48;
  const expert=3*6144*2176, routed=layers*experts*expert/2;
  const reserve=8*G;
  const defaults={model:'MoE',batch:8,context:32,arch:2,eff:75,target:10,
    hot:224,bw:3.072,latency:20,use:75,window:4};
  // Eight abstract memory domains. Each tuple is [capacity GB, peak TB/s, array and interface pJ/bit].
  const h3=[36,1.1776,2,2], h4=[36,2.9952,2,1.6], h4e=[48,3.584,2,1.5];
  const dram=[32,6,1.5,0.4], sram=[12,12,0.25,0];
  const arch=[
    ['HBM3E',h3],['HBM4',h4],['HBM4E',h4e],['3D DRAM',dram],
    ['SRAM',sram],['SRAM + 3D',sram,dram]
  ];
  function workload({model,batch:B,context}) {
    const moe=model==='MoE', S=context*1024;
    const W=((moe?501384950784:50416609280)+80e9)/2;
    const table=((moe?131072:248320)*6144+80e9)/2;
    const rows=B*(6144+2048)/2;
    const coverage=moe?1-(1-k/experts)**B:0;
    const fixed=W-table-(moe?routed:0);
    const weights=fixed+rows+(moe?routed*coverage:0);
    // S cached tokens before appending. The new state can be consumed on chip.
    const main=48*576*2, index=12*128*2, kv=16*2*4*256*2;
    const recurrent=48*64*128*128*4, conv=48*12288*2;
    const state=B*(moe?(S+1)*(main+index):(S+1)*kv+recurrent+4*conv);
    const read=B*(moe?Math.min(2048,S)*main+S*index:S*kv+recurrent+3*conv);
    const write=B*(moe?main+index:kv+recurrent+conv);
    const D=weights+read+write;
    return {W,table,rows,coverage,fixed,weights,state,read,write,D,C:W+state+reserve};
  }
  function system(p) {
    const w=workload(p), [name,...tiers]=arch[p.arch];
    const cap=tiers.reduce((sum,t)=>sum+t[0],0)*8*G;
    // Independent paths with capacity-proportional striping, including states.
    const paths=tiers.map(([size,rate,array,io])=>{
      const bytes=w.D*(size*8*G/cap), bw=8*rate*p.eff/100;
      return {bytes,bw,ms:bytes/G/bw,array,io};
    });
    const bw=Math.min(...paths.map(t=>t.bw*w.D/t.bytes));
    const ms=w.D/G/bw;
    const energy=['array','io'].map(key=>paths.reduce((a,t)=>a+8*t.bytes*t[key]*1e-12,0));
    energy.push(8*w.D*0.1e-12);
    return {...w,name,cap,bw,ms,paths,energy,fit:w.C<=cap};
  }
  const H=320*G, tier=512*2**30, localBW=24;
  function hybrid(p) {
    const w=workload({...p,model:'MoE'});
    const cold=routed*(1-p.hot/experts), fetch=cold*w.coverage;
    const local=(w.D-fetch)/G/localBW;
    const hide=Math.min(local,p.window);
    function compare(name,cap,remote,bw,us,util) {
      const slow=remote?fetch:0, away=remote?cold:0;
      const start=slow>0?layers*us/1000:0;
      const transfer=slow?slow/G/(bw*util):0;
      const service=start+transfer, base=remote?local:w.D/G/localBW;
      const overlap=Math.min(hide,service), exposed=service-overlap;
      const ms=base+exposed, need=w.C-away;
      return {name,need,away,cap,fit:need<=H&&away<=cap,base,start,transfer,service,overlap,exposed,ms};
    }
    const all=compare('全 HBM',0,false,0,0,1);
    const host=compare('host DRAM',tier,true,0.128,2,1);
    const flash=compare('HBF',tier,true,p.bw,p.latency,p.use/100);
    const minRate=budget=>!fetch?0:budget>flash.start?fetch/G/(budget-flash.start)/(p.use/100):Infinity;
    // Target and crossover are timing-only; feasibility is reported separately.
    const goal=local>p.target?Infinity:minRate(p.target-local+hide);
    const parity=minRate(all.ms-local+hide);
    const required=Math.max(0,w.C-H);
    const maxHot=Math.min(256,Math.floor(256*(1-required/routed)));
    return {...w,cold,fetch,local,hide,all,host,flash,goal,parity,maxHot};
  }
  return {G,defaults,arch,workload,system,hybrid,expert,routed,reserve,H,tier,localBW};
})();
if(typeof module!=='undefined') module.exports=Memory72;
