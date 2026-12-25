'use strict';
// node replay.js > results.csv
const {base,mix,sizes,build,simulate,service,training,physical}=require('./model.js');
const row=(...cells)=>console.log(cells.join(','));
row('study','parameters','metric','value','unit');
for(const k of [32,64,128]) for(const r of [1,2,4]) for(const n of sizes){
  const v=build({...base,n,r,k}), param='k='+k+' r='+r+' n='+n;
  if(!v.ok){row('fabric',param,'limit',v.max,'NIC');continue;}
  for(const key of ['tier','leaf','spine','core','links','used','switches','avg','worst'])
    row('fabric',param,key,v[key],['avg','worst'].includes(key)?'hops':'count');
}
for(const work of [0,1,2,3]) for(const fab of [0,1,2]) for(const r of [1,2,4]){
  const names=work===0?['inj']:work===1?['inj','skew','local']:['inj','rotate','burst','len'];
  for(const key of names){
    const vals={local:[10,20,30,45,60,90,120,150,200,300,450],burst:[1,2,3,4,5,6,7,8,12,16],
      len:[1024,2048,4096,8192,16384,32768,65536,131072]}[key] || Array.from({length:21},(_,i)=>5*i);
    for(const value of vals){
      if(key==='inj'&&!value)continue;
      const p={...mix,work,fab,r,[key]:value}, v=simulate(p);
      const tag='work='+work+' fab='+fab+' r='+r+' '+key+'='+value;
      row('traffic',tag,'duration',v.time*1000,'ms');
      row('traffic',tag,'payload',v.bw,'GB/s');
      if(work>=2){
        const m=service(p,v.time);
        row('traffic',tag,'goodput',m.stable?m.good/m.period:'unstable','req/s');
      }
    }
  }
}
for(const n of [1024,2048,4096,8192,16384]) for(const rate of [22.5,45]){
  const {step,efficiency}=training(n,rate);
  row('training','n='+n+' GB/s='+rate,'step',step,'s');
  row('training','n='+n+' GB/s='+rate,'efficiency_vs_1024_at_45',efficiency,'ratio');
}
// Physical graph metrics use link hops, including both access links.
for(const t of [0,1,2,3,4,5,6])for(const n of sizes){
  const options=t<=3?[32,64,128].flatMap(k=>[1,2,4].map(r=>({k,r}))):
    t<=5?[2,3].map(dim=>({dim})):[4,8,16,32].map(group=>({group}));
  for(const opt of options){
    const v=physical({...opt,t,n});
    const key='t='+t+' n='+n+' '+Object.entries(opt).map(kv=>kv.join('=')).join(' ');
    if(!v.ok){row('physical',key,'feasible',0,'boolean');continue;}
    for(const k of ['devices','ports','links','portsPer','linksPer','avgLinks','diameter','cut','cutTb'])
      row('physical',key,k,v[k],({portsPer:'ports/endpoint',linksPer:'links/endpoint',
        avgLinks:'links',diameter:'links',cutTb:'Tb/s'})[k]||'count');
  }
}
