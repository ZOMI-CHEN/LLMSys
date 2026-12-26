'use strict';
const fs=require('node:fs');
const path=require('node:path');
const m=require('./model.js');
const config=JSON.parse(fs.readFileSync(path.join(__dirname,'../../../../configs/llmsys-500b-a40.yaml'),'utf8'));
const {name,hidden_size,layers,ffn:{top_k,routed_experts,shared_experts}}=config;
const spec={name,hidden_size,layers,ffn:{top_k,routed_experts,shared_experts}};
const payload='const spec = '+JSON.stringify(spec)+';\n';
const file=path.join(__dirname,'spec.js');
if(require.main===module){
  const [kind,arg='{}']=process.argv.slice(2);
  if(kind==='refresh') fs.writeFileSync(file,payload);
  else if(kind==='topology'){
    const f=require('./topology'),p={...f.defaults,...JSON.parse(arg)};
    if(!f.sizes.includes(p.n)||![1,2,3].includes(p.k)||![1,3].includes(p.stride)||
       ![0,1].includes(p.pattern)||!(p.hot>=0&&p.hot<=100&&p.q>0&&p.q<=400&&p.setup>=0&&p.tokens>0&&p.compute>0))
      throw Error('Invalid topology parameters');
    console.log(JSON.stringify({spec,p,...f.run(p,spec)}));
    for(const [metric,rows] of Object.entries(f.sweep(p,spec)))
      for(const [x,eps,central,distributed] of rows)console.log(JSON.stringify({metric,x,eps,central,distributed}));
  }else if(kind==='power'){
    const p={...m.powerDefaults,...JSON.parse(arg)};
    console.log(JSON.stringify({p,result:m.power(p)}));
    for(let ports=0;ports<=256;ports+=4){
      const budget=ports*8;
      console.log(JSON.stringify({ports,budget,rows:m.power({...p,ports,budget})}));
    }
  }else if(kind==='network'){
    const p={...m.defaults,...JSON.parse(arg)}, n=m.network(p,spec);
    console.log(JSON.stringify({spec,p,...n}));
    for(let rounds=1;rounds<=64;rounds*=2)
      for(const setup of [0,1,5,10,20,40]){
        const x=m.network({...p,rounds,setup},spec);
        console.log(JSON.stringify({rounds,setup,gb:x.gb,paths:x.paths,speedup:x.gain(rounds,setup)}));
      }
  }else throw Error('Use topology, power, network or refresh');
}
module.exports={spec,payload,file};
