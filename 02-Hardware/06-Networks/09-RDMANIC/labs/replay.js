'use strict';
// JSON lines to stdout. Supply a JSON object to replace default settings.
const {paths,base,roof,defaults,dispatch,modes}=require('./model');
const exp=process.argv[2]||'dispatch';
const spec=JSON.parse(process.argv[3]||'{}');
const emit=o=>console.log(JSON.stringify(o));
if(exp==='roof'){
  for(let k=6;k<=23;k++)paths.forEach(({name},i)=>{
    const c={...base,bytes:2**k,...spec};
    if(spec.bytes===undefined || spec.bytes===2**k)emit({c,name,...roof(c,i)});
  });
}else if(exp==='dispatch'){
  modes.forEach((name,mode)=>{
    if(spec.mode!==undefined && spec.mode!==mode)return;
    const c={...defaults,mode,...spec};
    const {complete,series,opening,...summary}=dispatch(c);
    emit({c,name,summary,complete,series,opening});
  });
}else throw Error('use roof or dispatch');
