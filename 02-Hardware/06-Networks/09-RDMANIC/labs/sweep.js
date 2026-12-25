importScripts('model.js');
let last='',data;
onmessage=({data:c})=>{
  const key=[c.sources,c.gap,c.delay,c.mark,c.buffer].join('/');
  if(key!==last){
    data=modes.map((_,mode)=>Array.from({length:9},(_,skew)=>
      [25+skew*9.375,dispatch({...c,mode,skew},false).p99]));
    last=key;
  }
  postMessage({key,data});
};
