// Units: B, GB/s (decimal), µs. Every edge is directional. Parallel links
// to one switch are bundled; each carries the same fraction of the load.
const NV = (() => {
  const m = typeof module === 'undefined' ? model : require('./model.js');
  const systems = [
    {id:'DGX-1', n:8, links:4, rate:20, image:'cube'},
    {id:'DGX-2', n:16, links:6, rate:25, planes:[1,1,1,1,1,1], image:'boards'},
    {id:'HGX H100', n:8, links:18, rate:25, planes:[5,4,4,5], image:'hopper'},
    {id:'GB300 NVL72', n:72, links:18, rate:50, planes:Array(18).fill(1), image:'gb300-plane',ext:'webp'},
    {id:'DGX A100', n:8, links:12, rate:25, planes:Array(6).fill(2), image:'ampere'},
    {id:'Rubin NVL72', n:72, links:36, rate:1500/36, planes:Array(36).fill(1), image:'rubin-fabric',ext:'webp'}
  ];
  const matrix = n => Array.from({length:n},()=>Array(n).fill(0));
  const sum = a => a.reduce((x,y)=>x+y,0);
  const time = (bytes,rate) => bytes/(1000*rate);
  function topology(index,fixed) {
    const s=systems[index], B=fixed?80:s.rate*s.links, b=B/s.links;
    const edges=new Map(), routes=matrix(s.n), pairs=matrix(s.n), hops=[0,0,0,0];
    const edge=(src,dst,width=1)=>{
      const key=src+' → '+dst;
      if (!edges.has(key)) edges.set(key,{key,width,cap:width*b,delay:.05});
      return edges.get(key);
    };
    for(let i=0;i<s.n;i++) for(let j=0;j<s.n;j++) {
      if (i===j) continue;
      const x='G'+i, y='G'+j, a=i>>3, c=j>>3;
      if (!index) {
        if ((i>>2)!==(j>>2) && (i^j)!==4) {hops[3]++;continue;}
        routes[i][j]=[{part:1,path:[edge(x,y)]}];
      } else {
        routes[i][j]=s.planes.map((width,p)=>{
          const A=index===1?'S'+a+'.'+p:'S'+p;
          const C=index===1?'S'+c+'.'+p:A;
          const path=[edge(x,A,width)];
          if (A!==C) path.push(edge(A,C,8));
          path.push(edge(C,y,width));
          return {part:width/s.links,path};
        });
      }
      const r=routes[i][j];
      hops[r[0].path.length-1]++;
      pairs[i][j]=Math.min(B,...r.flatMap(({part,path})=>path.map(e=>e.cap/part)));
    }
    // Minimum balanced cut of the cube is the four edges between its K4s.
    // The other three systems sustain a full permutation across the halves.
    const cut=index===0?4*b:s.n/2*B;
    return {s,B,b,edges,routes,pairs,hops,cut};
  }
  function read(g,dst,pattern,Q,rtt) {
    const {s,B,routes}=g, flows=[], loads=new Map();
    for(let i=0;i<s.n;i++){
      if(i===dst || (pattern===0 && i!==0)) continue;
      if(routes[i][dst]) flows.push([i,dst]);
    }
    if (pattern===2) {
      flows.length=0;
      for(let i=0;i<s.n;i++) flows.push([i,(i+s.n/2)%s.n]);
    }
    if (!flows.length) return null;
    const add=(key,cap,part)=>loads.set(key,{cap,weight:(loads.get(key)?.weight||0)+part});
    let delay=0;
    for (const [i,j] of flows) {
      add('G'+i+' TX',B,1);add('G'+j+' RX',B,1);
      for(const {part,path} of routes[i][j]){
        for(const e of path) add(e.key,e.cap,part);
        delay=Math.max(delay,sum(path.map(e=>e.delay)));
      }
    }
    const [key,lim]=[...loads].sort((a,b)=>a[1].cap/a[1].weight-b[1].cap/b[1].weight)[0];
    const path=lim.cap/lim.weight, win=Q*4096/(rtt*1000), rate=Math.min(path,win);
    const alpha=.9+2*delay;
    return {flows,key,path,win,rate,alpha,need:Math.ceil(path*1000*rtt/4096-1e-10),
      bandwidth:bytes=>bytes/(1000*(alpha+time(bytes,rate)))};
  }

  // Same global token IDs at every EP. Consecutive complete blocks of E
  // tokens rotate a permutation of the experts. Hot tokens force experts
  // 0..3, then fill the remaining distinct slots in the original order.
  function experts(t,hot,tokens=m.E) {
    const period=Math.min(tokens,m.E);
    const list=[];
    if ((t%period)*100<hot*period) {
      for(let e=0;e<4;e++) list.push(e);
    }
    for(let q=0;list.length<m.K;q++){
      const e=(t*73+17*q)%m.E;
      if(!list.includes(e)) list.push(e);
    }
    return list;
  }
  function traffic({ep,tokens,hot,merge,precision}) {
    if(m.E%ep || tokens%ep) throw Error('Invalid expert or token partition');
    const dispatch=matrix(ep), combine=matrix(ep), count=Array(ep).fill(0);
    const ds=m.H*(precision?m.fp8:m.bf16), cs=m.H*m.bf16;
    let local=0, copies=0;
    for(let t=0;t<tokens;t++){
      const i=Math.floor(t*ep/tokens), seen=new Set();
      for(const e of experts(t,hot,tokens)){
        const j=Math.floor(e*ep/m.E);
        count[j]++;
        if(i===j){local++;continue;}
        if(merge && seen.has(j)) continue;
        seen.add(j); copies++;
        dispatch[i][j]+=ds; combine[j][i]+=cs;
      }
    }
    return {dispatch,combine,count,copies,local,ds,cs};
  }
  // A striped endpoint uses every plane. Fold identical lanes only after
  // assigning directed loads; grouping by endpoint is exact under striping.
  function stage(M,B,gate,planes) {
    const n=M.length, tx=M.map(sum),rx=Array(n).fill(0);
    const up=Array(n/8).fill(0),down=up.slice();
    for(let i=0;i<n;i++)for(let j=0;j<n;j++){
      const d=M[i][j]; rx[j]+=d;
      if((i>>3)!==(j>>3)){up[i>>3]+=d; down[j>>3]+=d;}
    }
    const peak=(a,b,capacity,label1,label2)=>{
      const bytes=Math.max(...a,...b);
      const key=a.includes(bytes)?label1+a.indexOf(bytes):label2+b.indexOf(bytes);
      return {bytes,key,us:time(bytes,capacity)};
    };
    const port=peak(tx,rx,B,'TX G','RX G'), bridge=peak(up,down,gate,'OUT D','IN D');
    // Per-lane time equals the time of the whole bundle; planes are equal
    // link stripes, not necessarily distinct ASICs on an eight-GPU board.
    return {tx,rx,up,down,total:sum(tx),cross:sum(up),port,bridge,
      laneBytes:port.bytes/planes,laneRate:B/planes,
      single:port.us,split:Math.max(port.us,bridge.us),
      threshold:port.bytes?B*bridge.bytes/port.bytes:0};
  }
  const specs = [
    {name:'NVLink 4',B:450,links:18},
    {name:'NVLink 5',B:900,links:18},
    {name:'NVLink 6 · 3.0 TB/s',B:1500,links:36},
    {name:'NVLink 6 · 3.6 TB/s',B:1800,links:36}
  ];
  function evaluate(p,T=traffic(p)){
    const spec=specs[p.gen],B=spec.B*p.util/100;
    const d=stage(T.dispatch,B,p.gate,spec.links), c=stage(T.combine,B,p.gate,spec.links);
    const compute=6*m.H*m.D*Math.max(...T.count)/(p.tf*1e6);
    // One startup per collective, independent of its number of peers.
    const startup=p.alpha??0, single=d.single+c.single, split=d.split+c.split;
    const active=T.dispatch.flat().filter(x=>x>0).length;
    const singleTime=single+2*startup, splitTime=split+2*startup;
    const singleLayer=singleTime+compute, splitLayer=splitTime+compute;
    return {T,d,c,B,compute,single,split,meanBytes:active?d.total/active:0,
      singleTime,splitTime,singleLayer,splitLayer,
      commRatio:splitTime/singleTime,layerRatio:splitLayer/singleLayer,
      kneeBytes:startup*1000*B,
      threshold:Math.max(d.threshold,c.threshold)};
  }
  return {m,systems,topology,read,traffic,stage,evaluate,experts,specs,sum};
})();
if (typeof module!=='undefined') module.exports=NV;
