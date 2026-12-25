// Shared by the two browser labs and the Node.js verification program.
// Bytes, microseconds and decimal GB/s. Frozen LLMSys V1.2 subset checked in verify.py.
const Network = (() => {
  const spec = {layers:48, latent:512, rope:64, group:4, index:128, d:6144, E:256, k:16, b:2};
  const kv = (spec.latent+spec.rope+spec.index/spec.group)*spec.layers*spec.b;
  const messages = [...Array.from({length:19},(_,i)=>256*2**i),kv,kv*16,kv*1024].sort((a,b)=>a-b);
  const formats = [
    [['LRH',8],['BTH',12],['RETH',16],['ICRC',4],['VCRC',2]],
    [['MAC',14],['IPv4',20],['UDP',8],['BTH',12],['RETH',16],['ICRC',4],['FCS',4],['PRE + IFG',20]],
    [['MAC',14],['IPv4',20],['UDP',8],['PDS',12],['SES',44],['FCS',4],['PRE + IFG',20]]
  ];
  function transfer({size,mtu,extra,rate,eff,nic,fabric},protocol) {
    const n = Math.ceil(size/mtu), fields=formats[protocol];
    const first = protocol===2 ? 0 : 16;
    const repeated = fields.reduce((a,[,bytes])=>a+bytes,extra)-first;
    const wire = size+n*repeated+first;
    const capacity = rate/8*1000*eff/100;
    const fixed = nic+fabric, serial=wire/capacity, time=fixed+serial;
    const payload=size/capacity, overhead=(wire-size)/capacity;
    return {n,wire,first,repeated,fixed,payload,overhead,serial,time,bw:size/time/1000,
      limit:capacity/1000*mtu/(mtu+repeated),share:size/wire,
      firstData:Math.min(size,mtu),tail:size-(n-1)*mtu};
  }
  // Each independent NIC pair sends whole blocks sequentially. No shared bottleneck.
  const nicCounts=[1,2,4,8,16,18,24,32,36,72];
  function injection(c,protocol) {
    const count=c.count, blocks=32;
    const rounds=Math.ceil(blocks/count), active=Math.min(blocks,count);
    const last=blocks-(rounds-1)*count;
    const time=rounds*transfer(c,protocol).time;
    const bytes=blocks*c.size, peak=count*c.rate/8;
    return {blocks,rounds,active,last,time,bytes,peak,bw:bytes/time/1000};
  }
  // Smallest tested size where bottleneck serialization reaches the fixed cost.
  function crossover(c,p) {
    return messages.find(size=>transfer({...c,size},p).serial>=c.nic+c.fabric);
  }

  const N=32, tokens=32, unit=spec.d*spec.b, block=4096, speed=50000;
  function hash(x) {
    x=Math.imul(x^(x>>>16),0x7feb352d);
    x=Math.imul(x^(x>>>15),0x846ca68b);
    return (x^(x>>>16))>>>0;
  }
  function placement(e,stripe) {return stripe ? e%N : Math.floor(e/8);}
  // Sample without replacement from eligible experts. Reuse scores across the sweep.
  function candidates(seed) {
    return Array.from({length:N*tokens},(_,i)=>{
      const scores=Array.from({length:spec.E},(_,e)=>hash((seed*65537+i)*spec.E+e));
      const eligible=Array.from(scores.keys()).filter(e=>placement(e,false)!==Math.floor(i/tokens) && placement(e,true)!==Math.floor(i/tokens));
      eligible.sort((a,b)=>scores[b]-scores[a]);
      return {all:eligible.slice(0,spec.k),hot:eligible.filter(e=>e<8)};
    });
  }
  function traffic(pool,h,stripe,combine) {
    const matrix=new Uint32Array(N*N), counts=new Uint32Array(spec.E), routes=[];
    pool.forEach(({all,hot},i)=>{
      const src=Math.floor(i/tokens);
      const chosen=hot.slice(0,h);
      for(const e of all) {
        if(chosen.length===spec.k) break;
        if(!chosen.includes(e)) chosen.push(e);
      }
      routes.push(chosen);
      for(const e of chosen) {
        const dst=placement(e,stripe);
        counts[e]++;
        matrix[combine ? dst*N+src : src*N+dst]+=unit;
      }
    });
    return {matrix,counts,routes};
  }
  // Directed links 0..31 TX, 32..63 RX, 64..95 leaf->spine, 96..127 spine->leaf.
  function allocate(matrix,policy,seed) {
    const loads=new Float64Array(128), flows=[], parts=[];
    matrix.forEach((bytes,id)=>{
      if(bytes) flows.push({id,bytes,finish:0});
    });
    flows.sort((a,b)=>b.bytes-a.bytes || a.id-b.id);
    for(const f of flows) {
      const s=f.id>>5,d=f.id%N,a=s>>2,b=d>>2, packets=f.bytes/block;
      const splits=[0,0,0,0], salt=hash(seed*1024+f.id);
      const up=p=>64+4*a+p,down=p=>96+4*b+p;
      if(a===b) splits[0]=packets;
      else if(policy===0) splits[salt%4]=packets;
      else if(policy===1) {
        for(let q=0;q<4;q++) splits[hash(salt+q)%4]+=Math.floor((packets+3-q)/4);
      } else if(policy===2) {
        let best=Infinity, path=0;
        for(let q=0;q<4;q++) {
          const p=(salt+q)%4, score=Math.max(loads[up(p)],loads[down(p)]);
          if(score<best) {best=score;path=p;}
        }
        splits[path]=packets;
      } else {
        for(let q=0;q<4;q++) splits[(salt+q)%4]=Math.floor((packets+3-q)/4);
      }
      f.fanout=splits.filter(Boolean).length;
      splits.forEach((num,p)=>{
        if(!num) return;
        const links=[s,N+d];
        if(a!==b) links.push(up(p),down(p));
        const left=num*block;
        for(const link of links) loads[link]+=left;
        parts.push({f,left,links,weight:num/packets});
      });
    }
    return {flows,loads,parts};
  }
  // Fluid paths share capacity in proportion to initial split weights. Refresh every dt.
  // Capacity freed mid-slot is available at the next tick; finish interpolated within slot.
  function simulate(matrix,policy,seed,delay,dt=1) {
    const {flows,loads,parts}=allocate(matrix,policy,seed);
    const demand=new Float64Array(128);
    let t=0, active=parts.length;
    while(active) {
      demand.fill(0);
      for(let j=0;j<active;j++) {
        const p=parts[j];
        for(const l of p.links) demand[l]+=p.weight;
      }
      for(let j=active-1;j>=0;j--) {
        const p=parts[j];
        let peak=0;
        for(const l of p.links) peak=Math.max(peak,demand[l]);
        const rate=speed*p.weight/peak;
        if(p.left<=dt*rate+1e-7) {
          p.f.finish=Math.max(p.f.finish,t+p.left/rate);
          parts[j]=parts[--active];
        } else p.left-=dt*rate;
      }
      t+=dt;
    }
    const fct=flows.map(f=>f.finish+(f.fanout>1?delay:0)).sort((a,b)=>a-b);
    const total=fct[fct.length-1], access=Math.max(...loads.slice(0,64))/speed;
    const fabric=Math.max(...loads.slice(64))/speed;
    return {loads,access,fabric,total,fct,p99:fct[Math.ceil(.99*fct.length)-1],
      util:loads.map(v=>v/(speed*total)),bw:N*tokens*spec.k*unit/total/1000};
  }
  function sweep({stripe,seed,combine,delay}) {
    const pool=candidates(seed);
    return Array.from({length:9},(_,h)=>{
      const m=traffic(pool,h,stripe,combine);
      return {...m,stats:[0,1,2,3].map(p=>simulate(m.matrix,p,seed,delay))};
    });
  }
  return {spec,kv,messages,formats,transfer,nicCounts,injection,crossover,N,tokens,unit,speed,placement,candidates,traffic,allocate,simulate,sweep};
})();
if(typeof module!=='undefined') module.exports=Network;
