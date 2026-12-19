// All durations in microseconds. Decimal GB/s = 1000 bytes/us.
const K = 6144, N = 30720, depth = 256;
const workers = [1,2,4,8,16];
function pipeline(serial) {
  const events = [];
  let load=0, mac=0, out=0;
  for (let i=0;i<4;i++) {
    const start=serial?out:load;
    load=start+8;
    mac=Math.max(load,mac)+5;
    out=Math.max(mac,out)+2;
    events.push([[start,load],[mac-5,mac],[out-2,out]]);
  }
  return {events,time:out};
}

// One slot processes one logical block at a time. The staging bank becomes
// reusable after array programming. All N lanes advance through K together.
function projection(bw, kib, p, width, buffers, m, trace=false, overlap=false) {
  const block=depth*width;
  const lanes=Math.min(p,Math.floor(kib*1024/(block*buffers)),N/width);
  if (!lanes) throw RangeError('Insufficient weight SRAM');
  const free=Array(buffers).fill(0), events=[];
  // Equal hardware budget for both policies. Each lane has two independent
  // weight regions. The exclusive policy locks the array through its MAC.
  const regions=[0,0];
  const memory={weight:kib*1024, used:buffers*lanes*block, accum:4*m*lanes*width,
    input:m*K, output:2*m*N, array:2*p*block};
  memory.buffers=memory.weight+memory.accum+memory.input+memory.output;
  memory.total=memory.buffers+memory.array;
  let port=0, dma=0, mac=0, out=0, bytes=0, commands=0, busy=0;
  const compute=m*block/4096000;
  for(let col=0;col<N;col+=width*lanes) {
    const count=Math.min(width*lanes,N-col), size=depth*count;
    for(let k=0;k<K;k+=depth) {
      const bank=commands++%buffers;
      const start=Math.max(dma,free[bank]);
      dma=start+0.1+size/(1000*bw);
      const region=(commands-1)%2;
      const write=Math.max(port,dma,overlap?regions[region]:mac);
      port=free[bank]=write+size/1024000;
      // One MAC datapath, one accumulator group. Release after BF16 conversion.
      const issue=Math.max(port,mac,out);
      mac=regions[region]=issue+compute;
      const row=[[start,dma],[write,port],[issue,mac]];
      if(k+depth===K) {
        const convert=Math.max(mac,out);
        out=convert+2*m*count/256000;
        row.push([convert,out]);
      }
      if(trace || (col===0 && k>=K-4*depth)) events.push(row);
      bytes+=size;
      busy+=compute;
    }
  }
  const ops=m*K*N;
  // Infinite stream of equal waves, excluding group-end conversion.
  // With one staging bank the DMA and programming port run in series.
  const programming=lanes*block/1024000, wave=lanes*block;
  const interval=overlap?Math.max(compute,programming):compute+programming;
  const window=interval-(buffers===1?programming:0);
  const crossover=window>0.1?wave/(1000*(window-0.1)):Infinity;
  return {memory,crossover,lanes,commands,bytes,time:out,events,busy,
    tops:2*ops/(out*1e6), utilization:100*ops/(out*p*4096000)};
}

// One ingress port per receiver. All stages separated by barriers.
// A message occupies one link for startup + payload. Independent pairs may
// transmit concurrently. A vector addition runs at 256 G INT32 adds/s.
function network(p, bw, m, route) {
  const byN=route==='N';
  const chunks=byN?N/depth:K/depth;
  const loads=Array.from({length:p},(_,i)=>Math.floor(chunks/p)+(i<chunks%p?1:0));
  const local=loads[0];
  const share=local/chunks, remote=p-1;
  const input=m*K, output=2*m*N, partial=4*m*N;
  const inputBytes=byN?remote*input:input*(1-share);
  const outputBytes=byN?output*(1-share):0;
  const raw=route==='集中', tree=route==='分层';
  const packets=byN?0:raw?chunks-local:remote;
  const rounds=tree?Math.log2(p):packets;
  const messages=remote*(byN?2:1)+rounds;
  const critical=inputBytes+outputBytes+rounds*partial;
  const traffic=inputBytes+outputBytes+packets*partial;
  const startup=0.1*messages, transfer=critical/(1000*bw);
  const mac=2*m*K*N*share/32e6;
  const vectors=byN?23*share:raw?23:local-1+rounds;
  const add=vectors*m*N/256000;
  const time=mac+add+startup+transfer;
  const baseline=2*m*K*N/32e6+23*m*N/256000;
  const slack=baseline-mac-add-startup;
  const breakeven=p===1?null:slack>0?critical/(1000*slack):Infinity;
  return {loads,breakeven,mac,add,startup,transfer,startupPlusTransfer:startup+transfer,time,traffic,critical,packets,rounds,
    inputBytes,outputBytes,reduction:packets*partial,
    efficiency:100*baseline/(p*time),speed:baseline/time};
}
if(typeof module!=='undefined') module.exports={projection,network,pipeline,workers};
