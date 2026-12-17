// Decimal TFLOP/s, TB/s and microseconds. Capacities in MiB.
const Mi=2**20, ceil=Math.ceil, min=Math.min, max=Math.max
const base={p:1000,b:4,on:60,s:64,u:64,v:128,l:32,h:2,res:0,fmt:0}
function gemm(m,n,k,c=base){
 const {u,v,l,p,b,on,s,h,res,fmt}=c
 const a=fmt===1?1:2,w=[2,1,1,.5][fmt]
 const rows=ceil(m/u),cols=ceil(n/v),tiles=rows*cols
 const x=a*m*k,y=2*m*n,W=w*n*k,F=2*m*n*k
 // A worker double-buffers 32-wide reduction slices and holds FP32 partials.
 const scratch=l*(4*u*v+64*(u*a+v*w))
 const free=s*Mi-scratch
 if(free<0)throw Error('缓冲不足')
 const hot=res?min(W/2,max(0,free-u*k*a)):0
 // Cold panels stream once per group of output row tiles. X hits across columns.
 const group=max(1,Math.floor((free-hot)/(u*k*a)))
 const Q=x+y+(W-hot)*ceil(rows/group), S=x*cols+W*rows+y
 const ideal=x+y+W-hot, fill=m*n/(tiles*u*v), wave=tiles/(ceil(tiles/l)*l)
 const compute=F/(p*1e6*fill*wave),dram=Q/(b*1e6),local=S/(on*1e6)
 const lb=max(F/(p*1e6),ideal/(b*1e6)),t=max(compute,dram,local)+h
 return {m,n,k,F,x,y,W,hot,group,Q,S,cold:(x+y+W)/(b*1e6),ideal,fill,wave,compute,dram,local,lb,t,I:F/Q,rate:F/t/1e6,rows,cols,tiles}
}
function state(L,B,moe){
 const main=2*(moe?48*576:16*2*4*256),index=moe?12*128*2:0
 const fixed=moe?0:48*(2*64*128*128+12288*4)*2
 return {cache:B*(fixed+L*(main+index)),read:B*(main*(moe?min(L,2048):L)+index*L),rw:2*fixed*B,append:B*(main+index)}
}
function grouped(M,skew,c){
 // Each token sends one copy to each of 16 pools with 16 experts each.
 const counts=Array(256).fill(0),assigned=Math.floor(M*skew/100)
 for(let j=0;j<16;j++)for(let i=0;i<M;i++)counts[j*16+(i<assigned?0:(i-assigned)%16)]++
 const ops=counts.filter(Boolean).map(m=>gemm(m,2176,6144,c))
 const shared=gemm(M,2176,6144,c),dense=gemm(M,30720,6144,c)
 const sum=k=>ops.reduce((r,o)=>r+o[k],0)
 const tile=sum('tiles'),waves=ceil(tile/c.l)
 const cost=max(2*waves*c.l*c.u*c.v*6144/(c.p*1e6),sum('Q')/c.b/1e6,sum('S')/c.on/1e6)+c.h
 const ranks=Array(8).fill(0)
 counts.forEach((n,i)=>ranks[i%8]+=n)
 return {counts,ranks,dense,shared,cost,rate:sum('F')/cost/1e6}
}
if(typeof module!=='undefined')module.exports={base,gemm,state,grouped}

// Representative BF16 projection and its adjoints, without a read of old dW.
function phases(m,c){
 return [[m,30720,6144],[m,6144,30720],[6144,30720,m]].map(a=>gemm(...a,c))
}
// 128-way ideal state partition. Per-rank FFN work only, sharded optimizer.
// MoE uses 128 expert ranks, two experts per rank. The shared branch is replicated.
function update(m,r,c){
 const moe=c.kind===1, layers=moe?48:64, n=moe?501384950784:50416609280
 const a=8192/m, cfg={...c,fmt:1,res:0}
 const branch=(rows,w)=>[[rows,w,6144],[rows,6144,w],[6144,w,rows]].map(d=>gemm(...d,cfg).t)
 const dense=branch(m,30720),shared=branch(m,2176)
 // Hottest rank gets (1 + skew/100) times average rows, split equally.
 const hot=1+c.skew/100
 const expert=branch(ceil(m*8*hot),2176)
 // Down swaps K and N, and emits a transposed weight gradient.
 function ffn(rows,w,t){
  return [2*t[0]+t[1],2*t[1]+t[0],2*t[2]+gemm(w,6144,rows,cfg).t]
 }
 const times=ffn(m,moe?2176:30720,moe?shared:dense).map((t,i)=>
  (t+(moe?2*ffn(ceil(m*8*hot),2176,expert)[i]:0))*layers*a/1000)
 const opt=28*n/128/c.b/1e9
 const common=moe?6612268032+48*40108032:n
 // One gradient reduce-scatter and one weight all-gather per update.
 const sync=4*common*127/128/c.net/1e6+2*127*c.alpha/1000
 const ep=moe?4*layers*a*(m*16*6144*2*hot*127/128/c.net/1e6+c.alpha/1000):0
 const work=times.reduce((s,x)=>s+x,0)
 const exposed=max(0,sync+ep-work*c.overlap/100)
 const parts=[...times,times[0]*r,opt,exposed],ms=parts.reduce((s,x)=>s+x,0)
 const stateGB=(4*(common+(n-common)/128)+12*n/128)/1e9
 const actGB=2*m*layers*(6144+(1-r)*3*(moe?(1+16*hot)*2176:30720))/1e9
 return {parts,ms,stateGB,actGB,gb:stateGB+actGB,rate:8192/ms*1000,sync,ep}
}
function reduceCost(d,m,c){
 const row=m*d, bytes=2*row,red=ceil(Math.log2(d))*c.ns/1000*ceil(m/128)
 // Add, square, row sum, normalization, quantization with a supplied scale.
 return [[9.5,5],[6.5,3],[4.5,2],[2.5,1]].map(([q,k])=>{
  const t=q*bytes/c.b/1e6+red+k*c.h
  return {t,red,k,traffic:q*bytes,bw:2.5*bytes/t/1e6}
 })
}
if(typeof module!=='undefined')Object.assign(module.exports,{phases,update,reduceCost})

// One sequence. Core pair work excludes projections, routing and Softmax.
function pairs(s,b){
 const a=min(2048,s),full=s*(s+1)/2
 return [6*b*s*6144*30720,4*b*32*256*full,2*b*64*320*(a*(a+1)/2+(s-a)*a),2*b*32*128*full]
}
if(typeof module!=='undefined')module.exports.pairs=pairs

function decode(L,B){
 const s=state(L,B,false), gib=2**30
 const active=256*(1-(15/16)**B), weights=100e9/gib
 return {active, coverage:100*active/256, expertGiB:active*40108032*48*2/gib,
  avgRows:B*16/active, traffic:[weights,s.read/gib,s.rw/gib,weights+(s.read+s.rw+s.append)/gib]}
}
function tpu(i){return [min(12.6,.006528*i),min(10.1,.008601*i)]}
function projections(m,c){return phases(m,c).reduce((s,x)=>s+x.t,0)*8192/m/1000}
// Each trial changes only the selected architecture resources.
function compare(c){
 const trials=[base,{...base,p:c.peak},{...base,b:c.b,s:c.s}]
 const times=trials.map(cfg=>{
  const train=kind=>update(c.M,0,{...cfg,kind,skew:c.skew,overlap:50,net:100,alpha:2}).ms
  const op=(m,n=30720,k=6144)=>gemm(m,n,k,cfg).t
  return [train(0),train(1),op(4096),op(1),op(128),op(75600,13824,5120),op(17,1536,1536)]
 })
 return times[0].map((t,i)=>times.map(a=>t/a[i]))
}
if(typeof module!=='undefined')Object.assign(module.exports,{decode,tpu,projections,compare})
