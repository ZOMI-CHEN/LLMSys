// Shared by the browser and node verify.js. All reference sums use binary64.
const seq=(n,f=i=>i)=>Array.from({length:n},(_,i)=>f(i))
const sum=a=>a.reduce((s,x)=>s+x,0),abs=Math.abs,max=a=>Math.max(...a.map(abs))
const norm=a=>sum(a.map(x=>x*x)),diff=(a,b)=>a.map((x,i)=>x-b[i])
const nmse=(a,b)=>norm(diff(a,b))/(norm(a)||1)
const dot=(a,b)=>sum(a.map((x,i)=>x*b[i]))
const powers=(a,b)=>seq(b-a+1,i=>2**(i+a))
function random(seed=52){
 return ()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/2**32)
}
function even(x){
 const i=Math.floor(x)
 return x-i===.5?(i%2===0?i:i+1):Math.round(x)
}
// Saturating casts. E4M3FN reserves the last code, FP4/6 use all codes.
function format(e,m,kind='IEEE'){
 const bias=2**(e-1)-1,top=2**e-1-(kind==='IEEE'?1:0)
 const hi=(2-(kind==='FN'?2:1)*2**-m)*2**(top-bias)
 function q(x,chop=false){
  if(!x)return 0
  const step=2**(Math.max(1-bias,Math.floor(Math.log2(abs(x))))-m)
  return Math.sign(x)*Math.min(hi,step*(chop?Math.floor:even)(abs(x)/step))
 }
 function bits(x){
  const exp=x?Math.max(0,Math.floor(Math.log2(abs(x)))+bias):0
  const frac=abs(x)*2**(m+bias-Math.max(1,exp))-(exp?2**m:0)
  return [+(x<0||Object.is(x,-0)),exp.toString(2).padStart(e,'0'),frac.toString(2).padStart(m,'0')].join(' ')
 }
 return {hi,q,bits,e,m,kind,width:1+e+m}
}
const formats={FP32:format(8,23),FP16:format(5,10),BF16:format(8,7),E4M3:format(4,3,'FN'),E5M2:format(5,2),E3M2:format(3,2,'all'),E2M3:format(2,3,'all'),E2M1:format(2,1,'all')}
function block(a,size,type,scale){
 const {hi,q,width}=formats[type],out=[],scales=[],codes=new Set()
 const t=scale==='E4M3'?(max(a)||1)/(448*hi):1
 for(let i=0;i<a.length;i+=size){
  const b=a.slice(i,i+size),r=max(b)/hi
  const s=!r?t:scale==='E4M3'?t*formats.E4M3.q(r/t):2**Math.ceil(Math.log2(r))
  scales.push(s)
  for(const x of b){const v=s?q(x/s):0;codes.add(v);out.push(s*v)}
 }
 return {out,scales,used:codes.size,error:nmse(a,out),bits:width+(8*scales.length+(scale==='E4M3'?32:0))/a.length}
}
for(const width of [4,6,8]){
 const unit=2**(width-2),hi=2-1/unit
 formats['MXINT'+width]={width,hi,q:x=>Math.max(-2,Math.min(hi,even(x*unit)/unit))}
}
function stochastic(x,f,rng){
 const y=abs(x)
 if(!y||y>=f.hi)return f.q(x)
 const h=2**(Math.max(2-2**(f.e-1),Math.floor(Math.log2(y)))-f.m)
 const a=Math.floor(y/h)
 return Math.sign(x)*h*(a+Number(rng()<y/h-a))
}
function updates(d,type,seed=52){
 const rng=random(seed),f=formats[type],w=[1,1,1],rows=[]
 for(let i=0;i<=10000;i++){
  if(i){
   w[0]=f.q(w[0]-d)
   w[1]=stochastic(w[1]-d,f,rng)
   w[2]=Math.fround(w[2]-d)
  }
  if(i%50===0)rows.push([i,...w])
 }
 return rows
}
// Binary carry merges equal-sized contiguous subtrees. Samples at powers of two.
function gemm(k,input,acc,segment,n=6,order='Chunked',output='FP32'){
 const rng=random(),q=formats[input].q,p=formats[acc].q
 const ref=seq(n*n,()=>0),exact=ref.slice(),local=ref.slice(),total=ref.slice(),curve=[],trace=[]
 const tree=seq(1+Math.ceil(Math.log2(k)),()=>ref.slice())
 let error
 for(let t=1;t<=k;t++){
  const a=seq(n,()=>rng()*2-1),b=seq(n,()=>rng()*2-1)
  const u=a.map(x=>q(x)),v=b.map(x=>q(x))
  for(let l=0;l<n*n;l++){
   const i=Math.floor(l/n),j=l%n,prod=u[i]*v[j]
   ref[l]+=a[i]*b[j];exact[l]+=prod
   if(order==='Pairwise'){
    let h=0,z=prod
    while((t>>h)%2===0){z=p(tree[h][l]+z);h++}
    tree[h][l]=z
    total[l]=z
   }else if(order==='Sequential')total[l]=p(total[l]+prod)
   else{
    local[l]=p(local[l]+prod)
    if(t%segment===0||t===k){total[l]=Math.fround(total[l]+local[l]);local[l]=0}
   }
  }
  if(t>=16&&!(t&(t-1))){
   const partial=total.map((x,i)=>local[i]?Math.fround(x+local[i]):x)
   const final=partial.map(x=>formats[output].q(x))
   const rel=(x,y)=>Math.sqrt(norm(diff(x,y))/norm(ref))
   curve.push([t,rel(ref,final),rel(ref,exact),rel(exact,partial),rel(partial,final)])
   trace.push([t,ref[0],partial[0]])
   error=diff(final,ref)
  }
 }
 return {curve,trace,error}
}
// Orthogonal DCT basis. X is the identity for the weight-only error test.
function low(rank,decay){
 const u=seq(16,i=>seq(16,j=>Math.cos(Math.PI*(i+.5)*j/16)/Math.sqrt(j?8:16)))
 const sigma=seq(16,j=>(1+j)**-decay)
 const residual=r=>u.flatMap(a=>u.map(b=>sum(sigma.map((s,j)=>j<r?0:s*a[j]*b[j]))))
 const w=residual(0),b=residual(rank),s=max(b)/7||1
 const err=b.map(x=>even(x/s)*s-x)
 return {sigma,err,relative:Math.sqrt(norm(err)/norm(w))}
}
// Teaching accelerator, PFLOP/s. Null means storage-only simulation.
const peakByFormat={BF16:1,FP8:2,MXFP8:2,MXINT8:null,MXFP6:null,MXINT6:null,MXFP4:4,MXINT4:null,NVFP4:4,W4A16:1}
function roof(model,phase,batch,length,mode,extra=0,peak=peakByFormat[mode],kv=16,policy='按需转换',ngram=false){
 const moe=model==='MoE',video=model==='DiT',train=phase==='Training'
 const K=video?5120:6144,N=video?13824:moe?2176:30720
 const bits=mode==='BF16'?16:mode==='W4A16'?4:Number(mode.at(-1))
 const sc=mode.startsWith('MX')?1/32:mode==='NVFP4'?1/16:mode==='W4A16'?2/128:0
 const w=bits/8+sc,x=mode==='W4A16'?2:w
 const rows=batch*(video?75600:phase==='Decode'?1:length)
 const m=moe?Math.ceil(rows/16):rows
 const fixed=K*N*w,slope=K*x+2*N,bytes=fixed+m*slope,F=2*m*K*N
 const params=video?K*N:moe?501384950784:50416609280
 const kvCache=train||video?0:batch*(length*(moe?29184:32768)*kv/8+(moe?0:48*64*128*128*4+48*12288*4*2))
 const keep=train&&mode!=='BF16'&&policy!=='替换'
 const copies=keep?({'按需转换':0,'单方向':1,'双方向':2})[policy]:1
 const states={weights:params*(keep?2:bits/8),copies:keep?copies*params*bits/8:0,scales:copies*params*sc,
  masterWeights:train?params*4:0,gradients:train?params*4:0,optimizerStates:train?params*8:0,
  kvCache,ngram:ngram&&!video?160e9:0}
 const base={states,m,bytes,F,ai:F/bytes}
 if(!peakByFormat[mode])return base
 const P=peak*1e15,ridge=P/4e12
 const boundary=2*K*N>ridge*slope?ridge*fixed/(2*K*N-ridge*slope):Infinity
 const time=Math.max(F/P,bytes/4e12)*1e6+2+(mode==='BF16'?0:extra)
 return {...base,time,ridge,boundary,rate:m*1e6/time,perf:F/time/1e6}
}
if(typeof module!=='undefined')module.exports={formats,block,gemm,low,roof,even,seq,peakByFormat,updates,stochastic}
