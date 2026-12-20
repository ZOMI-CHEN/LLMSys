// Run "node check.js" in labs/. Regenerate published samples with "node check.js --write".
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {profiles,ratios,pipeline,scaling}=require('./model');
let cases=0;
for(let a=1;a<=9;a++) for(let b=1;b<=9;b++) for(let c=1;c<=9;c++)
  for(let n=1;n<=32;n++) for(let depth of [1,2]) {
    const {jobs,time}=pipeline(n,a,b,c,depth);
    assert.equal(time,a+b+c+(n-1)*(depth===1?b+Math.max(a,c):Math.max(a,b,c)));
    jobs.forEach((j,i)=>{
      const prev=jobs[i-1], old=jobs[i-depth];
      assert(j.loaded<=j.compute && j.computed<=j.store);
      if(prev) assert(j.start>=prev.loaded && j.compute>=prev.computed && j.store>=prev.stored);
      if(old) assert(old.slot===j.slot && j.start>=old.computed && j.compute>=old.stored);
    });
    cases++;
  }
const rows=['profile,matrix,vector,bandwidth,serial_time,cycle,speedup,steady_speedup'];
for(const [i,[name,m,u,d,s]] of profiles.entries()) for(let bw of [.5,1,2,4]) for(let v of ratios)
  for(let r of ratios) {
    const z=scaling(i,r,v,bw);
    assert.equal(z.total,m/r+u/v+d/bw+s);
    assert.equal(z.cycle,Math.max(m/r,u/v,d/bw));
    if(bw===1&&v===1) assert(Math.abs(z.speed-1/(1-m/(m+u+d+s)*(1-1/r)))<1e-12);
    assert.equal(scaling(i,z.knee,v,bw).cycle,scaling(i,z.knee*2,v,bw).cycle);
    rows.push([name,r,v,bw,z.total,z.cycle,z.speed,z.steady].join(','));
  }
const pipe=['tiles,in,compute,out,slots,time,serial,speedup'];
for(let n=1;n<=32;n++) for(let t of [[3,5,2],[6,2,2],[3,3,3]]) for(let k of [1,2]) {
  const p=pipeline(n,...t,k);
  pipe.push([n,...t,k,p.time,p.serial,p.speed].join(','));
}
for(const [file,data] of [['scaling.csv',rows],['pipeline.csv',pipe]]) {
  const f=path.join(__dirname,file), str=data.join('\n')+'\n';
  if(process.argv.includes('--write')) fs.writeFileSync(f,str);
  assert.equal(fs.readFileSync(f,'utf8'),str);
}
// Independent dot-product and storage checks for the worked examples.
let sum=0;
for(let i=0;i<48;i++) for(let j=0;j<128;j++) sum+=(128*i+j+1);
assert.equal(sum,6144*6145/2);
assert.deepEqual([64*128*2,128**2*2,64*128*4].map(x=>x/1024),[16,32,32]);
assert.equal(2*64*128*(4+2)/1024,96);
assert.equal(2*47*32,3008);
assert.equal(6144*30720*2/2**20,360);
assert.equal(pipeline(8,3,5,2).time,45);
assert.deepEqual(ratios.map(r=>scaling(4,r).cycle),[8,4,4,4,4]);
console.log(cases,'pipeline schedules,',rows.length-1,'scaling points, CSV and chapter checks passed');

// Compare 48 updates with a closed form for every entry. Small integer inputs
// are BF16-exact and the sums are FP32-exact. A[i,k]=i+1, B[k,j]=(k%3)-1+j%2.
const acc=new Float32Array(64*128);
for(let block=0;block<48;block++) {
  for(let i=0;i<64;i++) for(let j=0;j<128;j++) {
    let partial=0;
    for(let k=block*128;k<(block+1)*128;k++) partial+=(i+1)*(k%3-1+j%2);
    acc[i*128+j]+=partial;
  }
}
acc.forEach((x,t)=>assert.equal(x,(1+Math.floor(t/128))*6144*(t%2)));

// Check row and column splits on the same attention tile in double precision.
// This test isolates the reduction and intentionally omits BF16 rounding.
const matrix=(m,n,f)=>Array.from({length:m},(_,i)=>Array.from({length:n},(_,j)=>f(i,j)));
const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
const q=matrix(64,128,(i,j)=>Math.sin(i+j*.3));
const k=matrix(128,128,(i,j)=>Math.cos(i*.9-j*.3));
const vt=matrix(128,128,(i,j)=>Math.sin(i*.7-j));
const scores=matrix(64,128,(i,j)=>dot(q[i],k[j]));
function stats(x) {
  const m=Math.max(...x);
  return [m,x.reduce((s,v)=>s+Math.exp(v-m),0)];
}
function normalize(x,[m,l]=stats(x)){return x.map(v=>Math.exp(v-m)/l)}
const rowSplit=[scores.slice(0,32),scores.slice(32)].flatMap(part=>part.map(x=>normalize(x)));
let error=0;
scores.forEach((x,i)=>{
  const left=x.slice(0,64), right=x.slice(64);
  const [a,u]=stats(left),[b,v]=stats(right),m=Math.max(a,b);
  const merged=[m,u*Math.exp(a-m)+v*Math.exp(b-m)];
  const p=[...normalize(left,merged),...normalize(right,merged)];
  const wrong=[...normalize(left),...normalize(right)];
  assert(Math.abs(wrong.reduce((s,v)=>s+v,0)-2)<1e-12);
  assert(Math.abs(p.reduce((s,v)=>s+v,0)-1)<1e-12);
  for(const col of vt) error=Math.max(error, Math.abs(dot(rowSplit[i],col)-dot(p,col)));
});
assert(error<1e-12);
console.log('48-block accumulation and attention splits passed. Max output error:',error);
