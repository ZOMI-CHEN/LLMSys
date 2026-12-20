// node verify.js (Node 18+). Independent inverse of the PTX 8.7 lane map.
const assert=require('node:assert/strict')
const {fragment,throughput,schedule,resident,access,pipe}=require('./model')
const a=new Set(),b=new Set(),d=new Set()
for(let i=0;i<16;i++)for(let j=0;j<8;j++)for(let k=0;k<16;k++){
  const z=fragment(i,j,k)
  for(const [name,set] of [['a',a],['b',b],['d',d]]){
    const v=z[name],group=v.lane>>2,h=v.lane%4
    set.add(JSON.stringify(v))
    if(name==='a')assert.deepEqual([group+8*(v.reg%2),2*h+8*(v.reg>>1)+v.half],[i,k])
    if(name==='b')assert.deepEqual([2*h+8*v.reg+v.half,group],[k,j])
    if(name==='d')assert.deepEqual([group+8*(v.reg>>1),2*h+v.reg%2],[i,j])
  }
}
assert.deepEqual([a.size,b.size,d.size],[256,128,128])
assert.deepEqual(fragment(9,5,12),{a:{lane:6,reg:3,half:0},b:{lane:22,reg:1,half:0},d:{lane:6,reg:3}})
for(let p=1;p<=8;p++)for(let l=1;l<=16;l++)for(let j=1;j<=4;j++){
  const trace=schedule(64,p,l,j)
  for(let i=0;i<64;i++){
    if(i>=p)assert(trace[i].t>=trace[i-p].end)
    if(i)assert(trace[i].t>=trace[i-1].t+j)
  }
  assert(64/trace[63].end<=Math.min(p/l,1/j)+1e-12 || j>l)
}
assert.equal(schedule(64,4,4,1).at(-1).end,67)
assert.equal(schedule(64,1,4,1).at(-1).end,256)
for(let w=1;w<=32;w++)for(let p=1;p<=8;p++){
  const v=throughput(p,w,24,8,48,4)
  assert(v.util<=1&&v.occ<=1)
  assert(v.ipc<=w*p/24+1e-10)
}
assert.equal(throughput(2,4,24,8,48,4).util,2/3)
assert.equal(throughput(3,4,24,8,48,4).util,1)
assert.equal(throughput(2,8,24,8,48,4).util,1)
assert.equal(throughput(8,32,24,8,128,4).blocks,0)
assert.equal(Math.fround(Math.fround((1+2**-13)*(1-2**-13))-1),0)
assert.equal(Math.fround((1+2**-13)*(1-2**-13)-1),-(2**-26))
assert.equal(32*(4+2+4+4)*4,1792)
assert.deepEqual([96,64].map(r=>resident(r,64).occ),[.25,.375])
const gcd=(a,b)=>b?gcd(b,a%b):a
for(let s=1;s<=64;s++)for(let o=0;o<8;o++){
  const a=access(s,o)
  assert.equal(a.conflict,gcd(s,32))
  assert.equal(a.sectors,Math.min(32,1+Math.floor((31*s+o)/8)))
}
// Simulate the CUDA transpose indices including the inter-warp exchange.
for(const pad of [0,1]){
  const n=96,pitch=32+pad
  for(let row=0;row<n;row+=32)for(let col=0;col<n;col+=32){
    const tile=[]
    for(let y=0;y<8;y++)for(let x=0;x<32;x++)for(let j=0;j<32;j+=8)
      tile[(y+j)*pitch+x]=(row+y+j)*n+col+x
    for(let y=0;y<8;y++)for(let x=0;x<32;x++)for(let j=0;j<32;j+=8)
      assert.equal(tile[x*pitch+y+j],(row+x)*n+col+y+j)
  }
}
for(let l=1;l<=12;l++)for(let c=1;c<=10;c++)for(let n=2;n<=16;n++){
  assert.equal(pipe(1,l,c,n,64).time,n*(l+c))
  assert.equal(pipe(2,l,c,n,64).time,l+c+(n-1)*Math.max(l,c))
  for(let d=1;d<=8;d++){
    const a=pipe(d,l,c,n,64,1)
    if(d*c>=l+c)assert.equal(a.time,l+n*c)
    a.events.forEach(({start,ready,run},i)=>{
      assert(run>=ready)
      if(i>=d)assert(start>=a.events[i-d].end)
      if(i)assert(run>=a.events[i-1].end)
    })
  }
}
assert.deepEqual([1,2].map(d=>pipe(d,3,4,8,64).time),[56,35])
assert.equal(pipe(4,9,4,8,64,1).time,41)
assert.deepEqual([2,4,8].map(d=>pipe(d,3,4,8,64).cap.blocks),[3,1,0])
assert.equal(4*32*4*2*16*8*16,2*128*128*64)
console.log('PASS: 2048 MMA products, FFMA, ILP/TLP, occupancy, banks, transpose, pipeline')
