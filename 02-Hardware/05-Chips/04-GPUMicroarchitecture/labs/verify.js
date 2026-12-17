// Run with node verify.js. No CUDA or external packages required.
const assert=require('node:assert/strict')
const {grid,resident,access,pipe,video,online}=require('./model')
for(let mode=0;mode<4;mode++)for(let m=1;m<=768;m++)for(const b of [32,64,128]){
  const g=grid(m,b,mode)
  assert.equal(g.rows.reduce((x,y)=>x+y),m)
  assert(g.rows.every(x=>x>=0))
  assert(g.tile<=1&&g.wave<=1)
  assert(Math.abs(g.tile*g.wave-m*32/(b*g.waves*132))<1e-12)
}
assert.deepEqual(grid(256,64,1).rows,[129,63,48,16])
assert.equal(grid(256,64,1).tile,2/3)
assert.equal(grid(256,32,1).cta,320)
assert.deepEqual([256,257].map(m=>grid(m,64).cta),[128,160])
assert.deepEqual([256,257].map(m=>grid(m,64).waves),[1,2])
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
assert.equal(4096**2*2,32*1024**2)
for(const p of [1,2,4,8]){
  const v=video(p)
  assert.equal(v.scores,16777216/p**2)
  assert.equal(v.cta,2048/p)
}
assert(Math.abs(online([0,Math.log(3)],[[2],[6]],1)[0]-5)<1e-12)
for(let n=1;n<=64;n++){
  const s=Array.from({length:n},(_,i)=>1000+Math.sin(i)*5)
  const v=s.map((_,i)=>[i,Math.cos(i)])
  const e=s.map(x=>Math.exp(x-Math.max(...s)))
  const ref=[0,1].map(k=>e.reduce((a,w,i)=>a+w*v[i][k],0)/e.reduce((a,b)=>a+b))
  for(let b=1;b<=n;b++)online(s,v,b).forEach((x,k)=>assert(Math.abs(x-ref[k])<1e-11))
}
console.log('PASS: grids, occupancy, sectors, banks, transpose indices, pipeline, MMA, video, online softmax')
