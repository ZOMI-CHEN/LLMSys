// Run the same rendering and calculation code without a browser.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict')
for(const mode of ['accuracy','layout']){
 const dom={form:{querySelectorAll:()=> (mode==='accuracy'?['Wq','FP8',32,1]:['Attention','BSHD','BF16',2,0]).map(value=>({value}))},main:{},small:{},output:{}}
 const ctx=vm.createContext({document:{querySelector:k=>dom[k]},window:{},location:{search:'?'+mode}})
 const run=s=>vm.runInContext(s,ctx)
 for(const file of ['numeric','tensors','explore'])run(fs.readFileSync(__dirname+'/'+file+'.js','utf8'))
 const check=()=>{
  const html=dom.main.innerHTML
  assert.equal(html.split('<svg').length,5)
  assert.doesNotMatch(html+dom.output.textContent,/NaN|undefined|Infinity/)
  dom.main.innerHTML=''
 }
 check()
 if(mode==='accuracy'){
  for(const key of ['Wq','Q','FFN','dY','dWq'])for(const t of run('types'))
   for(const n of [8,16,32,64])for(const k of [1,64]){
    ctx.params=[key,t,n,k];run('accuracy(...params)');check()
   }
 }else{
  for(const [L,expected] of [[4,[40,28,28]],[8,[56,38,38]]]){
   expected.forEach((time,i)=>{
    const {tiles,last}=run('schedule(4,'+(i+1)+','+L+',6)')
    assert.equal(last,time)
    tiles.forEach((tile,j)=>{
     assert.ok(tile.start>=tile.load+L)
     if(j>i)assert.ok(tile.load>=tiles[j-i-1].end)
    })
   })
  }
  // Expected byte pitches, payload sizes and address of [0,1,3,37,33].
  for(const [fmt,interleaved,planar] of [
   ['BF16',[160,163840,149346,0],[256,163840,69450,0]],
   ['FP8', [80,81920,74673,0],[128,81920,34725,0]],
   ['FP6', [64,65536,59736,6],[96,61440,26043,6]],
   ['FP4', [48,49152,44800,4],[64,40960,17362,4]]
  ]){
   for(const [layout,[pitch,size,byte,bit]] of [['NTHWC',interleaved],['NCTHW',planar]]){
    for(const mx of fmt==='BF16'?[false]:[false,true]){
     ctx.args=['Video DiT',layout,(mx?'MX':'')+fmt,7]
     const a=run('physicalLayout(...args)')
     const [addr,scale]=a.loc(37,33)
     assert.equal(a.pitch,pitch)
     assert.equal(a.payload,size)
     assert.equal(addr,byte*8+bit)
     assert.equal(a.ns,mx?(layout==='NCTHW'?2560:3072):0)
     assert.equal(scale,mx?size+(layout==='NCTHW'?1085:2800):null)
     if(mx)assert.equal(a.loc(127,79)[1],size+a.ns-1)
    }
   }
  }
  for(const [scene,layouts] of Object.entries(run('layouts')))for(const l of layouts)
   for(const t of run("['BF16','FP6','FP4',...types]")){
    let last=Infinity
    for(const n of [1,2,3,4]){
     ctx.params=[scene,l,t,n,7];run('storage(...params)')
     const slot=({BF16:32,FP4:8,FP6:12,FP8:16,NVFP4:9})[t]||2*Number(t.slice(-1))+0.5
     assert.ok(dom.main.innerHTML.includes('SRAM · '+slot*n+' KiB'))
     const wait=Number(dom.main.innerHTML.match(/灰色等待 (\d+)/)[1])
     assert.ok(wait<=last);last=wait
     if(l==='Row-major'&&t==='MXFP6'){
      assert.match(dom.main.innerHTML,/8576 B，填充 512 B/)
      assert.match(dom.main.innerHTML,/449 B \+ 4 b/)
     }
     check()
    }
   }
 }
 console.log(mode,'passed')
}
