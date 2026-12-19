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
  for(const [scene,layouts] of Object.entries(run('layouts')))for(const l of layouts)
   for(const t of run("['BF16','FP4',...types]")){
    let last=Infinity
    for(const n of [1,2,3,4]){
     ctx.params=[scene,l,t,n,7];run('storage(...params)')
     const slot=({BF16:32,FP4:8,FP8:16,NVFP4:9})[t]||2*Number(t.slice(-1))+0.5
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
