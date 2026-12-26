const assert=require('node:assert/strict'), link=require('./link.js')
for (const [input,ref] of require('./link-check.json')) {
  const result=link(input)
  for(const k of Object.keys(ref)) {
    const target=[ref[k]].flat()
    assert.deepEqual([result[k]].flat().map((v,i)=>Math.abs(v-target[i])<1e-9),target.map(()=>true),k)
  }
}
console.log('OK: Python / JS credit and read limits')

const evaluateEight=require('./eight.js')
const data=JSON.parse(require('node:fs').readFileSync(__dirname+'/results.js','utf8').trim().slice('const DATA = '.length,-1))
const times={uniform:[221.184,86.016,49.152],pair:[196.608,344.064,49.152],hot:[393.216,344.064,196.608]}
for(const [pattern,expected] of Object.entries(times)){
  for(const bw of [64,128,256,512])for(const mb of [3,6,12,24,48]){
    const {rows}=evaluateEight(data,pattern,bw,mb*1048576)
    assert.deepEqual(rows.map(r=>r.name),['Ring','Full Mesh','Switch'])
    rows.forEach((r,i)=>{
      assert.equal(r.capacity,[bw,bw*16/7,4*bw][i])
      assert.ok(r.bound<=r.capacity && Math.abs(r.us-expected[i]*mb/12*256/bw)<1e-9)
    })
  }
}
console.log('OK: 180 eight-GPU bandwidth and time bounds')
