const assert=require('node:assert/strict'), link=require('./link.js')
for (const [input,ref] of require('./link-check.json')) {
  const result=link(input)
  for(const k of Object.keys(ref)) {
    const target=[ref[k]].flat()
    assert.deepEqual([result[k]].flat().map((v,i)=>Math.abs(v-target[i])<1e-9),target.map(()=>true),k)
  }
}
console.log('OK: Python / JS credit and read limits')
