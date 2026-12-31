// Run with Node.js and Python 3 from any folder.
const {execFileSync} = require('node:child_process');
const fs = require('node:fs'), path = require('node:path'), vm = require('node:vm');
const files = name => fs.readFileSync(path.join(__dirname, name),'utf8');
const rows = JSON.parse(execFileSync('python3',[path.join(__dirname,'integration.py'),'--check','--json'],
  {encoding:'utf8',maxBuffer:8*1024*1024}).trim().split('\n').pop());
const ctx = {};
vm.runInNewContext(files('inputs.js') + files('model.js'), ctx);
for(const [index,fn] of [ctx.io,ctx.rack,ctx.mapping].entries()) {
  for(const [args,expected] of rows[index]) {
    const actual = fn(...args).flat(Infinity), values = expected.flat(Infinity);
    if(actual.length !== values.length || !actual.every((v,i)=>Math.abs(v-values[i])<1e-9))
      throw Error(JSON.stringify({args,actual,expected}));
  }
  console.log(fn.name, rows[index].length, 'Python / JS matches');
}
