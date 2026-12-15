// node verify.cjs — run from this directory or pass the full file path.
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {resolve} = require('node:path');
const {trace,clip,cost,kl,entropy} = require('./rl.js');
const root = resolve(__dirname,'../../../..');
const models = JSON.parse(execFileSync('python3',['scripts/verify_model_params.py'],{cwd:root}));
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-10*Math.max(1,Math.abs(y)),x+' != '+y);
const rows=trace();
close(rows.reduce((p,r)=>p*r.ratio,1),1.5283125);
close(rows.reduce((p,r)=>p-r.obj/5,0),-.5095354171219066);
for(const g of [0,.9,.99,1])for(const l of [0,.5,.95,1])for(const reward of [-1,0,1,2]){
  const batch=trace(g,l,reward);
  batch.forEach(({a,v,ret},i)=>{
    let sum=0;
    for(let n=1;n<=5-i;n++){
      const last=n===5-i;
      const target=last?reward*g**(n-1):g**n*batch[i+n].v;
      sum+=l**(n-1)*(last?1:1-l)*(target-v);
    }
    close(a,sum);
    close(ret,reward*g**(4-i));
  });
}
for(const x of [.4,.8,1,1.2,1.6]){
  close(clip(x,1,.2),Math.min(x,1.2));
  close(clip(x,-1,.2),-Math.max(x,.8));
}
close(entropy(.5),Math.log(2));
close(kl(.4,.52),.028940425001529435);
const run=(exact,k=16)=>cost(128,4,4096,1,1024,exact,k);
run(false).forEach((m,i)=>close(m.sum,[996.1472,796.91776][i]));
run(true).forEach(({state,w},i)=>{
  const model=models[i];
  close(state,16*model.known_base_params/1e9);
  close(w,(model.backbone.matmul_params_per_token_full_logits+model.ngram.projection_params)/1e9);
});
for(const k of [1,8,16,21,22,32]){
  const [dense,moe]=run(true,k);
  close(moe.w-run(true)[1].w,(k-16)*48*models[1].backbone.expert_params/1e9);
  assert.equal(moe.sum>dense.sum,k>=22);
}
console.log('PASS: GAE mixtures, PPO, KL, entropy, model configuration and FLOPs');
