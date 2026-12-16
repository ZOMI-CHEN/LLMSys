/* From the repository root:
 * node 01-Foundations/02-PostTraining/03-PEFT/images/check-peft.mjs
 * python3 scripts/verify_model_params.py
 * python3 scripts/book.py render 01-Foundations/02-PostTraining/03-PEFT/section.qmd
 */
import assert from "node:assert/strict";
import {dense, presets, denseBase, moeBase, memory, moe, vlm, dit, serving} from "./peft-model.mjs";

const x = [0.5, -1];
const a = [0.2, 0.4];
const b = [[-0.3], [0.5]];
const w = [[0.3, 0.1], [0.2, -0.4]];
const g = [0.6, -0.8];
const scale = 2;
const dot = (v,z) => v.reduce((sum,value,i)=>sum+value*z[i],0);
const forward = (x,a,b) => w.map((row,i)=>dot(row,x)+scale*b[i][0]*dot(a,x));
const loss = (x,a,b) => dot(g,forward(x,a,b));

const step = 1e-5;
function checkGradient(values, expected, evaluate) {
  values.forEach((value,i)=>{
    const plus = values.slice();
    const minus = values.slice();
    plus[i] = value+step;
    minus[i] = value-step;
    const numerical = (evaluate(plus)-evaluate(minus))/(2*step);
    assert.ok(Math.abs(expected[i]-numerical)<1e-9);
  });
}
const btg = dot(b.flat(),g);
checkGradient(a,x.map(v=>scale*btg*v),a=>loss(x,a,b));
checkGradient(b.flat(),g.map(v=>scale*v*dot(a,x)),v=>loss(x,a,v.map(z=>[z])));
checkGradient(x,a.map((v,j)=>dot(w.map(row=>row[j]),g)+scale*v*btg),x=>loss(x,a,b));
for(const [i,predicted] of forward(x,a,b).entries()){
  const merged = w[i].map((v,j)=>v+scale*b[i][0]*a[j]);
  assert.ok(Math.abs(predicted-dot(merged,x))<1e-12);
}
assert.deepEqual(forward(x,a,[[0],[0]]),w.map(row=>dot(row,x)));

assert.deepEqual([0,1,2,3].map(i=>dense(64,i).train),[91_226_112,235_274_240,452_984_832,688_259_072]);
assert.equal(dense(13,2).train,92_012_544);
assert.equal((dense(64,3).train/dense(64,0).train).toFixed(2),"7.54");
assert.equal((100*(dense(64,3).lora/dense(64,0).lora-1)).toFixed(3),"1.886");
assert.equal(((4+8/64+32/(64*256))/8).toFixed(3),"0.516");
assert.equal(dense(32,3).train*2,dense(64,3).train);
assert.equal(dense(64,3).base,47_349_497_856);
assert.equal(dense(64,3).full,284_096_987_136);
assert.equal(dense(64,3).lora,193_527_545_856);
const m = memory("50B",8192,1,1,.516,.005);
assert.equal(m.full[0],2*denseBase);
assert.equal(m.activation,6_442_450_944);
assert.equal(memory("50B",8192,1,4,.516,.005).activation,m.activation/4);
assert.equal(memory("500B-A40",65536,4,4,.516,.005).full[0],2*moeBase);
assert.equal(memory("50B",8192,4,1,.516,.005).crossover,m.crossover/4);

const routing={experts:256,top:16,selected:32,rank:32,policy:"select",tokens:256,dp:4,tp:2,ep:8,bandwidth:100};
const r=moe(routing);
assert.equal(r.train,1_358_069_760);
assert.equal(r.active,207_912_960);
assert.equal(r.dpBytes,426_885_120);
assert.equal(r.epBytes,4_227_858_432);
assert.equal(moe({...routing,ep:1}).epBytes,0);
assert.equal(moe({...routing,dp:1}).dpBytes,0);
assert.equal(moe({...routing,top:32}).train,r.train);
assert.equal(moe({...routing,top:32}).epBytes,2*r.epBytes);
assert.equal(moe({...routing,experts:64,top:64,tokens:1}).covered,32);
assert.equal(moe({...routing,policy:"sharedA"}).train,669_351_936);
assert.equal(moe({...routing,policy:"sharedA"}).active,r.active);

const video={resolution:448,frames:1,merge:2,strategy:"hybrid",rank:64};
assert.equal(vlm(video).train,721_813_504);
assert.equal(vlm(video).media,256);
assert.equal(vlm({...video,frames:16}).media,4096);
assert.ok(vlm({...video,strategy:"joint"}).activation>vlm(video).activation);
assert.equal(vlm({...video,merge:4}).visionForward,vlm(video).visionForward);

const flow={frames:120,resolution:512,steps:30,branches:1,attention:"global",candidates:1,rank:64};
const v=dit(flow);
assert.equal(v.latent,30720);
assert.equal(v.pairs,959_512_576);
assert.equal(dit({...flow,attention:"factor"}).pairs,48_173_056);
assert.equal(dit({...flow,steps:60}).rollout,v.rollout*2);
assert.equal(dit({...flow,candidates:8}).update,v.update);
const storage=serving(100,64,50e9,2,25);
assert.equal(storage.independent,10e12);
assert.equal(storage.shared,150e9);
assert.equal(storage.loadMS,20);
assert.equal(storage.minimum,2);
const skewed=moe({...routing,skew:.5});
assert.deepEqual([skewed.activeHits,skewed.hotTokens,skewed.coldTokens],[9,136,8]);
assert.equal(skewed.epBytes,r.epBytes);
assert.equal(moe({...routing,skew:1}).covered,16);
const p1=2048*4096,p2=4096*6144;
assert.equal(vlm(video).projectorFLOPs,256*(4*p1+6*p2));
assert.equal(vlm({...video,strategy:"llm"}).projectorFLOPs,256*2*(p1+p2));
assert.equal(vlm({...video,strategy:"joint"}).projectorFLOPs,256*6*(p1+p2));
assert.equal(dit({...flow,rank:256}).lowRank,4*v.lowRank);
assert.equal(dit({...flow,rank:256}).boundaries,v.boundaries);
assert.equal(v.rollout,56828215531929600);
const joint=moe({...routing,policy:"joint"});
assert.deepEqual([joint.active,joint.routerTrain,joint.train],[744652800,75497472,10021404672]);
for(const [i,expected] of [[0,["1.46","102.29","27.47","0.18","119.08","7.30"]],[1,["11.01","111.85","37.03","1.38","238.49","55.06"]]]){
  const {base,ratio}=Object.values(presets)[i];
  const state=memory("50B",8192,1,1,.516,ratio);
  const partial=memory("50B",8192,1,1,.516,ratio,.5);
  const exportState=serving(100,64,base,2,25,ratio);
  const total=values=>values.reduce((x,y)=>x+y,0);
  const gb=x=>(x/1e9).toFixed(2);
  assert.deepEqual([16*state.train,total(state.lora),total(state.quant),exportState.adapter,exportState.shared].map(gb).concat(exportState.loadMS.toFixed(2)),expected);
  assert.equal(partial.crossover,state.crossover/2);
  assert.equal(partial.quant[0],.516*base/2+base+2*state.train);
}
console.log("LoRA finite differences, merged output, and six PEFT experiments passed.");
