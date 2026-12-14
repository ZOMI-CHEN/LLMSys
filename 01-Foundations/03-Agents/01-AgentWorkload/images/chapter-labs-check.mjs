import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import * as M from './chapter-labs-models.mjs';
import H from '../../03-AgentApplications/images/harness-lab.js';

const {reports}=JSON.parse(readFileSync(new URL('./report-fixture.json',import.meta.url)));
assert.deepEqual([[1,0,false],[3,0,true],[3,0,false],[3,1,false]].map(([s,c,b])=>M.schedule(s,c,12,b).makespan),[42,19,16,20]);
for(const slots of M.range(6,1)) for(const barrier of [false,true]) for(const fee of [0,1,2]) {
  const run=M.schedule(slots,fee,12,barrier);
  assert.equal(run.events.length,7);
  assert.ok(run.critical.has('V')&&run.utilization<=1);
  for(const e of run.events) {
    assert.ok(e.deps.every(id=>run.events.find(d=>d.id===id).finish<=e.start));
    assert.ok(run.events.every(other=>other===e||other.worker!==e.worker||other.finish<=e.start||e.finish<=other.start));
  }
}
assert.equal(M.topology(8,'Star',-1).edges.length*3*500,21000);
assert.equal(M.topology(8,'Fully Connected',-1).edges.length*3*500,84000);
assert.equal(M.topology(8,'Star',0).reach,0);
assert.equal(M.topology(8,'Chain',-1).diameter,7);
assert.deepEqual(M.reliability(1,.95),[.95,.96,.9875,.996]);
assert.equal(M.prefixRounds(0,0).newCompact[2],20);
assert.equal(M.prefixRounds(0,0).newFull[2],5);
assert.equal(M.readMemory(11,11,'internal','版本化').chosen.lang,'English');
assert.equal(M.readMemory(11,20,'internal','版本化').chosen.lang,'Chinese');
assert.equal(M.readMemory(19,20,'internal','版本化').chosen.lang,'Chinese');
assert.equal(M.readMemory(18,20,'external','版本化').chosen.lang,'English');
assert.equal(M.auditRun(reports,3,5,2,'clear').accepted,false);
assert.equal(M.auditRun(reports,0,12,1,'silent').accepted,false);
assert.equal(M.auditRun(reports,3,12,1,'silent').accepted,true);
assert.equal(M.recover(reports,4,'任务检查点').duplicates,1);
assert.equal(M.recover(reports,4,'持久操作标识').duplicates,0);
assert.equal(M.recover(reports,4,'持久操作标识').accepted,true);
assert.equal(M.selectionBias(.6,50,100).toFixed(4),'0.7682');
const best=M.range(60,1).reduce((a,k)=>H.checkpoint(60,k,.05,.5)<H.checkpoint(60,a,.05,.5)?k:a,1);
assert.equal(best,4);
assert.deepEqual([1,4,10].map(k=>H.checkpoint(60,k,.05,.5).toFixed(1)),['93.2','75.8','83.4']);
assert.equal(M.scaling(reports,24,14,'预算').length,6);
for(const transfer of ['相近报告','故障类型变化']) {
  const runs=M.improve(reports,7,transfer,41);
  assert.equal(new Set(runs.map(r=>r.source[0].test)).size,1);
  assert.equal(new Set(runs.map(r=>r.target[0].gain)).size,1);
  assert.ok(runs.every(r=>r.target.at(-1).budget===168));
  assert.notDeepEqual(runs[2].source.at(-1).order,runs[3].source.at(-1).order);
}
console.log('Verified chapter 4 simulation baselines and boundaries.');
