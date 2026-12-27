"""Run python3 verify.py inside the book tree to compare with the shared model code."""
from pathlib import Path
import json, subprocess, sys
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / 'scripts'))
from verify_model_params import backbone, evaluate
from llmsys_common import cache_components

script = """
const m=require('./memory.js'), rows=[];
for (const model of ['Dense','MoE']) for (const batch of [1,8,12,128])
 for (const context of [4,8,16,32,64,128])
   rows.push({model,batch,context,...m.workload({model,batch,context})});
console.log(JSON.stringify(rows))
"""
rows = json.loads(subprocess.check_output(['node', '-e', script],cwd=here))
for r in rows:
    model, B, S = r['model'].lower(), r['batch'], r['context']*1024
    cfg = backbone(model)
    assert r['W']*2 == evaluate(cfg)['known_base_params']
    assert r['state'] == sum(cache_components(cfg,S+1,B,'bf16').values())
    read = cache_components(cfg,S,B,'bf16',selected_history=True)
    assert r['read'] == sum(read.values()) - read['convolution_state_bytes']//4
    write = cache_components(cfg,1,B,'bf16')
    assert r['write'] == sum(write.values()) - 3*write['convolution_state_bytes']//4
print(len(rows),'model, capacity and traffic checks passed')
