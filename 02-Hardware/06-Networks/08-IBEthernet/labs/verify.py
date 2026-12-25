"""From this directory run python3 verify.py with Python 3 and Node.js 18+."""
from pathlib import Path
import json
import subprocess
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / 'scripts'))
from llmsys_common import backbone, get_ngram
import estimate_memory
import estimate_communication

m = backbone('moe')
a, f = m['attention'], m['ffn']
data = json.loads(subprocess.check_output(['node', 'verify.js'], cwd=here))
assert data['spec'] == dict(layers=m['layers'], latent=a['kv_rank'], rope=a['rope_dim'],
                            group=a['indexer']['sharing_group'], index=a['indexer']['head_dim'],
                            d=m['hidden_size'], E=f['routed_experts'], k=f['top_k'], b=2)
memory = estimate_memory.estimate(m, 32768, 1, 'bf16', 'bf16')
assert memory['language_kv_bytes'] == 32768 * data['kv'] == 1912602624
def comm(model):
    return estimate_communication.estimate(backbone(model), 1024, 'bf16', 1, 8, 'bf16', False, 1)
assert comm('moe')['ep_one_direction_per_layer_bytes'] == data['bytes']
dense = comm('dense')['dp_ring_allreduce_per_rank_send_bytes']
# The estimator excludes both table and projection when ngram=False. Restore only the projection.
dense += get_ngram(backbone("dense"))["projection_params"] * 2 * 2 * 7 / 8
assert dense == 176458132480
assert 64*400*2/1000 == 51.2 and 144*800/1000 == 115.2
print('KV/token, one-way dispatch, dense ring/rank (B):',data['kv'], data['bytes'],dense)
for v in data['wire']:
    print('wire, time (us), GB/s:',v['wire'],round(v['time'],4),round(v['bw'],4))
print('stripe h policy flows access fabric total p99 fine (us)')
for r in data['results']:
    print(*(round(v,3) for v in r.values()))
print('Max relative change vs 0.25 us:',max(abs(r['total']/r['fine']-1) for r in data['results']))
print('ECMP time / Spray time, seeds 63..73:', min(data['delta']),max(data['delta']))
