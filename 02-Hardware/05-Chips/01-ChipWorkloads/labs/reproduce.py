"""Run python3 reproduce.py in labs/. Requires Node.js and the LLMSys checkout.
Source data: SemiAnalysisAI/microbench-blackwell, commit 9a068d853d5c3676939eb46fe21ff6d6a2a4133b,
compare_mem_throughput/. Bandwidth values in the input CSVs are B/s.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
subprocess.run(['node', 'check.cjs'], cwd=here, check=True)
w09 = json.loads(subprocess.check_output([
    sys.executable, 'scripts/run_reference_workload.py', '--id', 'W09'
], cwd=root))['W09']
assert w09['input_tokens']['backbone_input_tokens'] == 4352
assert w09['language_prefill']['body_matmul_flops'] == 412130029338624
assert w09['language_prefill']['attention_flops'] == 4966123044864
copies = []
for name in ['ldgsts_tput.csv', 'tma2d_tput_results.csv']:
    best = {}
    with (here / name).open(newline='') as source:
        for row in csv.DictReader(source):
            if 'BytesInFlightPerSM' in row:
                b = int(row['BytesInFlightPerSM'])
            else:
                b = 1
                for key in ['CTAsPerSM', 'NumStages', 'ThreadsPerBlock', 'LoadBytes']:
                    b *= int(row[key])
            best[b] = max(best.get(b, 0), float(row['DRAMBandwidthBps']) / 1e12)
    copies.append(best)
    print(name, 'KiB/SM, TB/s')
    for kib in [4, 16, 32, 64]:
        print(kib, round(best[kib * 1024], 3))

w01 = json.loads(subprocess.check_output([
    sys.executable, 'scripts/run_reference_workload.py', '--id', 'W01'
], cwd=root))['W01']
assert w01['total_flops'] == 299785915378805860466688
print('W01 PFLOP/s for 30 days', w01['total_flops']/1e15/(30*86400))
for file, layers, width in [('50b', 64, 30720), ('500b-a40', 48, 2176)]:
    model = json.loads((root/'configs'/f'llmsys-{file}.yaml').read_text())
    assert model['layers'] == layers and model['hidden_size'] == 6144
    ffn = model['ffn']
    assert ffn.get('intermediate_size', ffn.get('expert_intermediate_size')) == width
    if layers == 48:
        assert (ffn['top_k'], ffn['routed_experts'], ffn['shared_experts']) == (16, 256, 1)
    else:
        assert model['attention']['gdn']['state_dtype'] == 'fp32'

# Evaluate the same model as the HTML labs. Cross-check counts independently.
rows = json.loads(subprocess.check_output(['node', '-e', """
const {base, phases, update, pairs, reduceCost, grouped, gemm}=require('./model')
const c={...base,skew:25,net:100,alpha:2,overlap:50,ns:10}
const rows=[]
for(let m=1;m<=8192;m*=2){
 const a=phases(m,c)
 rows.push([m,a[0].F,a[0].ideal,...a.map(o=>o.t),grouped(m,25,c).cost,
  ...reduceCost(6144,m,c).map(v=>v.t),...pairs(m,1),
  ...[0,1].map(kind=>m>=128?update(m,0,{...c,kind}).rate:null)])
}
console.log(JSON.stringify(rows))
"""], cwd=here))
for m, flops, volume, *_ in rows:
    assert flops == 2*m*6144*30720
    assert volume == 2*(m*(6144+30720)+6144*30720)
with (here/'baseline.csv').open('w', newline='') as dest:
    out = csv.writer(dest, lineterminator='\n')
    out.writerow('M,FLOP,ideal_B,fwd_us,dgrad_us,wgrad_us,grouped_us,separate_us,norm_us,residual_us,quant_us,ffn_FLOP,gqa_FLOP,dsa_FLOP,index_FLOP,dense_tok_s,moe_tok_s'.split(','))
    out.writerows(rows)

# Split the shared estimator into disjoint categories and reconcile each row.
sys.path.insert(0, str(root / 'scripts'))
from estimate_model_flops import estimate
from llmsys_common import load_config, get_ngram


def composition(cfg, length):
    x = estimate(cfg, 'train', length)
    d, n, f = cfg['hidden_size'], cfg['layers'], cfg['ffn']
    idx = cfg['attention'].get('indexer')
    width = (f['expert_intermediate_size'] * (f['top_k'] + f['shared_experts'])
             if idx else f['intermediate_size'])
    ffn = 18 * n * d * width * length
    router = 6 * n * d * f.get('routed_experts', 0) * length
    index = 0
    if idx:
        q = cfg['attention']['q_rank']
        h, a = idx['query_heads'], idx['head_dim']
        index = 6 * (n // idx['sharing_group']) * (q*h*a+d*a+d*h) * length
    g = x['gdn_breakdown']
    gdn = sum(g.get(k, 0) for k in ('qkv_projection','gate_and_decay_projections','output_projection'))
    ng = 6 * get_ngram(cfg)['matmul_params_per_token'] * length
    proj = x['body_matmul_flops'] - ffn - gdn - router - index - ng
    parts = [ffn, proj, x['attention_flops'], gdn+x['gdn_convolution_flops'],
             index+x['indexer_score_flops'], router, x['lm_head_flops'], ng,
             g.get('output_norm_and_gate_forward', 0)]
    assert sum(parts) == x['total_flops'] and min(parts) >= 0
    return [v / length / 1e9 for v in parts]


series = {}
for model in ['50b', '500b-a40']:
    cfg = load_config('llmsys-'+model)
    series[model] = [composition(cfg, 2**i) for i in range(11, 18)]
    print(model, series[model][2], [round(sum(row),3) for row in series[model]])
copy = [[b/1024, copies[0][b], copies[1][b]] for b in sorted(copies[0].keys() & copies[1].keys())]
print('Matched KiB and TB/s', copy)
(here/'workload-data.js').write_text('// Generated by reproduce.py\nconst trainingData = ' +
    json.dumps(series) + '\nconst copyData = ' + json.dumps(copy) + '\n')
