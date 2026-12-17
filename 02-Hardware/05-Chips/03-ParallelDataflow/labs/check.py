"""Run from the repository with python3 labs/check.py inside the chapter."""
import json
import math
import re
import subprocess
import tempfile
from pathlib import Path

article = Path(__file__).resolve().parents[1]
book = article.parents[2]
text = (article / "main.md").read_text()


def config(name):
    return json.loads((book / "configs" / f"llmsys-{name}.yaml").read_text())


def snippet(language):
    return re.search(r"```" + language + r"\n(.*?)```", text, re.S)[1]


dense, moe, video = map(config, ["50b", "500b-a40", "video"])
k, n = dense["hidden_size"], dense["ffn"]["intermediate_size"]
assert (k, n) == (6144, 30720)
assert 2 * k * n == 360 * 2**20
assert math.ceil(100 / (1 - 100 * (1/k + 1/n))) == 102
assert round(128 / (1 + 128/k + 128/n), 2) == 124.88
ffn = moe["ffn"]
assert (moe["hidden_size"], ffn["expert_intermediate_size"], ffn["routed_experts"],
        ffn["shared_experts"], ffn["top_k"]) == (6144, 2176, 256, 1, 16)
d, v = video["default"], video["vae"]
dims = [d["fps"] * d["duration_seconds"], d["height"], d["width"]]
compression = [v["temporal_compression"], *v["spatial_compression"]]
tokens = math.prod(math.ceil(math.ceil(x/c)/p)
                   for x, c, p in zip(dims, compression, v["patch"]))
seq = tokens + video["dit"]["condition_tokens"]
assert seq == 108256 and round(2*seq**2 / 2**30, 2) == 21.83
assert video["dit"]["layers"] * d["steps"] == 1200

# Execute the exact pedagogical examples, with no GPU required.
scope = {}
exec(snippet("python"), scope)
for p, q, k in [(3, 3, 3), (2, 5, 8), (8, 2, 1)]:
    ticks = [list(scope["active_macs"](p, q, k, t)) for t in range(p+q+k-2)]
    assert sorted(x for tick in ticks for x in tick) == [
        (i, j, h) for i in range(p) for j in range(q) for h in range(k)]
with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "add"
    test = """
int main(void) {
  float a[8]={0}, b[8]={0}, c[8];
  for (int i=0; i<8; ++i) {a[i]=i; b[i]=2*i;}
  add8(c,a,b);
  for (int i=0; i<8; ++i) if(c[i]!=3*i) return 1;
  return 0;
}
"""
    subprocess.run(["cc", "-std=c11", "-O3", "-x", "c", "-", "-o", exe],
                   input=snippet("c")+test, text=True, check=True)
    subprocess.run([exe], check=True)

# Compare blockwise softmax with a full-row reference.
scores = [1, 2, 5, -8, 4]
values = [3, -2, 10, 7, 1]
m, den, num = -math.inf, 0, 0
for i in range(0, len(scores), 2):
    block = scores[i:i+2]
    new = max(m, max(block))
    alpha = math.exp(m-new)
    weights = [math.exp(x-new) for x in block]
    den = den*alpha + sum(weights)
    num = num*alpha + sum(w*v for w, v in zip(weights, values[i:]))
    m = new
ref = sum(math.exp(x)*v for x, v in zip(scores, values)) / sum(map(math.exp, scores))
assert math.isclose(num/den, ref)
print("PASS: V1.2 configurations, article C/Python, online softmax")


import sys
sys.dont_write_bytecode = True
from route import evaluate
# Two waves of independent 1 x 128 groups, one BF16 weight per active MAC.
groups = [128, n // 128 - 128]
rates = [g * 128 * 2 for g in groups]
assert sum(groups) / (128 * len(groups)) == .9375
assert rates == [32 * 1024, 28 * 1024]
assert sum(rates) * dense["hidden_size"] == 360 * 2**20
assert abs(2 * math.erf(math.sqrt(2)) - 1.909) < .001
messages = 2 * moe['layers']
payload = messages * moe['hidden_size'] * 2
assert payload == 1.125 * 2**20
def batch_us(b):
    return messages * 1.0 + b * payload * 1e6 / (96 * 2**30)
assert [round(x, 2) for x in (batch_us(1), batch_us(8), batch_us(8)/8)] == [
    107.44, 187.55, 23.44]
assert (108000**2,30*3600**2,3600*30**2)==(11664000000,388800000,3240000)
sweep = subprocess.check_output(["node", "-e", """
const {route,placement}=require('./model')
const rows=[]
for (const t of [1,16,32,64,128,256,512,1024,2048,4096])
 for(const p of [16,32,64,128])
  for(let h=0;h<=100;h+=5){
   const {use,loads}=route(t,256,16,h,p)
   rows.push([t,p,h,use,placement(loads,false).ratio,placement(loads,true).ratio])
  }
console.log(JSON.stringify(rows))
"""],cwd=article/'labs')
for t, tile, hot, *results in json.loads(sweep):
    assert tuple(results)==evaluate(hot,t,tile)
print('PASS: 840 MoE points, partitioning, GELU, AF and video')
