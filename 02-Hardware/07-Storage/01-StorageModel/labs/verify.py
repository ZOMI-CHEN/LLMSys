"""Recompute the examples with Python and compare the browser model with independent oracles."""
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from llmsys_common import backbone, cache_components, load_config
from verify_model_params import evaluate


def close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10):
        raise AssertionError((a, b))


def js_batch(groups):
    script = """
    const s=require('./model.js'), inputs=JSON.parse(require("fs").readFileSync(0,"utf8"));
    console.log(JSON.stringify([s.models,s.embedding,s.row,
      inputs[0].map(s.load),inputs[1].map(s.lookup),
      inputs[2].map(p=>s.timeline(p, 512).at(-1).done)]));
    """
    return json.loads(subprocess.check_output(["node", "-e", script], cwd=HERE,
                                               text=True, input=json.dumps(groups)))


def check_article():
    body = (HERE.parent / "main.md").read_text()
    snippet, = re.findall(r"```python\n(.+?)```", body, re.S)
    out = subprocess.check_output([sys.executable, "-c", snippet], text=True)
    assert json.loads(out) == [0.1, 80.55056, 80.96016, 81.36976, 81.77936]
    for name in ("dense", "moe"):
        state = cache_components(backbone(name), 32768, 1, "bf16")
        print(name, "32K bytes", state)
    used = sum(cache_components(backbone("dense"), 32768, 1, "bf16").values())
    budget = (192 - 16) * 10**9 - 50416609280 * 2
    assert used == 2353528832 and budget // used == 31
    assert (budget - 8 * 10**9) // used == 28
    assert 32 * used - budget == 146141184
    close(50416609280 * 16 / 1e9, 806.66574848)
    close(256 * (1 - (15 / 16)**32), 223.54207068748792)
    close(4 * 1920 * 1080 * 3 * 30 / 1e9, 0.746496)
    video = load_config("llmsys-video")
    d, vae = video["default"], video["vae"]
    nt = d["fps"] * d["duration_seconds"] // vae["temporal_compression"]
    nh, nw = (d[k] // c for k, c in zip(("height","width"), vae["spatial_compression"]))
    assert nt * nh * nw * vae["latent_channels"] * 2 == 13824000
    n = nt * nh * nw // math.prod(vae["patch"]) + video["dit"]["condition_tokens"]
    assert n * video["dit"]["hidden_size"] * 2 == 1330249728
    close(8 * 64 * 4.8 / 8, 307.2)
    close(8 * 16 * 64 * 5.2 / 8, 5324.8)
    assert [160 / b for b in (10,25,100,500,1000)] == [16,6.4,1.6,0.32,0.16]


def oracle(p, count):
    # Deterministic tandem pipeline, initially empty. Fill q slots, then reuse
    # each after one full trip or q serialized service times, whichever is longer.
    q = min(p["depth"], p["ready"])
    read = p["grain"] / (1000 * p["source"])
    send = 1.024 / p["link"]
    trip, slow = p["latency"] + read + send, max(read, send)
    if count == 0:
        return 0.1
    waves, pos = divmod(count-1, q)
    return 0.1 + trip + waves * max(trip, q * slow) + pos * slow


def check_models():
    base = dict(model="Dense", dtype="BF16", scope="表", path="暂存", capacity=192,
                reserve=16, ssd=25, dram=200, link=50, write=500)
    loads = [dict(base, model=m, dtype=d, scope=t, path=path, ssd=s, link=x, write=w)
             for m,d,t,path,s,x,w in itertools.product(
                 ("Dense","MoE"), ("BF16","INT8","INT4"), ("表","Backbone","完整"),
                 ("暂存","直达"), (25,100,500), (50,200), (500,10))]
    probes = [dict(grain=g*1024, latency=l, depth=q, ready=c, hit=h, window=w, source=s, link=x)
              for (g,l,s,x),q,c,h,w in itertools.product(
                  ((4,80,10,25),(1,1,100,25),(16,0.1,5,100),(1,0.1,500,5)),
                  (32,1,2,4,256), (512,2), (90,0,99,99.7,99.8,100), (40,0,100))]
    steady = probes[::18]
    models, table, row, loaded, observed, long_runs = js_batch([loads, probes, steady])
    for name, m in models.items():
        cfg = backbone(name.lower())
        ref = evaluate(cfg)
        assert m["params"] == ref["backbone_params_including_ngram_projection"]
        assert m["active"] == ref["nominal_active_backbone_params"]
        assert m["layers"] == cfg["layers"]
        assert m["experts"] == (ref["backbone"]["ffn_params"] if name == "MoE" else 0)
        assert table == ref["ngram"]["table_params"]
        assert 4 * row == 2 * ref["ngram"]["lookup_elements_per_token"]
    for p, r in zip(loads, loaded):
        params = models[p["model"]]["params"]
        n = {"表":table, "Backbone":params, "完整":params+table}[p["scope"]]
        gb = n * {"BF16":2, "INT8":1, "INT4":0.5}[p["dtype"]] / 1e9
        close(r["gb"], gb)
        close(r["spare"], 176-gb)
        close(r["time"], max(gb/p["ssd"], gb/p["link"], gb/p["write"],
                             2*gb/200 if p["path"]=="暂存" else 0))
    assert loaded[0]["time"] == 6.4
    for p,r in zip(probes,observed):
        # Independent enumeration of all hit/miss masks instead of binomial coefficients.
        h = p["hit"]/100
        events = []
        for mask in itertools.product([0,1], repeat=4):
            prob = math.prod(1-h if bit else h for bit in mask)
            events.append((oracle(p,sum(mask)),prob))
        close(r["mean"], sum(t*a for t,a in events))
        close(r["wait"], sum(max(0,t-p["window"])*a for t,a in events))
        close(r["lowerBytes"], 4*(1-h)*p["grain"])
        close(r["linkBytes"], 4*(1-h)*1024)
        close(r["misses"], 4*(1-h))
        cdf = 0
        for time, prob in sorted(events):
            cdf += prob
            if cdf >= 0.99 - 1e-12:
                close(r["p99"], time)
                break
    for p, end in zip(steady,long_runs):
        close(end,oracle(p,512))
        q = min(p["depth"],p["ready"])
        period = (oracle(p,q+1)-oracle(p,1))/q
        close(observed[probes.index(p)]["bandwidth"],1.024/period)
    print("load", len(loads), "lookup",len(probes), "512-row streams",len(steady))
    print("default", {k:observed[0][k] for k in ("mean","wait","p99","bandwidth","saturation")})
    print("hit threshold", 0.99**0.25)


if __name__ == "__main__":
    check_article()
    inputs = list(itertools.product((4096, 65536, 1048576), (1, 4, 32, 128), range(10, 501, 10)))
    script = """const s=require('./model.js');
    const tests=JSON.parse(require('fs').readFileSync(0,'utf8'));
    console.log(JSON.stringify(tests.map(args => s.steadyIO(...args, 10))));"""
    rows = json.loads(subprocess.check_output(["node","-e",script], cwd=HERE,
                                               input=json.dumps(inputs), text=True))
    assert len(rows) == len(inputs)
    for (size, q, us), r in zip(inputs, rows):
        close(r["iops"] * us * 1e-6, q)
        close(r["required"] * 1e9, size * q / (us * 1e-6))
        close(r["minimumUs"] * 1e-6 * 10**10, size * q)
        assert r["feasible"] == (size * q <= us * 10000)
    print(len(rows), "steady I/O cases passed")
    check_models()
    print("PASS")
