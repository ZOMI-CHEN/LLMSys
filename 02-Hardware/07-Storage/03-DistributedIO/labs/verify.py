"""Recompute both experiments. Run with Python 3 and Node.js from the repo."""
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
MB = 1024 ** 2


def split_read(x, size, chunk, targets):
    dst = 0
    while dst < size:
        j, u = divmod(x + dst, chunk)
        length = min(chunk - u, size - dst)
        yield targets[j % len(targets)], j, u, length, dst
        dst += length

def check_reads():
    # Independent diagnostic for the fixed-width teaching example.
    data = b"".join(bytes([i]) * MB for i in range(12))
    order = [0, 1, 2, 3]
    with tempfile.TemporaryDirectory() as d, ThreadPoolExecutor(4) as pool:
        files = [Path(d) / str(i) for i in order]
        for j in range(12):
            with files[j % 4].open("ab") as out:
                out.write(data[j * MB:(j + 1) * MB])

        def read(part):
            device, j, offset, length, dst = part
            with files[device].open("rb") as f:
                return dst, os.pread(f.fileno(), length, j // 4 * MB + offset)

        for start, size in [(0, 0), (1, 4096), (MB-1, 3), (7*MB//2, 2*MB),
                            (0, 12*MB), (8*MB-1, 4*MB+1), (12*MB-1, 1)]:
            parts = list(split_read(start, size, MB, order))
            buf = bytearray(size)
            for dst, block in pool.map(read, reversed(parts)):
                buf[dst:dst+len(block)] = block
            assert buf == data[start:start+size]
            assert sum(part[3] for part in parts) == size
        assert [next(split_read(i*MB, MB, MB, order))[0] for i in range(4)] == order
        assert [next(split_read(i*4*MB, MB, MB, order))[0] for i in range(4)] == [0]*4
    print("PASS 7 positional reads across four files, including reversed chunk order")


def check_models():
    raw = subprocess.check_output(["python3", "scripts/verify_model_params.py"], cwd=ROOT)
    dense, moe = json.loads(raw)
    assert moe["nominal_active_backbone_params"] == 39340422144
    expected = [500000000000, moe["backbone_params_including_ngram_projection"],
                moe["known_base_params"], dense["known_base_params"]]
    # Run the exact same module used by the embedded pages.
    js = """
    const m = require('./model.js');
    const node = opt => m.node({...m.nodeDefault,...opt});
    const cluster = opt => m.cluster({...m.clusterDefault,...opt});
    const sweep = [];
    for (const g of m.gpus) for (const n of m.nodes)
      for (const hot of [0,5,10,80]) for (const f of [80,800,4096])
        for (const write of [0,25,90]){
          const cfg={g,n,hot,f,write};
          sweep.push([cfg,cluster(cfg)]);
        }
    console.log(JSON.stringify({
      weights:Object.keys(m.models).map(model=>['FP8','BF16'].map(dtype=>node({model,dtype}).w)),
      products:Object.keys(m.profiles).map(profile=>cluster({profile,n:2,g:64,f:4096}).rate),
      baseline:node({}), low:node({p:24}), sparse:node({kb:4}), group:cluster({}),
      hits:Array.from({length:201},(_,i)=>node({hit:i/2})), sweep
    }));
    """
    result = json.loads(subprocess.check_output(["node", "-e", js], cwd=HERE))
    for (fp8, bf16), count in zip(result["weights"], expected):
        assert round(fp8*1e9) == count and round(bf16*1e9) == count*2
    a = result["baseline"]
    assert a["times"] == [25, 12.5, 500/24, 500/24]
    assert (a["per"], a["cover"], a["low"], a["optimum"]) == (3, .75, .25, .625)
    assert not result["low"]["possible"]
    assert math.isclose(result["sparse"]["rate"], 1.6384)
    for i, a in enumerate(result["hits"]):
        assert math.isclose(a["t"], max((500-2.5*i)/24, 2.5*i/40, 500/64))
        assert sum(a["bytes"]) == 500 or math.isclose(sum(a["bytes"]), 500)
        assert (a["cover"] >= 1) == (i >= 50)
    assert result["products"] == [80, 180, 230, 100, 200]
    group = result["group"]
    assert group["finish"] == [40,42,38,44,41,100,43,39]
    assert sum(group["finish"])/8 == 48.375 and group["exposed"] == 20
    for cfg, out in result["sweep"]:
        n, g = cfg["n"], cfg["g"]
        c = 40 * (100-cfg["write"])/100
        h = cfg["hot"]/100
        fractions = [(1-h)/n]*n
        fractions[0] += h
        time = max([1/cfg["f"]] + [x/c for x in fractions])
        assert math.isclose(1/time, out["rate"])
        assert math.isclose(min(1,1/time/(4*g)), out["cover"])
        # Verify the integer boundary with an independent service test.
        def meets(k):
            return cfg["f"] >= 4*g and 4*g*(h+(1-h)/k) <= c+1e-10
        k = out["threshold"]
        if k is None:
            assert cfg["f"] < 4*g or 4*g*h >= c
        else:
            assert meets(k) and (k == 1 or not meets(k-1))
    print("PASS frozen models, 201 cache ratios and",len(result["sweep"]),"cluster cases")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_reads()
    check_models()
    assert 800/8/8 == 12.5 < 35 < 400/8 == 50
    assert round(100*2**50/1e15,1) == 112.6
    assert round(64*2**50/1e15) == 72
    assert round(240*20*30.72/1000,1) == 147.5
    assert 240*20 == 4800 and 240*2*400/8 == 24000
    assert math.isclose(20*30.72/(16*15.36), 2.5)
    assert [round(v*2**40/1e12,2) for v in [.96,4.67,.25,3.23,3,6.3,10.8]] == [1.06,5.13,.27,3.55,3.30,6.93,11.87]
    assert 180*16 == 2880 and 180*2*200/8 == 9000
    assert math.isclose(2880*15.36/2,22118.4)
    assert round(20*2**50/1e12) == 22518
    assert round((20*2**50/1e12/22118.4-1)*100,1) == 1.8
    assert round(6.6*2**40/1e12,2) == 7.26
    assert [math.ceil(24e9*80e-6/s) for s in [4096,MB]] == [469,2]
    assert [round(40/(.1+.9/n),2) for n in [32,64]] == [312.2,350.68]
    print("PASS capacity, throughput, queue depth and skew examples")

