"""Run python3 labs/verify.py from this section. Requires Node.js and the book scripts."""
import json
import runpy
import math
import re
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "scripts"))
from llmsys_common import backbone, cache_components, load_config, omni_params, block_params
import estimate_multimodal_workload as inputs
import estimate_model_flops as language
import estimate_video_workload as video

model = backbone("moe")
omni = load_config("llmsys-omni")
movie = load_config("llmsys-video")
assert omni_params(omni, model)["known_extension_params"] == 7059866112
source = (here.parent / "main.md").read_text()
examples = {}
for block in re.findall(r"```python\n(.*?)\n```", source, re.S):
    exec(block, examples)


class Frame:
    shape = (896, 1792, 3)

    def __getitem__(self, slices):
        return tuple(len(range(*part.indices(size))) for part, size in zip(slices, self.shape))


frames = [(i / 20, Frame()) for i in range(1200)]
crops = list(examples["revisit"](frames, lambda im: "36"))
assert len(crops) == 11 and crops[0][2:] == ("36", (224, 448))
assert examples["positions"](224, 448, 11, temporal=1)[1] == 1408
assert language.estimate(model, "prefill", 1408, past=16384, ngram=False,
                         logits="last")["total_flops"] == 127440003268608


def run_js(method, cases):
    code = """const m=require('./model.js')
    const cases=JSON.parse(require('fs').readFileSync(0,'utf8'))
    console.log(JSON.stringify(cases.map(args=>m[process.argv[1]](...args))))"""
    return json.loads(subprocess.check_output(["node", "-e", code, method], cwd=here,
                                              input=json.dumps(cases), text=True))


cases = [(side, 2, 60, 2, 2, 0) for side in (224, 448, 896, 1344)]
cases += [(448, 2, 60, 2, 2, 100), (448, 2, 60, 2, 1, 0),
          (225, 1, 5, 4, 4, 50), (1344, 8, 180, 1, 1, 100)]
for args, x in zip(cases, run_js("budget", cases)):
    side, fps, seconds, merge, temporal, mel = args
    omni["vision"]["spatial_merge"] = merge
    omni["video_temporal"]["temporal_merge"] = temporal
    frames = seconds * fps
    r = inputs.estimate(omni, side, side, frames, 1024, seconds * mel)
    shape = examples["positions"](side, side, frames, 1024, seconds * mel, merge, temporal)
    assert shape == (r["raw_visual_patch_tokens"], r["visual_tokens"], r["backbone_input_tokens"])
    assert (x["visual"], x["audio"], x["S"]) == (shape[1], r["audio_tokens"], shape[2])
    cache = cache_components(model, x["S"], 1, "bf16")
    assert sum(cache.values()) == x["cache"] * 2**30
    added = cache_components(model, x["visual"], 1, "bf16")
    assert (added["main_kv_bytes"], added["index_key_bytes"]) == (x["kv"]*2**30, x["index"]*2**30)
    f = language.estimate(model, "prefill", x["S"], ngram=False, logits="last")
    # JSON.stringify serializes large doubles to their shortest decimal representation.
    for actual, expected in [(x["core"], f["attention_flops"]), (x["score"], f["indexer_score_flops"]),
                             (x["total"], f["total_flops"])]:
        assert abs(actual - expected) <= (0 if expected < 2**53 else math.ulp(float(expected)))
    modules = omni_params(omni, model)["modules"]
    assert x["projector"] == 2 * x["visual"] * modules["visual_projector"]
    weights = modules["vision_encoder"] - block_params(omni["vision"])["norm_params"]
    assert x["vit"] == 2 * shape[0] * (weights + 2 * 32 * 2048 * shape[0] // frames)

for n in (80882, 80883):
    f = language.estimate(model, "prefill", n)
    assert (f["indexer_score_flops"] >= f["attention_flops"]) == (n == 80883)
for args in [(1280, 120, 30, 1), (640, 120, 15, 2), (320, 1, 1, 1)]:
    w, frames, steps, branches = args
    x = run_js("dit", [args])[0]
    f = video.estimate(movie, model, w, w*9//16, frames, steps, branches=branches)
    assert x["grid"] == f["patch_grid"]
    for key in ("linear", "attention", "total"):
        assert math.isclose(x[key], f[key+"_flops"], rel_tol=1e-14)
assert [x["count"] for x in run_js("mask", [(k, 4, 4) for k in range(4)])] == [26, 36, 36, 42]
assert [x["hits"] for x in run_js("samples", [(1250, 200, 8)])[0]] == [0, 2]
results = run_js("revisit", [(2, 300, 0), (20, 300, 0), (20, 300, 60), (20, 100, 0)])
assert [x["answer"] for x in results] == ["证据不足", "已经切换", "证据不足", "尚未切换"]
assert results[1]["tokens"] == 1408
print("PASS: article code, input grids, BF16 cache, encoder, projection, DSA, DiT, masks and sampling")

baseline=run_js("budget", [()])[0]
assert baseline["S"] == 19384
for mel in [0,100]:
    for toggle in [0,1]:
        x=run_js("budget",[(448,2,60,2,2,mel,toggle,11)])[0]
        assert x["final"]==17792+30*mel
        inc=language.estimate(model,"prefill",1408,past=x["S"],ngram=False,logits="last")
        assert inc["total_flops"]==x["incremental"]
        assert x["read"]==sum(cache_components(model,x["final"],1,"bf16",selected_history=True).values())/2**20
        assert x["cache"]==x["mainGiB"]+x["indexGiB"]
        assert x["total"]==language.estimate(model,"prefill",x["S"],ngram=False,logits="last")["total_flops"]+toggle*1024*25165824
        assert x["decode15"]==language.estimate(model,"decode",x["final"],ngram=bool(toggle),output=15)["total_flops"]
        assert x["audioCost"]==(6821019648000 if mel else 0)
        assert x["roiVit"]==24958734434304 and x["roiProj"]==165356240896
experiment=runpy.run_path(str(here/"meeting.py"))
data=json.loads((here/"meeting-data.js").read_text().split("=",1)[1])
assert data["rows"]==experiment["summarize"](data)
case=data["clips"][12]
pair=[experiment["evaluate"](case,"revisit",8,t) for t in case["beeps"]]
assert pair[0]["samples"]==pair[1]["samples"] and [r["result"] for r in pair]==[-1,1]
print("PASS: W09, N-gram switch, ROI, full-prefix reads, meeting curves and audio reversal")
