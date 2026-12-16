"""Recompute the article's samples without downloading models or datasets."""
from math import floor, isclose
from pathlib import Path
import json
import sys

repo = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(repo / "scripts"))
from estimate_multimodal_workload import estimate
from llmsys_common import load_config

# Use actual W09 parameters, including the front end shared by both backbones.
workloads = json.loads((repo / "configs/reference-workloads.yaml").read_text())
w09 = workloads["workloads"]["W09"]
result = estimate(load_config("llmsys-omni"), w09["width"], w09["height"],
                  w09["frames"], w09["text_tokens"])
assert result["raw_visual_patch_tokens"] == 16384
assert result["visual_tokens"] == 4096
for backbone in ("llmsys-50b", "llmsys-500b-a40"):
    elements = result["backbone_input_tokens"] * load_config(backbone)["hidden_size"]
    assert elements * 2 == 51 * 2**20

# Deterministic quadrature over event phase: count actual samples hitting [start, end).
for fps, expected in ((0.5, .25), (1, .5), (2, 1)):
    period = 1 / fps
    starts = [(i + .5) * period / 4000 for i in range(4000)]
    hits = sum(start <= period < start + .5 for start in starts)
    assert hits / len(starts) == expected

frames = 81
assert (frames - 1) % 4 == 0
latent_bytes = (1 + (frames - 1) // 4) * (720 // 8) * (1280 // 8) * 16 * 2
assert latent_bytes == 9676800
assert 1 + floor((160000 - 400) / 160) == 998
for rate, channels, width, mb in [(16000, 1, 2, 115.2), (24000, 1, 2, 172.8),
                                   (44100, 2, 2, 635.04), (48000, 2, 3, 1036.8)]:
    assert isclose(3600 * rate * channels * width / 1e6, mb)

source_box = (48, 310, 390, 490)
translated = [(v - origin) / 2 for v, origin in zip(source_box, (32, 256, 32, 256))]
assert translated == [8, 27, 179, 117]
event, caption = (5.5, 6.0), (5.8, 6.3)
intersection = min(event[1], caption[1]) - max(event[0], caption[0])
assert isclose(intersection / (max(event[1], caption[1]) - min(event[0], caption[0])), .25)
mask = [True] * 20 + [False] * 80
pixel_errors = [1] * 20 + [.1] * 8 + [0] * 72
assert isclose(sum(e for e, m in zip(pixel_errors, mask) if not m) / mask.count(False), .01)
print("W09, phase sweep, causal VAE, audio framing, crop, temporal IoU and edit mask verified.")

# Record-level invariants remain checkable without models or an external connection.
for duration in (100, 200, 250, 500, 1000, 1300, 2000):
    for shift in range(-1000, 1001, 25):
        overlap = max(0, min(duration, shift+duration)-max(0, shift))
        score = overlap / (2*duration-overlap)
        assert isclose(score, max(0, duration-abs(shift)) / (duration+abs(shift)))
        assert (score >= .5) == (3*abs(shift) <= duration)
assert round(575 / 2025, 3) == .284
assert (1024+2*1024)**2/1024**2 == 9
assert (1024+2*256)**2/1024**2 == 2.25
assert 261+182+45+2*(48*74//4 + 2) == 2268
assert 2048 - 1334 == 714
for steps in (8, 500):
    delayed = {(t+q, q) for t in range(steps) for q in range(4)}
    assert len(delayed) == 4*steps
    assert len({i for i, q in delayed}) == steps + 3
assert 500*4*10//8 == 2500 and 500*4*2 == 4000
assert 2*12.5*16 == 400
counts = Path(__file__).with_name('pusht-counts.js').read_text()
data = json.loads(counts.split('=',1)[1].strip().rstrip(';'))
assert data['modes'] == ['Uniform','Motion','Event','Hybrid']
for rows in data['counts']:
    for f, F, s, S, c, n, err in rows:
        assert (F, S, n) == (691, 591, 25650)
        assert 0 <= f <= F and 0 <= s <= S and 0 < c <= n and err >= 0
for m, recall, miss in [(0, 60.0, 43.8), (2, 48.4, 24.9), (3, 58.0, 32.0)]:
    f, F, s, S, *_ = data['counts'][m][data['budgets'].index(16)]
    assert round(100*(f+s)/(F+S), 1) == recall and round(100*(1-s/S), 1) == miss
for m, fast in [(0, 89.6), (1, 96.2)]:
    f, F, *_ = data['counts'][m][data['budgets'].index(32)]
    assert round(100*f/F, 1) == fast
print("Alignment sweep, quadratic term, document slots, codebook layouts and PushT rates verified.")
