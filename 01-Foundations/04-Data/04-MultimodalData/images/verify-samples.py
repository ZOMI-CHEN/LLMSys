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
