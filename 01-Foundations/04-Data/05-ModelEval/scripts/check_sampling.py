"""Reproduce evidence loss, not a model evaluation. Frame numbers start at zero."""
import json
from pathlib import Path
import imageio_ffmpeg

frames = imageio_ffmpeg.read_frames("images/station.mp4")
meta = next(frames)
count = sum(1 for _ in frames)
assert count == 40 and meta["fps"] == 4
# Manual annotation: front '16' fully visible with its center in the rightmost fifth.
event = {25, 26, 27}
rows = {}
for stride in (8, 4, 2, 1):
    hits = [sorted(event.intersection(range(start, count, stride))) for start in range(stride)]
    rows[stride] = dict(fps=meta["fps"]/stride, hits_by_phase=hits,
                        coverage=sum(map(bool, hits))/stride)
Path("results/sampling.json").write_text(json.dumps(rows, indent=2)+"\n")
print(rows)
