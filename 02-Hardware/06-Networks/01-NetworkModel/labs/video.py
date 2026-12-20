"""Verify the two temporal masks independently of the JavaScript implementation."""
import json
from math import ceil
from pathlib import Path


def copies(planes=30, ranks=4, radius=1):
    owner = [s * ranks // planes for s in range(planes)]
    total = 0
    for s, src in enumerate(owner):
        dst = {owner[q] for q in range(planes) if abs(q - s) <= radius}
        total += len(dst - {src})
    return total


if __name__ == "__main__":
    data = Path(__file__).resolve().parents[4] / "configs/llmsys-video.yaml"
    config = json.loads(data.read_text())
    video, vae, dit = (config[key] for key in ("default", "vae", "dit"))
    dims = [video["duration_seconds"] * video["fps"], video["height"], video["width"]]
    rates = [vae["temporal_compression"], *vae["spatial_compression"]]
    t, h, w = [ceil(ceil(x / c) / p) for x, c, p in zip(dims, rates, vae["patch"])]
    for radius, expected in [(t - 1, 90), (1, 6)]:
        count = copies(planes=t, radius=radius)
        assert count == expected
        layer = count * h * w * 2 * dit["hidden_size"] * 2
        print(count, "copies,", layer * dit["layers"] * video["steps"] / 2**30, "GB")
