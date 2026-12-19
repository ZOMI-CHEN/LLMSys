"""Python 3.10+, NumPy 2.x. Run python3 readout.py [--write] from labs/.
Default verifies the embedded sweep. --write regenerates it from repository configs.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG = HERE.parents[3] / "configs"


def projection(name):
    spec = json.loads((CONFIG / f"llmsys-{name}.yaml").read_text())
    assert spec["model_spec_version"] == "1.2"
    ffn = spec["ffn"]
    return dict(k=spec["hidden_size"], n=ffn.get("intermediate_size", ffn.get("expert_intermediate_size")),
                top=ffn.get("top_k", 1), experts=ffn.get("routed_experts", 1))


def sweep():
    dense, moe = map(projection, ("50b", "500b-a40"))
    k = dense["k"]
    assert k == moe["k"] == 6144 and dense["n"] == 30720
    assert (moe["n"], moe["top"], moe["experts"]) == (2176, 16, 256)
    seed = 57
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((128, k))
    w = rng.standard_normal((k, 256))
    y = x @ w
    # Keep physical full scale fixed across row settings. One unit = sqrt(256).
    scales = [i / 10 for i in range(5, 61)]
    data = dict(seed=seed, dense=dense, moe=moe, scales=scales, adc={}, delayed={},
                outputs=y.size, reference_rows=256)
    # Ideal charge retention. The final converter has its own full scale.
    for bits in (4, 6, 8):
        errors = []
        for a in scales:
            q = 2**(bits-1)-1
            step = a*np.sqrt(k)/q
            reconstructed = np.clip(np.rint(y/step), -q, q)*step
            errors.append(round(float(100*np.linalg.norm(reconstructed-y)/np.linalg.norm(y)), 6))
        data["delayed"][bits] = errors
        print("ideal final ADC", bits, "error % at 3.3:", errors[28])
    for rows in (64, 128, 256, 512):
        parts = np.stack([x[:, i:i+rows] @ w[i:i+rows] for i in range(0, k, rows)])
        np.testing.assert_allclose(parts.sum(axis=0), y, atol=1e-10)
        hist = np.histogram(parts, bins=np.linspace(-96, 96, 97))[0]
        result = dict(hist=hist.tolist(), count=parts.size, clip=[], error={})
        for a in scales:
            result["clip"].append(round(float(np.mean(np.abs(parts) > 16*a)*100), 6))
        for bits in (4, 6, 8):
            q = 2**(bits-1)-1
            errors = []
            for a in scales:
                step = 16*a/q
                codes = np.clip(np.rint(parts/step), -q, q)
                approx = codes.sum(axis=0)*step
                errors.append(round(float(100*np.sqrt(np.sum((approx-y)**2)/np.sum(y*y))), 6))
            result["error"][bits] = errors
            i = int(np.argmin(errors))
            print(rows, bits, "best range, error %, clip %:", scales[i], errors[i], result["clip"][i],
                  "errors at 1, 3.3, 6:", errors[5], errors[28], errors[-1])
        data["adc"][rows] = result
    return data


if __name__ == "__main__":
    target = HERE / "sweep.js"
    js = "const sweep = " + json.dumps(sweep(), separators=(",", ":")) + ";\n"
    if "--write" in sys.argv:
        target.write_text(js)
    else:
        assert target.read_text() == js, "readout data mismatch"
