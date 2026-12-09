"""Export 1.3 simulation inputs from the frozen book configurations."""
import json
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[3] / "scripts"))

from llmsys_common import backbone, cache_components, compressed_cache_components, get_ngram, language_params, load_config


def export():
    dense, moe = backbone("dense"), backbone("moe")
    compressed = load_config("llmsys-v4-style-cache")
    lengths = [1024 * 2**i for i in range(11)]

    def states(config):
        return [sum(cache_components(config, size, 1, "bf16").values()) for size in lengths]

    def parameters(config):
        values = language_params(config)
        ngram = get_ngram(config)
        fusion = ngram["projection_params"] + ngram["gate_params"]
        return {
            "backbone": values["total_params"] + fusion,
            "active": values["nominal_active_params"] + fusion,
            "matmul": values["matmul_params_per_token_full_logits"] + ngram["matmul_params_per_token"],
            "ngram": ngram["table_params"],
        }

    data = {
        "lengths": lengths,
        "dense": states(dense),
        "moe": states(moe),
        "compressed": [
            sum(compressed_cache_components(compressed, size, 1, "bf16").values())
            for size in lengths
        ],
        "weights": [parameters(dense), parameters(moe)],
    }
    assert data["moe"][5] == int(1.78125 * 2**30)
    assert data["moe"][-1] == 57 * 2**30
    assert data["dense"][5] == int(2.19189453125 * 2**30)
    return data


if __name__ == "__main__":
    output = "globalThis.executionData = " + json.dumps(export(), indent=2) + ";\n"
    (directory / "execution-data.js").write_text(output, encoding="utf-8")

