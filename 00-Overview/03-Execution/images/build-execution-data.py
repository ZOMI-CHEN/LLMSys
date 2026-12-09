"""Export 1.3 simulation inputs from the frozen book configurations."""
import json
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
sys.path.insert(0, str(directory.parents[2] / "scripts"))

from llmsys_common import backbone, cache_components, compressed_cache_components, get_ngram, language_params, load_config


def export():
    dense, moe = backbone("dense"), backbone("moe")
    compressed = load_config("llmsys-v4-style-cache")
    lengths = [1024 * 2**i for i in range(11)]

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

    def state_model(name, layers, compute):
        return {
            "name": name,
            "layers": layers,
            "states": [compute(size, 1, "bf16") for size in lengths],
        }

    pattern = dense["attention"]["pattern"]
    dense_gqa_layers = dense["layers"] // len(pattern) * pattern.count("gated_gqa")
    moe_index_layers = moe["layers"] // moe["attention"]["indexer"]["sharing_group"]
    data = {
        "lengths": lengths,
        "cacheModels": [
            state_model(
                "50B Dense",
                [f"GQA × {dense_gqa_layers}", f"GDN × {dense['layers'] - dense_gqa_layers}"],
                lambda size, batch, dtype: cache_components(dense, size, batch, dtype),
            ),
            state_model(
                "500B-A40 MoE",
                [f"DSA × {moe['layers']}", f"共享索引 Key × {moe_index_layers}"],
                lambda size, batch, dtype: cache_components(moe, size, batch, dtype),
            ),
            state_model(
                "V4-style 压缩替代",
                [f"SWA × {compressed['swa_layers']}", f"CSA × {compressed['csa_layers']}", f"HCA × {compressed['hca_layers']}"],
                lambda size, batch, dtype: compressed_cache_components(compressed, size, batch, dtype),
            ),
        ],
        "weights": [parameters(dense), parameters(moe)],
    }
    dense_states, moe_states, _ = (model["states"] for model in data["cacheModels"])
    assert sum(moe_states[5].values()) == int(1.78125 * 2**30)
    assert sum(moe_states[-1].values()) == 57 * 2**30
    assert sum(dense_states[5].values()) == int(2.19189453125 * 2**30)
    assert dense_states[0]["recurrent_state_bytes"] == dense_states[-1]["recurrent_state_bytes"]
    return data


if __name__ == "__main__":
    output = "globalThis.executionData = " + json.dumps(export(), indent=2) + ";\n"
    (directory / "execution-data.js").write_text(output, encoding="utf-8")

