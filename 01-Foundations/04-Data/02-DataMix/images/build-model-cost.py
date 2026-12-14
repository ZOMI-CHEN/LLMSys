"""Export per-token and per-pair training costs for live sequence-length sweeps."""
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[3] / "scripts"))
from estimate_model_flops import backbone, attention_accounting, estimate

models = {}
for name in ("dense", "moe"):
    config = backbone(name)
    pairs = attention_accounting(config)
    one = estimate(config, "train", 1)
    factor = one["backward_factor"]
    models[name] = {
        "perToken": one["total_flops"] - one["attention_flops"] - one["indexer_score_flops"],
        "perCausalPair": factor * (pairs["full_pair_flops"] + pairs["index_pair_flops"]),
        "perSelectedPair": factor * pairs["sparse_pair_flops"],
        "topK": pairs["sparse_top_k"],
        "checks": {
            length: estimate(config, "train", length)["total_flops"] / length
            for length in (1, 1024, 2047, 2048, 2049, 4096, 5376, 8192, 32768, 65536)
        },
    }
(here / "model-cost.json").write_text(json.dumps(models, indent=2) + "\n")
