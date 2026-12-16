#!/usr/bin/env python3
"""Export Scaling Law's model comparison from the frozen LLMSys estimators."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "scripts"))

from llmsys_common import backbone, load_config
from run_reference_workload import workload
from verify_model_params import evaluate


def model_data(alias):
    model = backbone(alias)
    spec = evaluate(model)
    workloads = load_config("reference-workloads")["workloads"]
    pre = workload("W01", workloads["W01"], model, True)
    rl = workload("W04", workloads["W04"], model, True)
    agent = workload("W08", workloads["W08"], model, True)
    matrices = (
        spec["backbone"]["matmul_params_per_token_full_logits"]
        + spec["ngram"]["matmul_params_per_token"]
    )
    return {
        "name": spec["model"],
        "structure": (
            "GDN × 3 → Gated GQA，重复 16 组 → Dense SwiGLU"
            if alias == "50b"
            else "48 层 DSA → Router → 16/256 路由专家 + 1 共享专家"
        ),
        "backbone": spec["backbone_params_including_ngram_projection"],
        "active": spec["nominal_active_backbone_params"],
        "table": spec["ngram"]["table_params"],
        "lookupElements": spec["ngram"]["lookup_elements_per_token"],
        "complete": spec["known_base_params"],
        "matrix": matrices,
        "trainW01": pre["total_flops"],
        "rolloutPrefill": rl["rollout_prefill"]["total_flops"],
        "rolloutDecode": rl["rollout_decode"]["total_flops"],
        "policyPass": rl["one_policy_training_pass"]["total_flops"],
        "agentCold": agent["total_flops"],
        "agentColdInputs": agent["uncached_prefill_tokens"],
        "agentWarmInputs": agent["prefix_reuse_example"]["new_prefill_tokens"],
    }


if __name__ == "__main__":
    models = {alias: model_data(alias) for alias in ("50b", "500b")}
    output = "const SCALING_MODELS = " + json.dumps(
        models, ensure_ascii=False, indent=2
    ) + ";\n"
    (HERE / "scaling-data.js").write_text(output, encoding="utf-8")
