"""Regenerate the browser model inputs from the repository's locked models."""
import sys
import json
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'scripts'))
from verify_model_params import backbone, evaluate

def inputs():
    models = {}
    for name in ('dense', 'moe'):
        cfg = backbone(name)
        p = evaluate(cfg)
        ffn = cfg['ffn']
        models[name] = dict(name=cfg['name'], layers=cfg['layers'],
            total=p['backbone_params_including_ngram_projection'],
            active=p['nominal_active_backbone_params'],
            table=p['ngram']['table_params'], expert=p['backbone']['expert_params'],
            E=ffn.get('routed_experts',0), k=ffn.get('top_k',0))
    return 'const models = '+json.dumps(models,indent=2)+';\n'

if __name__ == '__main__':
    (here/'spec.js').write_text(inputs())
