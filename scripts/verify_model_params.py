#!/usr/bin/env python3
"""Calculate exact parameter counts for the specified analytical architectures."""
from llmsys_common import *


def evaluate(b, include_ngram=True):
    p=language_params(b); n=get_ngram(b) if include_ngram else None
    fusion = n['projection_params'] + n['gate_params'] if n else 0
    result={'model':b['name'],'backbone':p,'ngram':n,
            'backbone_params_including_ngram_projection':p['total_params']+fusion,
            'nominal_active_backbone_params':p['nominal_active_params']+fusion,
            'known_base_params':p['total_params']+(n['total_params'] if n else 0)}
    for name,fn in [('omni',omni_params),('video',video_params),('world',world_params)]:
        v=fn(load_config('llmsys-'+name),b)
        v['known_total_with_base']=result['known_base_params']+v['known_extension_params']
        result[name]=v
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',default='all'); p.add_argument('--no-ngram',action='store_true'); a=p.parse_args()
    names=['dense','moe'] if a.model=='all' else [a.model]
    report([evaluate(backbone(n),not a.no_ngram) for n in names])

if __name__=='__main__': run(main)
