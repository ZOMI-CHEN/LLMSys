#!/usr/bin/env python3
"""Expected unique expert weights and logical KV reads per decode step."""
from llmsys_common import *


def estimate(c,batch,context,weight_dtype,kv_dtype,ngram=True,ngram_dtype='bf16'):
    p=language_params(c); f=c['ffn']; L=c['layers']; d=c['hidden_size']; k=f.get('top_k',0)
    if k:
        E=f['routed_experts']; expected=E*(-math.expm1(batch*math.log1p(-k/E))) if k<E else float(E)
        # Uniform independent top-k sets per token, no cross-step cache residency.
        min_experts=k; max_experts=min(E,batch*k)
        expected=max(min_experts,min(max_experts,expected))
        fixed=p['total_params']-L*E*p['expert_params']-p['embedding_params']
        # tied LM head touches full table; untied head already in fixed, input rows separately below
        if c['tie_embeddings']: fixed+=p['embedding_params']
        else: fixed+=min(batch,c['vocab_size'])*d
        def count(n):return fixed+L*n*p['expert_params']
        lo,mid,hi=map(count,[min_experts,expected,max_experts])
    else:
        expected=None; lo=mid=hi=p['total_params'] if c['tie_embeddings'] else p['total_params']-p['embedding_params']+min(batch,c['vocab_size'])*d
    n=get_ngram(c) if ngram else None
    proj=storage(n['total_params']-n['table_params'],weight_dtype) if n else 0
    lookup=storage(n['lookup_elements_per_token']*batch,ngram_dtype) if n else 0
    # Upper logical lookup payload; duplicates can reduce actual table reads.
    def size(x): return x*DTYPES[weight_dtype]+proj
    return dict(model=c['name'],batch=batch,context_tokens_per_sequence=context,expected_unique_routed_experts_per_layer=expected,
        weight_bytes_min=size(lo),weight_bytes_expected=size(mid),weight_bytes_max=size(hi),ngram_lookup_bytes_upper=lookup,
        kv_read_bytes=storage(p['cache_elements_per_token']*batch*context,kv_dtype),kv_write_bytes=storage(p['cache_elements_per_token']*batch,kv_dtype),
        assumptions=['uniform independent token routing for expectation','logical unique weights per step; no residency/reloads or padding','full vocabulary logits','full context scan and no shared prefixes','compressed MLA cache read; no expanded temporary storage'])


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--batch',type=posint,default=32); p.add_argument('--context',type=posint,default=8192); p.add_argument('--weight-dtype',choices=DTYPES,default='bf16'); p.add_argument('--kv-dtype',choices=DTYPES,default='bf16'); p.add_argument('--ngram-dtype',choices=DTYPES,default='bf16'); p.add_argument('--no-ngram',action='store_true'); a=p.parse_args(); report(estimate(backbone(a.model),a.batch,a.context,a.weight_dtype,a.kv_dtype,not a.no_ngram,a.ngram_dtype))

if __name__=='__main__': run(main)
