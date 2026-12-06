#!/usr/bin/env python3
"""Analytical language-model FLOPs (one multiply-add = two FLOPs)."""
from llmsys_common import *


def estimate(c,mode,seq,batch=1,output=1,tokens=None,ngram=True,logits='all',past=0):
    p=language_params(c); L=c['layers']; h=c['attention']['query_heads']; head=p['lm_head_params']
    require(min(seq,batch,output)>0 and past>=0,'invalid workload')
    body=p['matmul_params_per_token_full_logits']-head
    if ngram: body+=get_ngram(c)['matmul_params_per_token']
    # Expanded Q/K/V reference for MLA; excludes cache re-expansion overhead.
    pair_flops=2*L*h*(p['score_dim']+p['value_dim'])
    if mode=='decode':
        require(tokens is None,'--tokens is only valid for train')
        n=batch*output; pairs=batch*(output*(seq+1)+output*(output-1)//2)
        head_tokens=n; factor=1
    elif mode in ('prefill','train'):
        n=batch*seq if tokens is None else tokens
        require(tokens is None or (mode=='train' and tokens>0),'--tokens is only valid for train')
        require(tokens is None or past==0,'dataset token estimates do not support a prefix')
        if tokens is not None:
            full,rem=divmod(tokens,seq); pairs=full*seq*(seq+1)//2+rem*(rem+1)//2
            sequences=full+bool(rem)
        else:
            pairs=batch*(seq*(seq+1)//2+seq*past); sequences=batch
        head_tokens=n if logits=='all' or mode=='train' else sequences
        factor=3 if mode=='train' else 1
    else: raise ValueError('unknown mode')
    body_f=2*body*n*factor; head_f=2*head*head_tokens*factor; attn=pair_flops*pairs*factor
    return dict(model=c['name'],mode=mode,processed_tokens=n,logit_tokens=head_tokens,causal_query_key_pairs=pairs,
                body_matmul_flops=body_f,lm_head_flops=head_f,attention_flops=attn,total_flops=body_f+head_f+attn,
                backward_factor=factor,ngram_enabled=ngram,attention_reference='expanded MLA or GQA; ideal causal triangle',
                exclusions=['norms and elementwise ops','softmax','routing selection','N-gram lookup','recomputation','communication','MLA cache re-expansion or absorbed-kernel differences'])


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--mode',choices=['train','prefill','decode'],default='prefill'); p.add_argument('--seq',type=posint,default=8192,help='sequence length, or existing context length for decode'); p.add_argument('--batch',type=posint,default=1); p.add_argument('--output',type=posint,default=1,help='decode steps'); p.add_argument('--tokens',type=posint,help='dataset tokens, packed into sequences; train only'); p.add_argument('--past',type=nonnegative,default=0,help='existing prefix for chunked prefill'); p.add_argument('--logits',choices=['all','last'],default='all'); p.add_argument('--no-ngram',action='store_true'); a=p.parse_args()
    require(a.mode=='prefill' or a.past==0,'--past is only valid for prefill'); require(a.mode=='decode' or a.output==1,'--output is only valid for decode'); require(a.tokens is None or a.batch==1,'dataset estimate ignores batch; omit --batch'); require(a.mode=='prefill' or a.logits=='all','--logits last is only valid for prefill')
    report(estimate(backbone(a.model),a.mode,a.seq,a.batch,a.output,a.tokens,not a.no_ngram,a.logits,a.past))

if __name__=='__main__': run(main)
