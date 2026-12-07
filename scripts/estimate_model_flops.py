#!/usr/bin/env python3
"""Analytical language-model FLOPs (one multiply-add = two FLOPs)."""
from llmsys_common import *


def clipped_prefix(length, limit):
    """Sum min(t, limit) for causal positions t=1..length."""
    short = min(length, limit)
    return short*(short+1)//2 + (length-short)*short


def gdn_flops(c, a, mode, choice, n, matrix_factor):
    if not a['gdn_layers']:
        return {}
    g = c['attention']['gdn']
    layers = a['gdn_layers']
    h, k, v = (g[key] for key in ('value_heads','key_dim','value_dim'))
    d = c['hidden_size']
    kernel = choice if choice!='auto' else c.get('gdn_compute',{}).get(mode,'chunkwise')
    require(kernel in ('recurrent','chunkwise'),'invalid GDN execution model')
    require(mode!='train' or kernel=='chunkwise','recurrent backward FLOPs are unspecified')
    recurrent = layers*n*h*(7*k*v+2*v) if kernel=='recurrent' else None
    # Sum of squares, mean and epsilon, RMS and weight scaling, output gate multiply.
    output_gate = layers*n*h*(5*v+1)
    return dict(execution=kernel,
                qkv_projection=2*layers*n*d*(2*g['key_heads']*k+h*v)*matrix_factor,
                gate_and_decay_projections=2*layers*n*d*(h*v+2*h)*matrix_factor,
                output_projection=2*layers*n*d*h*v*matrix_factor,
                short_convolution=a['convolution_flops_per_token']*n*matrix_factor,
                recurrent_core=recurrent, output_norm_and_gate_forward=output_gate)


def estimate(c,mode,seq,batch=1,output=1,tokens=None,ngram=True,logits='all',past=0,
             *, gdn_mode='auto', mla_mode='auto'):
    p=language_params(c)
    a=attention_accounting(c)
    head=p['lm_head_params']
    require(min(seq,batch,output)>0 and past>=0,'invalid workload')
    body=p['matmul_params_per_token_full_logits']-head
    if ngram:
        body+=get_ngram(c)['matmul_params_per_token']
    limit=a['sparse_top_k']

    def selected(length, prefix=0):
        return clipped_prefix(prefix+length,limit)-clipped_prefix(prefix,limit)

    if mode=='decode':
        require(tokens is None,'--tokens is only valid for train')
        n=batch*output; pairs=batch*(output*(seq+1)+output*(output-1)//2)
        chosen=batch*selected(output,seq)
        head_tokens=n; factor=1
    elif mode in ('prefill','train'):
        n=batch*seq if tokens is None else tokens
        require(tokens is None or (mode=='train' and tokens>0),'--tokens is only valid for train')
        require(tokens is None or past==0,'dataset token estimates do not support a prefix')
        if tokens is not None:
            full,rem=divmod(tokens,seq); pairs=full*seq*(seq+1)//2+rem*(rem+1)//2
            sequences=full+bool(rem)
            chosen=full*selected(seq)+selected(rem)
        else:
            pairs=batch*(seq*(seq+1)//2+seq*past); sequences=batch
            chosen=batch*selected(seq,past)
        head_tokens=n if logits=='all' or mode=='train' else sequences
        factor=3 if mode=='train' else 1
    else: raise ValueError('unknown mode')
    attention_f=(a['full_pair_flops']*pairs+a['sparse_pair_flops']*chosen)*factor
    mla = {}
    attn=c['attention']
    if attn['type'] in ('mla','dsa'):
        kernel = mla_mode if mla_mode!='auto' else c.get('mla_compute',{}).get(mode,'expanded')
        require(kernel in ('expanded','latent'),'invalid MLA compute mode')
        require(mode!='train' or kernel=='expanded','latent backward FLOPs are unspecified')
        h,r,pdim,nk,v = (attn[key] for key in ('query_heads','kv_rank','rope_dim','nope_dim','value_dim'))
        layers=c['layers']
        pair_count=chosen if limit else pairs
        kv_expand=r*h*(nk+v)*layers
        query_output_transform=0
        # During expanded cached Decode, model one KV expansion per selected query-position pair.
        kv_tokens=pair_count if mode=='decode' else n + batch*past
        if kernel=='latent':
            kv_tokens=0
            query_output_transform=2*n*layers*h*r*(nk+v)
            attention_f=2*layers*h*(2*r+pdim)*pair_count
        body-=kv_expand
        mla=dict(execution=kernel,pair_flops=attention_f,kv_expansion_flops=2*kv_tokens*kv_expand*factor,
                 query_output_transform_flops=query_output_transform)
    body_f=2*body*n*factor
    if mla:
        body_f+=mla['kv_expansion_flops']+mla['query_output_transform_flops']
    head_f=2*head*head_tokens*factor
    index_f=a['index_pair_flops']*pairs*factor
    gdn=gdn_flops(c,a,mode,gdn_mode,n,factor)
    conv_f=gdn.get('short_convolution',0)
    gdn_extra=(gdn.get('recurrent_core') or 0)+gdn.get('output_norm_and_gate_forward',0)
    exclusions=['other norms and elementwise operations','softmax','top-k','N-gram lookup',
                'recomputation','communication','kernel padding and fusion']
    if gdn:
        exclusions+=['GDN Q/K normalization and gate nonlinearities (including output rsqrt)']
        if gdn['recurrent_core'] is None:
            exclusions+=['GDN chunkwise core and its backward pass']
        if mode=='train':
            exclusions+=['GDN output normalization and gate backward pass']
    return dict(model=c['name'],mode=mode,processed_tokens=n,logit_tokens=head_tokens,causal_query_key_pairs=pairs,
                dsa_selected_pairs_per_layer=chosen,body_matmul_flops=body_f,lm_head_flops=head_f,
                attention_flops=attention_f,indexer_score_flops=index_f,gdn_convolution_flops=conv_f,
                gdn_breakdown=gdn,mla_breakdown=mla,
                total_flops=body_f+head_f+attention_f+index_f+conv_f+gdn_extra,
                flops_scope='partial_operator_subtotal',backward_factor=factor,ngram_enabled=ngram,
                attention_reference='GQA causal pairs, separate DSA index scoring, selected MLA computation mode',
                exclusions=exclusions)


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--mode',choices=['train','prefill','decode'],default='prefill'); p.add_argument('--seq',type=posint,default=8192,help='sequence length, or existing context length for decode'); p.add_argument('--batch',type=posint,default=1); p.add_argument('--output',type=posint,default=1,help='decode steps'); p.add_argument('--tokens',type=posint,help='dataset tokens, packed into sequences; train only'); p.add_argument('--past',type=nonnegative,default=0,help='existing prefix for chunked prefill'); p.add_argument('--logits',choices=['all','last'],default='all'); p.add_argument('--no-ngram',action='store_true'); p.add_argument('--gdn-mode',choices=['auto','recurrent','chunkwise'],default='auto')
    p.add_argument('--mla-mode',choices=['auto','expanded','latent'],default='auto')
    a=p.parse_args()
    require(a.mode=='prefill' or a.past==0,'--past is only valid for prefill'); require(a.mode=='decode' or a.output==1,'--output is only valid for decode'); require(a.tokens is None or a.batch==1,'dataset estimate ignores batch; omit --batch'); require(a.mode=='prefill' or a.logits=='all','--logits last is only valid for prefill')
    report(estimate(backbone(a.model),a.mode,a.seq,a.batch,a.output,a.tokens,not a.no_ngram,a.logits,a.past,gdn_mode=a.gdn_mode,mla_mode=a.mla_mode))

if __name__=='__main__': run(main)
