#!/usr/bin/env python3
"""Run the named reference workload cases from the shared configuration."""
from llmsys_common import *
from estimate_model_flops import estimate as flops
from estimate_memory import estimate as memory
from estimate_decode_workload import estimate as decode
from estimate_video_workload import estimate as video
from estimate_multimodal_workload import estimate as omni


def workload(wid,w,b,ngram):
    if wid=='W01':
        result=flops(b,'train',w['sequence_length'],tokens=w['tokens'],ngram=ngram)
        result['global_token_batch']=w['global_token_batch']
        return result
    if wid in ('W02','W03'):
        return flops(b,'train',w['sequence_length'],batch=w['batch'],ngram=ngram)
    if wid=='W04':
        g=w['group_size']; p=w['prompt_tokens']; o=w['rollout_tokens']
        return {'rollout_prefill':flops(b,'prefill',p,batch=g,ngram=ngram,logits='last'),
                'rollout_decode':flops(b,'decode',p,batch=g,output=o-1,ngram=ngram) if o>1 else None,
                'one_policy_training_pass':flops(b,'train',p+o,batch=g,ngram=ngram),
                'note':'One group; prefill produces first output token, then O-1 decode calls; independent prefixes, no prefix reuse; excludes reward/reference/value models and additional updates.'}
    if wid=='W05':
        lengths=set(w['sequence_lengths'])
        if w['include_model_context_target']:
            lengths.add(b['context_length'])
        return [{'seq':s,'batch':g,'flops':flops(b,'prefill',s,batch=g,ngram=ngram,logits='last'),
                 'memory':memory(b,s,g,'bf16','bf16',ngram)}
                for s in sorted(lengths) if s<=b['context_length'] for g in w['batch_sizes']]
    if wid in ('W06','W07'):
        return [{'batch':g,'context':s,
                 'flops':flops(b,'decode',s,batch=g,output=w['output_tokens'],ngram=ngram),
                 'first_step_traffic':decode(b,g,s,'bf16','bf16',ngram)}
                for s in w['context_lengths'] for g in w['batch_sizes']]
    if wid=='W08':
        p=flops(b,'prefill',w['prompt_tokens_per_turn'],ngram=ngram,logits='last'); d=flops(b,'decode',w['prompt_tokens_per_turn'],output=w['output_tokens_per_turn']-1,ngram=ngram) if w['output_tokens_per_turn']>1 else None
        return {'turns':w['turns'],'prefill_per_turn':p,'decode_per_turn':d,'total_flops':w['turns']*(p['total_flops']+(d['total_flops'] if d else 0)), 'note':'Fixed independent model-call lengths; no tool latency or persistent prefix cache.'}
    if wid=='W09':
        v=omni(load_config('llmsys-omni'),w['width'],w['height'],w['frames'],w['text_tokens']); return {'input_tokens':v,'language_prefill':flops(b,'prefill',v['backbone_input_tokens'],ngram=False,logits='last'),'note':'Backbone only; N-gram disabled for mixed continuous embeddings until text-only lookup policy is specified.'}
    if wid=='W10': return {'audio_tokens':math.ceil(w['audio_token_rate']*w['duration_seconds']),'note':'Codec-token stream budget only; no real-time latency estimate.'}
    if wid=='W11': return video(load_config('llmsys-video'),b,w['width'],w['height'],math.ceil(w['fps']*w['duration_seconds']),w['steps'],branches=w['cfg_branches'])
    if wid=='W12': return {'observation_tokens':w['observation_tokens'],'action_values':w['action_horizon']*w['action_dim'],'note':'Interface shape only; dynamics rollout and action sampling schedule are not frozen.'}
    raise ValueError('unsupported workload '+wid)


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--id',default='all',help='W01 to W12, or all'); p.add_argument('--no-ngram',action='store_true'); a=p.parse_args(); b=backbone(a.model); cfg=load_config('reference-workloads')['workloads']; ids=list(cfg) if a.id.lower()=='all' else [a.id.upper()]; report({wid:workload(wid,cfg[wid],b,not a.no_ngram) for wid in ids})

if __name__=='__main__': run(main)
