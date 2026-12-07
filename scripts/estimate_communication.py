#!/usr/bin/env python3
"""Logical payload estimates; no topology or bandwidth claims."""
from llmsys_common import *


def estimate(c,tokens,batch_dtype,remote_fraction,dp,gradient_dtype,ngram,expert_layers=None):
    p=language_params(c); f=c['ffn']; L=c['layers']; d=c['hidden_size']; k=f['top_k'] if f['type']=='moe' else 0
    layers=L if expert_layers is None else expert_layers
    require(0<=layers<=L,'invalid expert layer count')
    # Global tokens across the EP group, not per rank. Shared expert assumed local.
    per_layer=storage(tokens*k*d,batch_dtype)*remote_fraction
    one_way=per_layer*layers
    params=p['total_params']+(get_ngram(c)['total_params'] if ngram else 0)
    grad=storage(params,gradient_dtype)
    ring=2*(dp-1)/dp*grad
    return dict(model=c['name'],global_tokens_per_microbatch=tokens,moe_layers=layers if k else 0,
                routed_top_k=k,remote_fraction=remote_fraction,ep_one_direction_per_layer_bytes=per_layer if layers else 0,
                ep_dispatch_payload_bytes=one_way,
                ep_combine_payload_bytes=one_way,ep_forward_total_payload_bytes=2*one_way,
                ep_forward_backward_payload_bytes=4*one_way,
                dp_ring_allreduce_per_rank_send_bytes=ring,dp_ring_allreduce_per_rank_receive_bytes=ring,
                dp_group_size=dp,dp_gradient_bytes_per_full_replica=grad,
                assumptions=['EP global aggregate logical payload across all ranks','same hidden width and activation dtype in dispatch/combine and backward','shared experts local','DP independent full-model replicated baseline; not combined with EP/TP/ZeRO','no routing metadata, padding, protocol overhead, or physical hop multiplier'])


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--tokens',type=posint,default=8192); p.add_argument('--activation-dtype',choices=['fp32','bf16','fp16','fp8','int8'],default='bf16'); p.add_argument('--remote-fraction',type=fraction,default=0.875); p.add_argument('--dp',type=posint,default=8); p.add_argument('--gradient-dtype',choices=['fp32','bf16','fp16'],default='bf16'); p.add_argument('--expert-layers',type=nonnegative); p.add_argument('--no-ngram',action='store_true'); a=p.parse_args(); report(estimate(backbone(a.model),a.tokens,a.activation_dtype,a.remote_fraction,a.dp,a.gradient_dtype,not a.no_ngram,a.expert_layers))

if __name__=='__main__': run(main)
