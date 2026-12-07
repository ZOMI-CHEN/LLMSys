#!/usr/bin/env python3
"""Ideal packed weights, KV cache, and optional training state capacity."""
from llmsys_common import *


def estimate(c,seq,batch,weight_dtype,kv_dtype,ngram=True,ngram_dtype='bf16',training=False,extension=None):
    p=language_params(c); n=get_ngram(c) if ngram else None
    ext=0; excluded=[]
    if extension:
        fn={'omni':omni_params,'video':video_params,'world':world_params}[extension]
        e=fn(load_config('llmsys-'+extension),c); ext=e['known_extension_params']; excluded=e['excluded_modules']
    core=p['total_params']+ext
    table=n['table_params'] if n else 0; proj=n['total_params']-table if n else 0
    weights=storage(core+proj,weight_dtype)+storage(table,ngram_dtype)
    components=cache_components(c,seq,batch,kv_dtype)
    kv=components['main_kv_bytes']+components['index_key_bytes']
    state=components['recurrent_state_bytes']+components['convolution_state_bytes']
    # KV is only language-backbone inference KV, not video/audio or training activations.
    result=dict(model=c['name'],extension=extension,known_params=core+proj+table,weight_bytes=weights,
        backbone_and_extension_weight_bytes=storage(core,weight_dtype),ngram_table_bytes=storage(table,ngram_dtype),
        ngram_projection_bytes=storage(proj,weight_dtype),language_kv_bytes=kv,language_kv_bytes_per_token=storage(p['cache_elements_per_token'],kv_dtype),
        cache_breakdown=components,language_state_bytes=state,language_cache_bytes=kv+state,
        inference_known_bytes=weights+kv+state,excluded=excluded+['quantization metadata','allocator and workspace','non-language caches','activation memory','communication buffers'])
    if training:
        # Full parameter AdamW reference: BF16 weights + BF16 gradients + FP32 master + two FP32 moments.
        # This deliberately assumes all known parameters are trainable, including the sparse table.
        total=core+proj+table
        result['training_full_adamw_reference']={'parameter_count':total,'bf16_weights_bytes':2*total,'bf16_gradients_bytes':2*total,'fp32_master_bytes':4*total,'fp32_moments_bytes':8*total,'total_state_bytes':16*total,'note':'Independent BF16 training scenario; excludes activations, KV, sharding, and optimizer variants.'}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--seq',type=posint,default=131072); p.add_argument('--batch',type=posint,default=1); p.add_argument('--weight-dtype',choices=DTYPES,default='bf16'); p.add_argument('--kv-dtype',choices=DTYPES,default='bf16'); p.add_argument('--ngram-dtype',choices=DTYPES,default='bf16'); p.add_argument('--no-ngram',action='store_true'); p.add_argument('--training',action='store_true'); p.add_argument('--extension',choices=['omni','video','world']); a=p.parse_args(); r=estimate(backbone(a.model),a.seq,a.batch,a.weight_dtype,a.kv_dtype,not a.no_ngram,a.ngram_dtype,a.training,a.extension)
    r['inference_known_GB']=r['inference_known_bytes']/1e9; r['inference_known_GiB']=r['inference_known_bytes']/2**30; report(r)

if __name__=='__main__': run(main)
