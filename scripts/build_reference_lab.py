#!/usr/bin/env python3
"""Export browser-readable samples by running the reference workload calculators."""
from copy import deepcopy
from html import escape
import argparse
import json
import math

from estimate_communication import estimate as communication
from estimate_decode_workload import estimate as decode
from estimate_memory import estimate as memory
from estimate_multimodal_workload import estimate as omni
from estimate_video_workload import estimate as video
from llmsys_common import ROOT, backbone, cache_components, compressed_cache_components, load_config, require, run

TARGET = ROOT / '00-Overview/05-Models/labs/reference-model-data.js'
IMAGE_DIR = TARGET.parent.parent / 'images'


def cache_series(dense, moe, w):
    gqa = deepcopy(dense)
    gqa['attention'] = {**dense['attention']['gated_gqa'], 'type': 'gqa'}
    lengths = sorted(set(w['W05']['sequence_lengths'] + w['W07']['context_lengths'] +
                         [65536, dense['context_length'], moe['context_length']]))
    def rows(model, dtype):
        return [cache_components(model, s, 1, dtype) if s <= model['context_length'] else None
                for s in lengths]
    v4=load_config('llmsys-v4-style-cache')
    def reads(model, dtype):
        return [sum(cache_components(model, s, 1, dtype, selected_history=True).values())
                if s <= model['context_length'] else None for s in lengths]
    return dict(lengths=lengths, v4_structure=v4, precisions={dtype: {
        'dense_reads':reads(dense,dtype), 'moe_reads':reads(moe,dtype),
        'dense':rows(dense,dtype), 'moe':rows(moe,dtype), 'gqa':rows(gqa,dtype),
        'v4':[compressed_cache_components(v4,s,1,dtype) if s<=v4['context_target'] else None for s in lengths]}
        for dtype in ('bf16','fp8')})


def routing_series(moe, w):
    base = routing_samples(moe, w)
    pool = base['expert_pool']
    base['variants'] = {}
    for size in (pool // 2, pool * 2):
        variant = deepcopy(moe)
        variant['ffn']['routed_experts'] = size
        base['variants'][size] = routing_samples(variant, w)['curves']
    return base


def routing_samples(moe, w):
    batches = sorted(set(w['W06']['batch_sizes'] + w['W07']['batch_sizes'] + [8,16,64]))
    contexts = w['W06']['context_lengths']
    standard = moe['ffn']['top_k']
    curves = {}
    for k in sorted({standard//2,standard,standard*2}):
        variant = deepcopy(moe)
        variant['ffn']['top_k'] = k
        curves[k] = []
        for batch in batches:
            reads = [decode(variant,batch,context,'bf16','bf16') for context in contexts]
            payload = communication(variant,batch,'bf16',1,1,'bf16',True,expert_layers=1)
            curves[k].append(dict(experts=reads[0]['expected_unique_routed_experts_per_layer'],
                                  weights=reads[0]['weight_bytes_expected'],
                                  main_kv=[r['cache_read_breakdown']['main_kv_bytes'] for r in reads],
                                  index_keys=[r['cache_read_breakdown']['index_key_bytes'] for r in reads],
                                  dispatch=payload['ep_dispatch_payload_bytes']))
    return dict(batches=batches,contexts=contexts,curves=curves,standard=standard,
                expert_pool=moe['ffn']['routed_experts'],layers=moe['layers'])


def weight_series(dense,moe):
    result={}
    for dtype in ('bf16','fp8','int4'):
        result[dtype]={}
        for table_dtype in ('bf16','fp8','int4'):
            pair=[memory(model,1,1,dtype,'bf16',ngram_dtype=table_dtype) for model in (dense,moe)]
            result[dtype][table_dtype] = [
                {'backbone':r['backbone_and_extension_weight_bytes']+r['ngram_projection_bytes'],
                 'table':r['ngram_table_bytes']} for r in pair]
    return result


def video_series(dense, w):
    config=load_config('llmsys-video')
    durations=[1,2,3,w['duration_seconds'],8,10,15,20]
    resolutions={'360p':[640,360],'720p':[w['width'],w['height']],'1080p':[1920,1080]}
    result={}
    for resolution,(width,height) in resolutions.items():
        result[resolution]={}
        for fps in (12,w['fps'],30):
            result[resolution][fps]={}
            for steps in (20,w['steps'],50):
                samples=[]
                for seconds in durations:
                    r=video(config,dense,width,height,math.ceil(seconds*fps),steps,branches=w['cfg_branches'])
                    samples.append(dict(frames=r['frames'],grid=r['patch_grid'],video=r['video_tokens'],
                                        joint=r['joint_tokens'],linear=r['linear_flops'],
                                        attention=r['attention_flops'],total=r['total_flops']))
                result[resolution][fps][steps]=samples
    return dict(durations=durations,curves=result,vae=config['vae'],dit=config['dit'],default=w)


def omni_series(w):
    config=load_config('llmsys-omni')
    frames=[8,16,w['frames'],48,64]
    standard=config['vision']['spatial_merge']
    standard_time=config['video_temporal']['temporal_merge']
    result={}
    for space in (1,standard,4):
        result[space]={}
        for time in (standard_time,2,4):
            variant=deepcopy(config)
            variant['vision']['spatial_merge']=space
            variant['video_temporal']['temporal_merge']=time
            result[space][time]=[omni(variant,w['width'],w['height'],n,w['text_tokens']) for n in frames]
    return dict(frames=frames,curves=result,default=w,spatial_merge=standard,temporal_merge=standard_time)


def dataset():
    dense,moe=backbone('dense'),backbone('moe')
    w=load_config('reference-workloads')['workloads']
    return dict(spec=dense['model_spec_version'],case={'context':max(w['W06']['context_lengths']),
                'batch':min(w['W06']['batch_sizes'])},cache=cache_series(dense,moe,w),
                weights=weight_series(dense,moe),routing=routing_series(moe,w),
                video=video_series(dense,w['W11']),omni=omni_series(w['W09']))


def serialized(data=None):
    def stable_numbers(value):
        if isinstance(value, float):
            # Keep analytical expectations stable across Python/libm versions.
            return float(format(value,'.13g'))
        if isinstance(value, dict):
            return {key:stable_numbers(item) for key,item in value.items()}
        if isinstance(value, list):
            return [stable_numbers(item) for item in value]
        return value

    payload=stable_numbers(dataset() if data is None else data)
    return '// Generated by scripts/build_reference_lab.py from configs and estimators.\n' + \
        'const REFERENCE_MODEL_DATA = ' + json.dumps(payload,ensure_ascii=False,separators=(',',':')) + ';\n'


def svg_chart(xs, labels, series, ticks, unit, axis, title):
    left, right, top, bottom = 76, 832, 34, 232
    colors = ('#2673b8', '#21834d', '#b95024', '#805ac1')
    def x(value):
        return left+(right-left)*(value-xs[0])/(xs[-1]-xs[0])
    def y(value):
        return bottom-(bottom-top)*value/ticks[-1]
    def text(px,py,label,anchor='middle'):
        return f'<text x="{px:.2f}" y="{py:.2f}" text-anchor="{anchor}">{escape(str(label))}</text>'
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="860" height="330" viewBox="0 0 860 330">',
             f'<title>{escape(title)}</title>',
             '<rect x="1" y="1" width="858" height="328" rx="14" fill="white" stroke="#dfe4e9"/>',
             '<g font-family="sans-serif" font-size="15" fill="#334255">',text(left,22,unit,'start')]
    for tick in ticks:
        py=y(tick)
        parts.append(f'<path d="M{left} {py:.2f}H{right}" stroke="#dde4ed" stroke-dasharray="4 4"/>')
        parts.append(text(left-10,py+5,f'{tick:,}','end'))
    for px,label in zip(xs,labels):
        parts.append(text(x(px),bottom+23,label))
    parts.append(text((left+right)/2,bottom+48,axis))
    for j,(name, values) in enumerate(series):
        color=colors[j]
        points=[(x(a),y(b)) for a,b in zip(xs,values)]
        path=' '.join(f'{a:.2f},{b:.2f}' for a,b in points)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="3"/>')
        for a,b in points:
            parts.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4.2" fill="{color}" stroke="white"/>')
        lx=(95+j*190) if len(series)==4 else (160+j*236)
        parts.extend([f'<circle cx="{lx}" cy="308" r="4.6" fill="{color}"/>',text(lx+11,313,name,'start')])
    return '\n'.join(parts+['</g></svg>'])+'\n'


def static_assets(data):
    cache=data['cache']
    caps=cache['precisions']['bf16']
    keep=[i for i,r in enumerate(caps['dense']) if r is not None]
    def gib(key):
        return [sum(caps[key][i].values())/2**30 for i in keep]
    capacity=svg_chart(list(range(len(keep))),[f"{cache['lengths'][i]//1024}K" for i in keep],
        [('MoE DSA',gib('moe')),('Dense 混合架构',gib('dense')),('Dense 全 Gated GQA',gib('gqa')),('V4-style',gib('v4'))],
        range(0,81,20),'GiB','上下文长度（离散档位）','单序列推理状态容量')
    video=data['video']
    dt=video['default']
    rows=video['curves']['720p'][dt['fps']][dt['steps']]
    indices=[i for i,t in enumerate(video['durations']) if t<=10]
    xs=[video['durations'][i] for i in indices]
    def pflops(key):
        return [rows[i][key]/1e15 for i in indices]
    dit=svg_chart(xs,xs,[('计算总量',pflops('total')),('全局注意力配对',pflops('attention')),
                         ('逐位置投影与 FFN',pflops('linear'))],
        range(0,2001,500),'PFLOPs','时长（秒）','W11 默认分辨率、帧率和评估次数的 DiT 解析计算量')
    return {IMAGE_DIR / 'reference-cache-scaling.svg':capacity,
            IMAGE_DIR / 'reference-video-scaling.svg':dit}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    data=dataset()
    assets={TARGET:serialized(data), **static_assets(data)}
    for path,content in assets.items():
        if args.check:
            require(path.is_file() and path.read_text()==content,
                    f'{path.name} is stale; run scripts/build_reference_lab.py')
        else:
            path.write_text(content)


if __name__=='__main__':
    run(main)
