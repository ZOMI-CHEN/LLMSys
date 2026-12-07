"""Integer parameter accounting and analytical estimates; no model allocation."""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs'
DTYPES = {'fp32':4, 'bf16':2, 'fp16':2, 'fp8':1, 'int8':1, 'int4':0.5}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def posint(value):
    try:
        n = int(value)
        if n <= 0: raise ValueError
        return n
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError('expected a positive integer')


def nonnegative(value):
    n = int(value)
    if n < 0: raise argparse.ArgumentTypeError('expected a non-negative integer')
    return n


def fraction(value):
    n = float(value)
    if not 0 <= n <= 1: raise argparse.ArgumentTypeError('expected a value in [0,1]')
    return n


def load_config(name):
    p = Path(name)
    if not p.suffix: p = p.with_suffix('.yaml')
    if not p.is_file(): p = CONFIG / p
    # JSON is valid YAML 1.2. Optional PyYAML supports conventional YAML edits.
    raw = p.read_text(encoding='utf-8')
    try: cfg = json.loads(raw)
    except json.JSONDecodeError:
        try: import yaml
        except ImportError as exc: raise ValueError(f'{p}: use JSON-compatible YAML or install PyYAML') from exc
        cfg = yaml.safe_load(raw)
    require(isinstance(cfg,dict) and cfg.get('schema_version') == 1, f'{p}: unsupported schema')
    return cfg


def backbone(name):
    aliases = {'dense':'llmsys-50b','moe':'llmsys-500b-a40','50b':'llmsys-50b','500b':'llmsys-500b-a40'}
    cfg = load_config(aliases.get(name,name))
    require(cfg['kind']=='language','expected a language config')
    return cfg


def attention_accounting(cfg):
    """Partition matrix projections, other parameters, state, and pair costs."""
    d, layers = cfg['hidden_size'], cfg['layers']
    attention = cfg['attention']
    kind = attention['type']
    counts = dict(projections=0, extra=0, main=0, index=0, recurrent=0, convolution=0,
                  full_pair_flops=0, sparse_pair_flops=0, index_pair_flops=0, sparse_top_k=0,
                  convolution_flops_per_token=0, gdn_layers=0)

    if kind in ('gqa', 'gdn_gqa'):
        gated = kind == 'gdn_gqa'
        gqa = attention['gated_gqa'] if gated else attention
        h, k, a = (gqa[key] for key in ('query_heads', 'kv_heads', 'head_dim'))
        require(min(h, k, a) > 0 and h % k == 0, 'invalid GQA geometry')
        gqa_layers = layers
        if gated:
            pattern = attention['pattern']
            require(bool(pattern) and set(pattern) == {'gdn', 'gated_gqa'} and layers % len(pattern) == 0,
                    'invalid mixed-attention layer pattern')
            repetitions = layers // len(pattern)
            gqa_layers = repetitions * pattern.count('gated_gqa')
            gdn_layers = layers - gqa_layers
            gdn = attention['gdn']
            kh, vh, kd, vd, kernel, slots = (gdn[key] for key in
                ('key_heads', 'value_heads', 'key_dim', 'value_dim', 'conv_kernel', 'conv_cache_slots'))
            require(min(kh, vh, kd, vd, kernel, slots) > 0 and vh % kh == 0,
                    'invalid GDN geometry')
            key_width, value_width = kh * kd, vh * vd
            conv_width = 2 * key_width + value_width
            counts['projections'] = gdn_layers * d * (2 * key_width + 3 * value_width + 2 * vh)
            counts['extra'] = gdn_layers * (kernel * conv_width + 2 * vh + vd)
            counts.update(gdn_layers=gdn_layers, recurrent=gdn_layers * vh * kd * vd,
                          convolution=gdn_layers * conv_width * slots,
                          convolution_flops_per_token=2 * gdn_layers * kernel * conv_width)
        counts['projections'] += gqa_layers * d * ((3 if gated else 2) * h * a + 2 * k * a)
        counts['extra'] += gqa_layers * 2 * a if gated else 0
        counts.update(main=gqa_layers * 2 * k * a, full_pair_flops=gqa_layers * 4 * h * a)
    elif kind in ('mla', 'dsa'):
        h, q, r, p, n, v = (attention[key] for key in
            ('query_heads', 'q_rank', 'kv_rank', 'rope_dim', 'nope_dim', 'value_dim'))
        require(min(h, q, r, p, n, v) > 0 and p % 2 == 0, 'invalid latent attention geometry')
        counts.update(projections=layers * (d*q + q*h*(n+p) + d*(r+p) + r*h*(n+v) + h*v*d),
                      extra=layers * (q+r), main=layers * (r+p))
        pair = layers * 2 * h * (n+p+v)
        if kind == 'dsa':
            idx = attention['indexer']
            group, heads, width, limit = (idx[key] for key in ('sharing_group','query_heads','head_dim','top_k'))
            require(min(group, heads, width, limit) > 0 and layers % group == 0, 'invalid DSA indexer geometry')
            copies = layers // group
            counts['projections'] += copies * (q*heads*width + d*width + d*heads)
            counts['extra'] += copies * 2 * width
            counts.update(index=copies*width, sparse_pair_flops=pair, index_pair_flops=2*copies*heads*width,
                          sparse_top_k=limit)
        else:
            counts['full_pair_flops'] = pair
    else:
        raise ValueError(f'unsupported attention type: {kind}')
    return counts


def language_params(cfg):
    d, layers, vocab = (cfg[key] for key in ('hidden_size','layers','vocab_size'))
    require(min(d, layers, vocab) > 0, 'invalid language dimensions')
    attention = attention_accounting(cfg)
    ffn = cfg['ffn']
    router = router_state = 0
    if ffn['type'] == 'dense':
        require(ffn['intermediate_size'] > 0, 'invalid FFN width')
        expert = 3*d*ffn['intermediate_size']
        total_ffn = active_ffn = expert
    elif ffn['type'] == 'moe':
        e, s, k, width = (ffn[key] for key in ('routed_experts','shared_experts','top_k','expert_intermediate_size'))
        require(0 < k <= e and s >= 0 and width > 0, 'invalid MoE geometry')
        expert = 3*d*width
        total_ffn, active_ffn = (e+s)*expert, (k+s)*expert
        router = d*e
        router_state = e if ffn.get('correction_bias') else 0
    else:
        raise ValueError('unsupported FFN type')
    embed = vocab*d
    head_storage = 0 if cfg['tie_embeddings'] else embed
    norm = (2*layers+1)*d
    shared = embed + head_storage + attention['projections'] + attention['extra'] + norm + layers*(router+router_state)
    active = shared + layers*active_ffn
    return dict(total_params=shared+layers*total_ffn, nominal_active_params=active,
                active_params_full_logits=active-(0 if cfg['tie_embeddings'] else embed-d),
                matmul_params_per_token_full_logits=embed+attention['projections']+layers*(active_ffn+router),
                embedding_params=embed, lm_head_params=embed, additional_lm_head_params=head_storage,
                attention_projection_params=attention['projections'], attention_other_params=attention['extra'],
                ffn_params=layers*total_ffn, active_ffn_params=layers*active_ffn, router_params=layers*router,
                router_state_params=layers*router_state, norm_params=norm, expert_params=expert,
                cache_elements_per_token=attention['main']+attention['index'])


def cache_components(cfg, seq, batch, dtype, *, selected_history=False):
    a = attention_accounting(cfg)
    gdn = cfg['attention'].get('gdn', {})
    main_len = min(seq, a['sparse_top_k']) if selected_history and a['sparse_top_k'] else seq
    return dict(main_kv_bytes=storage(batch*main_len*a['main'],dtype),
                index_key_bytes=storage(batch*seq*a['index'],dtype),
                recurrent_state_bytes=storage(batch*a['recurrent'],gdn.get('state_dtype','fp32')),
                convolution_state_bytes=storage(batch*a['convolution'],gdn.get('conv_cache_dtype','bf16')))


def compressed_cache_components(cfg, seq, batch, dtype):
    """Capacity of the V1.2 V4-style cache comparison, excluding compressor state."""
    require(cfg['kind']=='attention_cache' and seq>=0 and batch>0, 'invalid compressed cache input')
    swa, csa, hca = (cfg[k] for k in ('swa_layers', 'csa_layers', 'hca_layers'))
    width = cfg['kv_width']
    local = (swa+csa+hca)*min(seq,cfg['window'])*width
    csa_tokens = csa*(seq//cfg['csa_stride'])
    hca_tokens = hca*(seq//cfg['hca_stride'])
    return dict(local_kv_bytes=storage(batch*local,dtype),
                compressed_kv_bytes=storage(batch*(csa_tokens+hca_tokens)*width,dtype),
                index_key_bytes=storage(batch*csa_tokens*cfg['csa_index_width'],dtype))


def ngram_params(cfg, d):
    tables=cfg['tables']
    require(bool(tables) and all(min(t['buckets'],t['embedding_dim'],t['order'])>0 for t in tables),
            'invalid N-gram tables')
    width=sum(t['embedding_dim'] for t in tables)
    table=sum(t['buckets']*t['embedding_dim'] for t in tables)
    projection=width*d
    gate_type=cfg.get('gate','none')
    require(gate_type in ('none','scalar_linear_with_bias'),'unsupported N-gram gate')
    gate=d+width+1 if gate_type=='scalar_linear_with_bias' else 0
    return dict(table_params=table,projection_params=projection,gate_params=gate,total_params=table+projection+gate,
                lookup_elements_per_token=width,matmul_params_per_token=projection+max(0,gate-1),
                active_params_per_token=width+projection+gate)


def get_ngram(cfg):
    n=load_config(cfg['ngram_config']); require(0<=n['insertion_layer']<cfg['layers'],'invalid N-gram insertion layer')
    return ngram_params(n,cfg['hidden_size'])


def block_params(c):
    d,L,f,h=(c[k] for k in ('hidden_size','layers','intermediate_size','heads'))
    require(min(d,L,f,h)>0 and d%h==0,'invalid encoder/DiT block dimensions')
    # Standard MHA, SwiGLU, 2 affine RMSNorm/block, final RMSNorm, no biases.
    return dict(matrix_params=L*(4*d*d+3*d*f),norm_params=(2*L+1)*d,
                total_params=L*(4*d*d+3*d*f)+(2*L+1)*d)


def omni_params(c,b):
    d=b['hidden_size']; v=c['vision']; t=c['video_temporal']; a=c['audio_encoder']; s=c['audio_talker']
    vd=v['hidden_size']; ad=a['hidden_size']; sd=s['hidden_size']; merge=v['spatial_merge']; ph=v['projector_hidden']
    require(t['hidden_size']==vd,'shared vision and temporal widths must match')
    parts=dict(vision_encoder=block_params(v)['total_params']+v['patch_size']**2*v['channels']*vd,
        visual_projector=merge**2*vd*ph+ph*d,
        video_temporal_module=block_params(t)['total_params'],
        audio_encoder=block_params(a)['total_params']+a['mel_bins']*a['frame_stack']*ad,
        audio_projector=ad*d,
        audio_talker=language_params(s)['total_params'],audio_condition_projector=d*sd)
    return dict(modules=parts,known_extension_params=sum(parts.values()),excluded_modules=['audio_codec_decoder','image_generator','video_generator (separate config)'])


def video_params(c,b):
    t=c['dit']; v=c['vae']; d=t['hidden_size']; p=v['latent_channels']*math.prod(v['patch'])
    core=block_params(t)
    parts=dict(dit_transformer=core['total_params'],latent_input_projection=p*d,latent_output_projection=d*p,
               timestep_mlp=2*d*d,condition_projector=b['hidden_size']*d)
    return dict(modules=parts,known_extension_params=sum(parts.values()),matrix_core_params=core['matrix_params'],patch_dim=p,
                excluded_modules=['video_vae (parameter count unspecified)'])


def world_params(c,b):
    dy=c['dynamics']; ac=c['action']; d=b['hidden_size']; dd=dy['hidden_size']; da=ac['hidden_size']
    parts=dict(dynamics_transformer=block_params(dy)['total_params'],state_input_output=2*dy['state_dim']*dd,
               dynamics_condition=d*dd,action_transformer=block_params(ac)['total_params'],action_input_output=2*ac['action_dim']*da,
               action_condition=d*da,action_timestep_mlp=2*da*da)
    return dict(modules=parts,known_extension_params=sum(parts.values()),excluded_modules=['observation encoders (use Omni separately)','video dynamics alternative','environment'])


def ceildiv(a,b): return (a+b-1)//b


def storage(n,dtype):
    # ideal packed size rounded up to a whole byte
    return (n+1)//2 if dtype=='int4' else n*DTYPES[dtype]


def report(obj): print(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False))


def model_arg(p): p.add_argument('--model',default='dense',help='dense, moe, or path to language config')


def run(main):
    try: main()
    except (ValueError,KeyError,TypeError,FileNotFoundError) as e:
        raise SystemExit(f'error: {e}') from None
