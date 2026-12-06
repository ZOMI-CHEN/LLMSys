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


def language_params(cfg):
    d,L,V = (cfg[k] for k in ('hidden_size','layers','vocab_size'))
    require(all(isinstance(x,int) and x>0 for x in (d,L,V)), 'invalid language dimensions')
    a,f = cfg['attention'],cfg['ffn']
    h=a['query_heads']
    require(h>0,'query heads must be positive')
    if a['type']=='gqa':
        k,r=a['kv_heads'],a['head_dim']
        require(k>0 and r>0 and h%k==0 and h*r==d,'invalid GQA geometry')
        attn=d*h*r+2*d*k*r+h*r*d
        attn_norm=0
        cache_elements=2*k*r
        score_dim=value_dim=r
    elif a['type']=='mla':
        q,c,r,n,v=(a[k] for k in ('q_rank','kv_rank','rope_dim','nope_dim','value_dim'))
        require(min(q,c,r,n,v)>0 and r%2==0,'invalid MLA dimensions')
        # q_a, q_b, kv_a (incl. shared RoPE key), kv_b, output; q/kv RMSNorm.
        attn=d*q+q*h*(n+r)+d*(c+r)+c*h*(n+v)+h*v*d
        attn_norm=q+c
        cache_elements=c+r
        score_dim=n+r; value_dim=v
    else: raise ValueError('unsupported attention type; hybrid variants require their own accounting')
    if f['type']=='dense':
        require(f['intermediate_size']>0,'invalid FFN size')
        expert=3*d*f['intermediate_size']; total_ffn=active_ffn=expert; router=0
    elif f['type']=='moe':
        e,s,k,m=(f[k] for k in ('routed_experts','shared_experts','top_k','expert_intermediate_size'))
        require(e>0 and s>=0 and 0<k<=e and m>0,'invalid MoE geometry')
        expert=3*d*m; total_ffn=(e+s)*expert; active_ffn=(k+s)*expert; router=d*e
    else: raise ValueError('unsupported FFN type')
    embed=V*d; head=V*d
    norm=L*(2*d+attn_norm)+d
    total=embed+(0 if cfg['tie_embeddings'] else head)+L*(attn+total_ffn+router)+norm
    # Unique weights touched by one token, with full-vocabulary logits. Tied table
    # counted once; untied input embedding counts only one selected row.
    active=head+(0 if cfg['tie_embeddings'] else d)+L*(attn+active_ffn+router)+norm
    matmul=head+L*(attn+active_ffn+router)
    return dict(total_params=total,active_params_full_logits=active,matmul_params_per_token_full_logits=matmul,
                embedding_params=embed,lm_head_params=head,additional_lm_head_params=0 if cfg['tie_embeddings'] else head,
                attention_projection_params=L*attn,ffn_params=L*total_ffn,active_ffn_params=L*active_ffn,
                router_params=L*router,norm_params=norm,expert_params=expert,cache_elements_per_token=L*cache_elements,
                per_layer_attention_projection_params=attn,score_dim=score_dim,value_dim=value_dim)


def ngram_params(cfg, d):
    tables=cfg['tables']; require(bool(tables),'N-gram needs tables')
    require(all(t['buckets']>0 and t['embedding_dim']>0 and t['order']>0 for t in tables),'invalid N-gram table')
    m=sum(t['embedding_dim'] for t in tables)
    table=sum(t['buckets']*t['embedding_dim'] for t in tables)
    projection=m*d; gate=d+m+1
    return dict(table_params=table,projection_params=projection,gate_params=gate,total_params=table+projection+gate,
                lookup_elements_per_token=m,matmul_params_per_token=projection+gate-1,
                active_params_per_token=m+projection+gate)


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
