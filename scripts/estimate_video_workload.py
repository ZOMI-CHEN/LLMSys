#!/usr/bin/env python3
"""Video DiT token grid and idealized joint-attention FLOPs."""
from llmsys_common import *


def estimate(c,b,width,height,frames,steps,batch=1,branches=1,condition_tokens=None):
    v=c['vae']; t=c['dit']; d=t['hidden_size']; L=t['layers']; ct=v['temporal_compression']; ch,cw=v['spatial_compression']; pt,ph,pw=v['patch']
    require(min(width,height,frames,steps,batch,branches,ct,ch,cw,pt,ph,pw)>0,'invalid video dimensions')
    require(t['attention']=='global_full' and t['conditioning']=='joint_sequence','unsupported DiT attention/conditioning')
    lat=[ceildiv(frames,ct),ceildiv(height,ch),ceildiv(width,cw)]
    grid=[ceildiv(x,p) for x,p in zip(lat,[pt,ph,pw])]; n=math.prod(grid)
    m=t['condition_tokens'] if condition_tokens is None else condition_tokens; require(m>=0,'invalid condition tokens')
    N=n+m; p=video_params(c,b); mult=steps*batch*branches
    linear=2*p['matrix_core_params']*N*mult; attention=4*L*d*N*N*mult
    patch=2*(p['modules']['latent_input_projection']+p['modules']['latent_output_projection'])*n*mult
    time=2*p['modules']['timestep_mlp']*mult
    source=t.get('condition_source','backbone_hidden_features')
    schedule=t.get('condition_projection_schedule','once_per_branch')
    require(schedule=='once_per_branch','unsupported condition projection schedule')
    cond=2*p['modules']['condition_projector']*m*batch*branches # precomputed once per branch
    return dict(model=c['name'],condition_backbone=b['name'],condition_source=source,
                condition_projection_schedule=schedule,frames=frames,latent_grid=lat,patch_grid=grid,video_tokens=n,
                condition_tokens=m,joint_tokens=N,steps=steps,batch=batch,cfg_branches=branches,
                processed_joint_tokens=N*mult,dit_known_params=p['known_extension_params'],linear_flops=linear,attention_flops=attention,
                patch_projection_flops=patch,timestep_mlp_flops=time,condition_projection_flops=cond,
                total_flops=linear+attention+patch+time+cond,
                exclusions=['LLM conditioning computation','VAE encode/decode','norms, elementwise ops and softmax','solver arithmetic','communication','padding beyond grid','kernel efficiency'])


def main():
    p=argparse.ArgumentParser(description=__doc__); model_arg(p); p.add_argument('--config',default='llmsys-video'); p.add_argument('--width',type=posint); p.add_argument('--height',type=posint); p.add_argument('--fps',type=posint); g=p.add_mutually_exclusive_group(); g.add_argument('--duration',type=float); g.add_argument('--frames',type=posint); p.add_argument('--steps',type=posint); p.add_argument('--batch',type=posint,default=1); p.add_argument('--cfg-branches',type=posint); p.add_argument('--condition-tokens',type=nonnegative); a=p.parse_args(); c=load_config(a.config); de=c['default']; duration=de['duration_seconds'] if a.duration is None else a.duration; require(math.isfinite(duration) and duration>0,'duration must be finite and positive'); frames=a.frames or math.ceil(duration*(a.fps or de['fps'])); r=estimate(c,backbone(a.model),a.width or de['width'],a.height or de['height'],frames,a.steps or de['steps'],a.batch,a.cfg_branches or de['cfg_branches'],a.condition_tokens); r['total_PFLOPs']=r['total_flops']/1e15; report(r)

if __name__=='__main__': run(main)
