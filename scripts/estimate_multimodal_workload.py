#!/usr/bin/env python3
"""Analytical vision/video/audio token counts for Omni input."""
from llmsys_common import *


def estimate(c,width,height,frames,text_tokens,audio_frames=0):
    v=c['vision']; p=v['patch_size']; s=v['spatial_merge']; t=c['video_temporal']['temporal_merge']; a=c['audio_encoder']['frame_stack']
    require(min(width,height,frames,p,s,t,a)>0 and min(text_tokens,audio_frames)>=0,'invalid input shape')
    gh,gw=ceildiv(height,p),ceildiv(width,p); raw=frames*gh*gw
    visual=ceildiv(frames,t)*ceildiv(gh,s)*ceildiv(gw,s); audio=ceildiv(audio_frames,a)
    return dict(raw_visual_patch_tokens=raw,visual_tokens=visual,audio_tokens=audio,text_tokens=text_tokens,
                backbone_input_tokens=visual+audio+text_tokens,spatial_patch_grid=[gh,gw],
                assumptions=['pad before patchify and spatial merge','audio_frames counts input mel frames, not waveform samples','excludes special tokens','no content-adaptive compression'])


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--width',type=posint,default=448); p.add_argument('--height',type=posint,default=224); p.add_argument('--frames',type=posint,default=32); p.add_argument('--text-tokens',type=nonnegative,default=256); p.add_argument('--audio-frames',type=nonnegative,default=0); a=p.parse_args(); report(estimate(load_config('llmsys-omni'),a.width,a.height,a.frames,a.text_tokens,a.audio_frames))

if __name__=='__main__': run(main)
