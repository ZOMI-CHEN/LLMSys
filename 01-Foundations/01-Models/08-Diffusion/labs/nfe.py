"""python nfe.py --sd /path/to/tiny-sd --clip /path/to/clip-vit-base-patch32 --out results
Python 3.9, torch 2.6.0, diffusers 0.32.2, transformers 4.48.3, accelerate 1.3.0,
huggingface-hub 0.28.1, numpy 2.0.2, Pillow 11.3.0. Use --stage sample or --stage score separately.
Model revisions: segmind/tiny-sd@cad0bd7495fa6c4bcca01b19a723dc91627fe84f
openai/clip-vit-base-patch32@3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268 (PyTorch .bin).
"""
import argparse
import csv
import hashlib
import time
from pathlib import Path
import torch
from PIL import Image

prompts = [
    'a photograph of a red train at a railway station, clear blue sky',
    'a photograph of a green frog on a lily pad in a pond',
    'a photograph of a red ceramic cup on a blue wooden table',
]
levels = [2, 4, 8, 16]
seeds = [17, 42]
weights = {
    'unet/diffusion_pytorch_model.bin': 'c9b63e57cb1479c946c73bf5484bc1a823dbe565158ea0ee40015a18844d9f29',
    'text_encoder/pytorch_model.bin': 'f99d8915149c782551f7d14aae5ca0b6e76a6e94d30e5dc86a349b228fbf92ad',
    'vae/diffusion_pytorch_model.bin': '279228e5296858f5d330db506ff6a51fdcad0d69f87634b5e9133406110af9bf',
    'pytorch_model.bin': 'a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f',
}

def check(path, key):
    digest = hashlib.sha256()
    with (path/key).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    if digest.hexdigest() != weights[key]:
        raise ValueError(key)

def sample(args):
    from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
    for key in list(weights)[:3]:
        check(args.sd, key)
    device = args.device
    pipe = StableDiffusionPipeline.from_pretrained(
        args.sd, local_files_only=True, use_safetensors=False,
        torch_dtype=torch.float16 if device!='cpu' else torch.float32).to(device)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(
        pipe.scheduler.config, algorithm_type='dpmsolver++', solver_order=2)
    pipe.set_progress_bar_config(disable=True)
    calls = []
    handle = pipe.unet.register_forward_pre_hook(lambda _, x: calls.append(x[0].shape[0]))
    def generate(i, seed, n):
        g = torch.Generator(device='cpu').manual_seed(seed)
        calls.clear()
        sync = getattr(torch,device).synchronize if device!='cpu' else lambda: None
        sync()
        t = time.perf_counter()
        im = pipe(prompts[i], height=512, width=512, generator=g,
                  guidance_scale=7.5, num_inference_steps=n).images[0]
        sync()
        seconds = time.perf_counter()-t
        assert calls == [2]*n, calls
        return im, seconds
    generate(0, 0, 4)
    with (args.out/'timing.csv').open('w') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(['prompt_id','prompt','seed','nfe','seconds','image'])
        for j, seed in enumerate(seeds):
            for i, prompt in enumerate(prompts):
                order=levels if (3*j+i)%2==0 else levels[::-1]
                for n in order:
                    im, seconds = generate(i, seed, n)
                    name=f'{i}-{seed}-{n}.png'
                    im.save(args.out/name)
                    w.writerow([i,prompt,seed,n,round(seconds,5),name])
                    f.flush()
                    print(name,seconds,flush=True)
    handle.remove()

def score(args):
    from transformers import CLIPModel, CLIPImageProcessor, CLIPTokenizer
    import statistics
    check(args.clip, 'pytorch_model.bin')
    model=CLIPModel.from_pretrained(args.clip,local_files_only=True).eval()
    processor=CLIPImageProcessor.from_pretrained(args.clip,local_files_only=True)
    tokenizer=CLIPTokenizer.from_pretrained(args.sd/'tokenizer',local_files_only=True)
    with (args.out/'timing.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==24
    with (args.out/'nfe.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])+['clip_cosine'],lineterminator='\n')
        writer.writeheader()
        for row in rows:
            image=Image.open(args.out/row['image']).convert('RGB')
            x=processor(images=image,return_tensors='pt')
            y=tokenizer(row['prompt'],return_tensors='pt')
            result=model(**x,**y)
            row['clip_cosine']=round((result.image_embeds*result.text_embeds).sum().item(),6)
            writer.writerow(row)
    for n in levels:
        group=[r for r in rows if int(r['nfe'])==n]
        print(n, statistics.median(float(r['seconds']) for r in group),
              statistics.mean(r['clip_cosine'] for r in group))
    sheet=Image.new('RGB',(4*256,3*256))
    for i in range(3):
        for j,n in enumerate(levels):
            im=Image.open(args.out/f'{i}-17-{n}.png')
            sheet.paste(im.resize((256,256),Image.Resampling.LANCZOS),(256*j,256*i))
    sheet.save(args.out/'nfe-grid.jpg',quality=95)
    from zipfile import ZipFile
    with ZipFile(args.out/'nfe-samples.zip','w') as archive:
        for row in rows:
            archive.write(args.out/row['image'],row['image'])
        archive.write(args.out/'nfe.csv','nfe.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sd',type=Path,required=True)
    parser.add_argument('--clip',type=Path)
    parser.add_argument('--device',default='mps',choices=['mps','cuda','cpu'])
    parser.add_argument('--out',type=Path,default=Path('results'))
    parser.add_argument('--stage',choices=['all','score','sample'],default='all')
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    with torch.inference_mode():
        if args.stage!='score':
            sample(args)
        if args.stage!='sample':
            score(args)
