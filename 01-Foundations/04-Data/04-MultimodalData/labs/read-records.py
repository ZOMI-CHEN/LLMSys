"""Reproduce the chapter's records without model weights. Python 3.12.
pip install lerobot==0.4.4 transformers==4.57.3 torch==2.9.1 torchvision==0.24.1 av==15.1.0 datasets==4.8.5 numpy==2.2.6 pyarrow==26.0.1 pillow==13.0.0
python read-records.py /tmp/multimodal
python pusht-events.py /tmp/multimodal/pusht

Use a fresh directory. Cached files can be supplied offline. OBELICS URLs
refer to external publishers; fail loudly if the images have changed.
"""
import hashlib
import json
from pathlib import Path
import sys
from urllib.request import urlretrieve
import wave

import pyarrow.parquet as pq
from PIL import Image
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from transformers import (Qwen2_5_VLProcessor, Qwen2VLVideoProcessor,
                          Qwen2VLImageProcessor, Qwen2TokenizerFast)

HUB = "https://huggingface.co/"
PUSH = HUB + "datasets/lerobot/pusht/resolve/7628202a2180972f291ba1bc6723834921e72c19/"
OB = HUB + "datasets/HuggingFaceM4/OBELICS/resolve/08b7dca61ec09bacd68234ba6c388209b126d31c/"
QWEN = HUB + "Qwen/Qwen2.5-VL-3B-Instruct/resolve/66285546d2b821cf421d4f5eb2576359d3770cd3/"


def fetch(path, url, sha=None):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        urlretrieve(url, tmp)
        tmp.replace(path)
    if sha and hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f"Content changed: {path}")
    return path


def trajectory(root):
    for key in ('meta/info.json', 'meta/stats.json', 'meta/tasks.parquet',
                'meta/episodes/chunk-000/file-000.parquet',
                'data/chunk-000/file-000.parquet', 'videos/observation.image/chunk-000/file-000.mp4'):
        fetch(root / key, PUSH + key)
    ds = LeRobotDataset('lerobot/pusht', root=root, episodes=[0], video_backend='pyav',
                        delta_timestamps={'observation.image': [-0.1, 0.0],
                                          'action': [0.0, 0.1, 0.2, 0.3]})
    raw = pq.read_table(root / 'data/chunk-000/file-000.parquet')
    assert ds.fps == 10 and len(ds) == 161 and raw['episode_index'][161].as_py() == 1
    for i in [0, 100, 158, 160]:
        s = ds[i]
        assert s['episode_index'] == 0 and abs(s['timestamp'].item() - i/10) < 1e-5
        assert s['observation.image'].shape == (2, 3, 96, 96)
        assert s['observation.image_is_pad'].tolist() == [i == 0, False]
        assert s['observation.state'].shape == (2,) and s['action'].shape == (4, 2)
        valid = ~s['action_is_pad']
        assert valid.tolist() == [i+k < len(ds) for k in range(4)]
        rows = raw.slice(i, int(valid.sum())).to_pylist()
        assert all(r['episode_index'] == 0 and r['frame_index'] == i+k for k, r in enumerate(rows))
        torch.testing.assert_close(s['action'][valid], torch.tensor([r['action'] for r in rows]))
        torch.testing.assert_close(s['observation.state'], torch.tensor(rows[0]['observation.state']))
        print(i, s['timestamp'], s['episode_index'], s['task'], s['observation.image'].shape,
              s['observation.image_is_pad'], s['observation.state'], s['action'], valid)
    torch.testing.assert_close(ds[100]['observation.image'][0], ds[99]['observation.image'][1])


def document(root):
    path = fetch(root / "ob.parquet", OB + 'data/train-00000-of-01432-7868eeeadb5c6c6d.parquet')
    row = next(pq.ParquetFile(path).iter_batches(410)).slice(409, 1).to_pylist()[0]
    print(json.loads(row['general_metadata']), row['images'])
    checks = iter(['8b49df3daf25a4b92037ec65b5c710d997fa7465411c81ab87e18fcf7363c1a9',
                   '6fbdc1283d753dc9bd7b6fd13f21df07aebc3f6826c9676650ae34f693c47f21'])
    parts, imgs = [], []
    for text, url in zip(row['texts'], row['images'], strict=True):
        assert (text is None) != (url is None)
        if url is None:
            parts.append(text)
        else:
            f = fetch(root / f'toyota{len(imgs)+1}.jpg', url, next(checks))
            imgs.append(Image.open(f).convert('RGB'))
            parts.append('<|vision_start|><|image_pad|><|vision_end|>')
    model = root / 'qwen'
    for file in ['preprocessor_config.json', 'tokenizer.json', 'tokenizer_config.json']:
        fetch(model / file, QWEN + file)
    p = Qwen2_5_VLProcessor(image_processor=Qwen2VLImageProcessor.from_pretrained(model),
                            tokenizer=Qwen2TokenizerFast.from_pretrained(model),
                            video_processor=Qwen2VLVideoProcessor())
    v = p(text=''.join(parts), images=imgs, return_tensors='pt')
    assert v.image_grid_thw.tolist() == [[1, 48, 74]] * 2
    assert v.pixel_values.shape == (7104, 1176)
    assert v.input_ids.shape == v.attention_mask.shape == (1, 2268)
    assert [len(p.tokenizer.encode(s)) for s in row['texts'] if s] == [261, 182, 45]
    slots = (v.input_ids[0] == p.tokenizer.convert_tokens_to_ids('<|image_pad|>')).nonzero()
    assert slots.flatten().tolist() == [*range(262, 1150), *range(1334, 2222)]
    print([im.size for im in imgs], {k: x.shape for k, x in v.items()}, v.image_grid_thw, len(slots))


def speech(root):
    file = fetch(root/'speech.wav', 'https://raw.githubusercontent.com/ggml-org/whisper.cpp/master/samples/jfk.wav',
                 '59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e')
    with wave.open(str(file)) as w:
        pcm = w.readframes(w.getnframes())
        print(w.getparams(), file.stat().st_size, len(pcm))
        assert w.getparams()[:4] == (1, 2, 16000, 176000) and len(pcm) == 352000


if __name__ == '__main__':
    cache = Path(sys.argv[1]).resolve()
    for fn in sys.argv[2:] or ('trajectory', 'document', 'speech'):
        {'trajectory': trajectory, 'document': document, 'speech': speech}[fn](
            cache / 'pusht' if fn == 'trajectory' else cache)
