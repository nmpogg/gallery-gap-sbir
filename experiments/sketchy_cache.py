"""One full pass over Sketchy-2. Both encoders share each decoded batch."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from experiments.cache_gap import Images
from src import clip
from src.clip.model import VisionTransformer
from src.splits import UNSEEN_CLASSES


@torch.inference_mode()
def extract(gpu, key, images, state, raw):
    torch.cuda.set_device(gpu)
    prefix, token = ('sketch_visual.', 'sk_prompt') if key == 'sk' else ('clip.visual.', 'img_prompt')
    model = VisionTransformer(224, 32, 768, 12, 12, 512)
    model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
    model.cuda().eval()
    prompt = state[token].cuda()
    if raw is not None:
        original = VisionTransformer(224, 32, 768, 12, 12, 512)
        original.load_state_dict(raw)
        original.cuda().eval()
    # Worker threads overlap small remote file reads without forking CUDA processes.
    features, pretrained = [], []
    with ThreadPoolExecutor(12) as pool:
        def read(start):
            return [pool.submit(images.__getitem__, i)
                    for i in range(start, min(start + 192, len(images)))]
        pending = read(0)
        for i in range(0, len(images), 192):
            batch, pending = pending, read(i + 192)
            x = torch.stack([job.result() for job in batch]).cuda()
            with torch.autocast('cuda'):
                z = model(x, prompt=prompt.expand(len(x), -1, -1))
                if raw is not None:
                    pretrained.append(original(x).float().cpu())
            features.append(z.float().cpu())
            if i % 3840 == 0:
                print(key, i, '/', len(images), flush=True)
    arrays = [torch.cat(features)]
    if raw is not None:
        arrays.append(torch.cat(pretrained))
    assert all(torch.isfinite(a).all() and (a.norm(dim=1) > 0).all() for a in arrays)
    return [a.numpy() for a in arrays]


if __name__ == '__main__':
    torch.set_num_threads(1)
    folder = Path('/kaggle/input/datasets/nmpogg')
    root = folder / 'sketchy'
    names = sorted(p.name for p in (root / 'sketch').iterdir() if p.is_dir())
    test = UNSEEN_CLASSES['sketchy_2']
    assert len(names) == 125 and len(test) == 21
    data = dict(names=names, test=[names.index(c) for c in test])
    datasets = {}
    for key, mode in [('sk', 'sketch'), ('ph', 'photo')]:
        images = Images(root / mode, names, test, limit=10**9)
        datasets[key] = images
        data[key + '_y'] = images.labels
        data[key + '_id'] = [p.name for p in images.paths]
        print(mode, len(images), data[key + '_id'][:3], flush=True)
    path, = (folder / 'baseline-sketchy2').glob('best.*')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    n = sum(y not in data['test'] for y in data['sk_y'])
    print('train sketches', n, 'expected steps', ((n+63)//64)*(ckpt['epoch']+1),
          'stored steps', ckpt['global_step'], flush=True)
    try:
        raw = clip.load('ViT-B/32', device='cpu')[0].visual.state_dict()
    except Exception as err:
        print('CLIP unavailable', err, flush=True)
        raw = None
    with ThreadPoolExecutor(2) as pool:
        jobs = {k: pool.submit(extract, i, k, ds, ckpt['state_dict'], raw)
                for i, (k, ds) in enumerate(datasets.items())}
        for i, suffix in enumerate(['', '_clip'] if raw is not None else ['']):
            output = Path('/kaggle/working') / ('sketchy_2' + suffix + '.npz')
            np.savez(output, **data, **{k: job.result()[i] for k, job in jobs.items()})
            print('saved', output, flush=True)
