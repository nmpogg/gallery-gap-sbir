"""Cache frozen visual features for the Gallery Gap experiments."""
import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from src.clip.model import VisionTransformer
from src.dataset_retrieval import normal_transform
from src.splits import UNSEEN_CLASSES


class Images(Dataset):
    def __init__(self, root, names, test, limit):
        self.transform = normal_transform()
        self.paths, self.labels = [], []
        rng = random.Random(42)
        for i, name in enumerate(names):
            files = sorted(p for p in (root / name).iterdir() if p.is_file())
            if name not in test and len(files) > limit:
                files = rng.sample(files, limit)
            self.paths.extend(files)
            self.labels.extend([i] * len(files))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(ImageOps.pad(image.convert('RGB'), (224, 224)))


@torch.inference_mode()
def encode(model, prompt, images):
    loader = DataLoader(images, batch_size=192, num_workers=2, pin_memory=True)
    features = []
    for i, x in enumerate(loader):
        if i % 50 == 0:
            print(i, '/', len(loader), flush=True)
        tokens = None if prompt is None else prompt.expand(len(x), -1, -1)
        with torch.autocast('cuda'):
            features.append(model(x.cuda(non_blocking=True), prompt=tokens).float().cpu())
    x = torch.cat(features)
    assert torch.isfinite(x).all() and (x.norm(dim=1) > 0).all()
    return x.numpy()


def cache(args):
    dataset = args.dataset
    root = args.input / dataset.split('_')[0]
    test = UNSEEN_CLASSES[dataset]
    names = sorted(p.name for p in (root / 'sketch').iterdir() if p.is_dir())
    assert set(test) <= set(names), set(test) - set(names)
    output = args.output / (dataset + ('_clip' if args.clip else '') + '.npz')
    data = dict(names=names, test=[names.index(c) for c in test])
    if args.clip:
        from src import clip
        model = clip.load('ViT-B/32', device='cpu')[0].visual.cuda().eval()
        prompt = None
    else:
        folder = args.input / ('baseline-' + dataset.replace('_', ''))
        path, = folder.glob('best.*')
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        state = checkpoint['state_dict']
        model = VisionTransformer(224, 32, 768, 12, 12, 512).cuda().eval()
        data['steps'] = checkpoint['global_step']
    for key, mode, prefix, token in [('sk', 'sketch', 'sketch_visual.', 'sk_prompt'),
                                     ('ph', 'photo', 'clip.visual.', 'img_prompt')]:
        if not args.clip:
            model.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
            prompt = state[token].cuda()
        images = Images(root / mode, names, test if not args.clip else [], args.limit)
        print(dataset, mode, len(images), len(names), flush=True)
        if key == 'sk' and not args.clip:
            train_size = sum(1 for y in images.labels if y not in data['test'])
            # Count uncapped training sketches to check the split against Lightning.
            total = sum(len(list((root / mode / c).iterdir())) for c in names if c not in test)
            expected = math.ceil(total / 64) * (checkpoint['epoch'] + 1)
            print('train sample', train_size, 'expected steps', expected, 'stored', data['steps'])
            data['expected_steps'] = expected
        data[key] = encode(model, prompt, images)
        data[key + '_y'] = images.labels
        data[key + '_id'] = [p.name for p in images.paths]
    np.savez(output, **data)
    print('Saved', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True, choices=UNSEEN_CLASSES)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input/datasets/nmpogg'))
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working'))
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--clip', action='store_true')
    cache(parser.parse_args())
