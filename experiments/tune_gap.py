"""Continue the Sketchy-2 baseline with frozen photos and a separate gap batch."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F

from experiments.gap import Bank, auxiliary, evaluate, probe, smooth_ap, stats
from src.clip import load, tokenize
from src.clip.model import VisionTransformer, build_model
from src.losses import nt_xent_loss
from src.model import freeze_all_but_ln


def warm(bank, root, dest):
    # Aligned with the embedding cache, including the original order within classes.
    def read(i):
        path = root / 'sketch' / bank.names[bank.sy[i]] / bank.ids[i]
        with Image.open(path) as image:
            return np.asarray(ImageOps.pad(image.convert('RGB'), (224, 224)))

    x = np.lib.format.open_memmap(dest, mode='w+', dtype='uint8',
                                  shape=(len(bank.sk), 224, 224, 3))
    with ThreadPoolExecutor(24) as pool:
        for start in range(0, len(x), 512):
            ids = range(start, min(start + 512, len(x)))
            x[start:start + 512] = np.stack(list(pool.map(read, ids)))
            if start % 4096 == 0:
                print('Decoded', start, '/', len(x), flush=True)
    x.flush()


def load_visual(state):
    visual = VisionTransformer(224, 32, 768, 12, 12, 512)
    visual.load_state_dict({k.removeprefix('sketch_visual.'): v for k, v in state.items()
                            if k.startswith('sketch_visual.')})
    freeze_all_but_ln(visual)
    return visual.cuda(), torch.nn.Parameter(state['sk_prompt'].cuda())


@torch.no_grad()
def classifier(state, names):
    clip = build_model({k.removeprefix('clip.'): v for k, v in state.items() if k.startswith('clip.')})
    clip.float().cuda()
    tokens = tokenize([f"a photo of a {name.replace('_', ' ')}." for name in names])
    return F.normalize(clip.encode_text(tokens.cuda())), clip.logit_scale.exp()


def tune(args, bank):
    train = bank.seen
    val = bank.test
    if args.split == 'val':
        val = np.random.default_rng(args.seed).permutation(train)[:20].tolist()
        train = sorted(set(train) - set(val))
    bank.prepare(train, hard=args.hard)
    names = [bank.names[c] for c in train]
    clean = args.cache.stem.endswith('_clip')
    if clean:
        clip = load('ViT-B/32', device='cpu')[0].cuda()
        tokens = tokenize([f"a photo of a {name.replace('_', ' ')}." for name in names])
        with torch.no_grad():
            text = F.normalize(clip.encode_text(tokens.cuda()))
            scale = clip.logit_scale.exp()
        model = clip.visual
        del clip
        freeze_all_but_ln(model)
        torch.manual_seed(args.seed)
        prompt = torch.nn.Parameter(torch.randn(1, 768, device='cuda'))
    else:
        root = args.input / 'baseline-sketchy2'
        state = torch.load(next(root.glob('best.*')), map_location='cpu', weights_only=False)['state_dict']
        text, scale = classifier(state, names)
        model, prompt = load_visual(state)
        del state
    opt = torch.optim.Adam([
        {'params': [prompt], 'lr': 1e-5 * args.rate},
        {'params': [p for p in model.parameters() if p.requires_grad], 'lr': 1e-6 * args.rate}])
    scaler = torch.amp.GradScaler('cuda')
    images = np.load(args.images, mmap_mode='r')
    mean = torch.tensor([.48145466, .4578275, .40821073], device='cuda')
    std = torch.tensor([.26862954, .26130258, .27577711], device='cuda')

    def encode(ids, use_prompt=True):
        x = torch.from_numpy(images[ids.cpu().numpy()]).cuda()
        x = ((x.float() / 255 - mean) / std).permute(0, 3, 1, 2).contiguous()
        with torch.autocast('cuda'):
            return model(x, prompt.expand(len(x), -1, -1) if use_prompt else None).float()

    ids = torch.isin(bank.sy, bank.classes).nonzero().flatten()
    val_ids = torch.isin(bank.sy, torch.tensor(val, device='cuda')).nonzero().flatten()
    labels = torch.searchsorted(bank.classes, bank.sy)
    counts = (bank.pi >= 0).sum(1)
    torch.manual_seed(args.seed)
    name = f'{args.cache.stem}_{args.split}_{args.seed}_{args.method}_{args.tag}'
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / name
    with torch.no_grad():
        model.eval()
        check = F.cosine_similarity(encode(ids[:192], not clean), bank.sk[ids[:192]]).mean().item()
        print(name, 'cache agreement', check, flush=True)
        assert check > .999
    model.train()
    for step in range(args.steps):
        torch.manual_seed(args.seed * 100000 + step)
        if step % (len(ids) // 64) == 0:
            batches = ids[torch.randperm(len(ids), device='cuda')].split(64)
        batch = batches[step % (len(ids) // 64)]
        y = labels[batch]
        col = (torch.rand(len(y), device='cuda') * counts[y]).long()
        ph = bank.ph[bank.pi[y, col]]
        # Keep the baseline contrastive batch separate from repeated-class queries.
        _, ((sk_ids, ref, pos, neg),) = bank.sample(8, args.q, indices=True)
        z = F.normalize(encode(torch.cat([batch, sk_ids.flatten()])))
        loss = nt_xent_loss(z[:64], ph)
        loss = loss + .5 * F.cross_entropy(scale * (z[:64] @ text.T), y)
        if args.method != 'base':
            episode = (z[64:].reshape(8, args.q, -1), ref, pos, neg)
            aux = (smooth_ap(episode, .02) if args.method == 'smooth_ap'
                   else auxiliary(stats(episode, .02), args.method, args.temp))
            loss = loss + args.lam * aux
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 150 == 0:
            print(name, step, float(loss.detach()), flush=True)

    with torch.no_grad():
        model.eval()
        updated = F.normalize(torch.cat([encode(x) for x in val_ids.split(192)]))
        original = bank.sk[val_ids]
        bank.sk[val_ids] = updated
        metrics = evaluate(bank, torch.nn.Identity(), 'sketchy_2', val, path)
        bank.sk[val_ids] = original
        # Replay the fixed mining half, with only retest sketches replaced.
        bank.prepare(val, unique=True)
        for q in (4, 8):
            assert (bank.si >= 0).sum(1).min() >= 2*q
            new_sk = bank.sk.clone()
            new_sk[val_ids] = updated
            rows = probe(bank, torch.nn.Identity(), args.seed, q, 100, retest=new_sk)
            np.savez(str(path) + f'_q{q}.npz', **rows)
            metrics[f'G{q}'] = float(rows['excess_G'].mean())
        print(name, metrics, flush=True)
        record = dict(vars(args), train=train, val=val, **metrics)
        Path(str(path) + '.json').write_text(json.dumps(record, default=str, indent=2))
        if args.save:
            params = {'sketch_visual.' + k: p.cpu() for k, p in model.named_parameters() if p.requires_grad}
            torch.save(dict(params, sk_prompt=prompt.cpu()), str(path) + '.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('--input', type=Path, default=Path('/kaggle/input/datasets/nmpogg'))
    parser.add_argument('--images', type=Path, default=Path('/tmp/sketches.npy'))
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/results'))
    parser.add_argument('--warm', action='store_true')
    parser.add_argument('--save', action='store_true')
    parser.add_argument('--method', default='excess')
    parser.add_argument('--tag', default='tune')
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    for key, value in dict(seed=7, steps=900, q=4, lam=1., temp=.01, hard=16, rate=1.).items():
        parser.add_argument('--' + key, type=type(value), default=value)
    args = parser.parse_args()
    if args.warm:
        if args.cache.stem.endswith('_clip'):
            load('ViT-B/32', device='cpu')
        warm(Bank(args.cache, 'cpu'), args.input / 'sketchy', args.images)
    else:
        tune(args, Bank(args.cache, 'cuda'))
