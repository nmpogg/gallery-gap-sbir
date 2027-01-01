"""Train a residual sketch projection on cached baseline embeddings."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gallery_gap import pair_stats


class Bank:
    def __init__(self, path, device):
        with np.load(path) as data:
            self.test = data['test'].tolist()
            self.names = data['names'].tolist()
            self.seen = sorted(set(range(len(self.names))) - set(self.test))
            self.sk, self.ph = [F.normalize(torch.tensor(data[k], device=device)) for k in ('sk', 'ph')]
            self.sy, self.py = [torch.tensor(data[k], device=device) for k in ('sk_y', 'ph_y')]
            self.ids = data['sk_id']
        self.device = device

    def groups(self, labels, classes, unique=False):
        groups = []
        for c in classes:
            idx = (labels == c).nonzero().flatten()
            if unique:
                source = [Path(s).stem.split('-')[0] for s in self.ids[idx.cpu().numpy()]]
                idx = idx[np.unique(source, return_index=True)[1]]
            groups.append(idx)
        return nn.utils.rnn.pad_sequence(groups, batch_first=True, padding_value=-1)

    def prepare(self, classes, unique=False, hard=0):
        self.si = self.groups(self.sy, classes, unique)
        self.pi = self.groups(self.py, classes)
        self.classes = torch.tensor(classes, device=self.device)
        self.neighbors = None
        if hard:
            # Use only the current training classes, never the test gallery.
            centers = F.normalize(torch.stack([self.ph[row[row >= 0]].mean(0) for row in self.pi]))
            score = centers @ centers.T
            score.fill_diagonal_(-torch.inf)
            self.neighbors = score.topk(min(hard, len(classes)-1)).indices

    def sample(self, batch, q=4, m=4, halves=1, indices=False):
        # Different targets per batch keep the diagonal NT-Xent labels valid.
        n = len(self.classes)
        target = torch.randperm(n, device=self.device)[:batch]
        scores = torch.rand(len(target), n, device=self.device)
        other = scores.scatter_(1, target[:, None], -1).topk(8).indices
        if self.neighbors is not None:
            choices = self.neighbors[target]
            other = choices.gather(1, scores.gather(1, choices).topk(8).indices)

        def draw(idx, count):
            noise = torch.rand(idx.shape, device=self.device).masked_fill(idx < 0, -1)
            return idx.gather(-1, noise.topk(count).indices)

        sk = draw(self.si[target], halves*q)
        ph = draw(self.pi[target], halves*2*m)
        neg = draw(self.pi[other], halves*m)
        episodes = []
        for i in range(halves):
            ref, pos = ph[:, 2*i*m:2*(i+1)*m].chunk(2, 1)
            ids = sk[:, i*q:(i+1)*q]
            episodes.append((ids if indices else self.sk[ids], self.ph[ref],
                             self.ph[pos], self.ph[neg[:, :, i*m:(i+1)*m]]))
        return self.classes[target], episodes


def stats(episode, tau=0.):
    return torch.vmap(lambda *x: pair_stats(*x, tau=tau))(*episode)


def smooth_ap(episode, tau):
    """Smooth positive and total ranks on the entire shared candidate pool."""
    sk, _, pos, neg = episode
    sp = sk @ pos.transpose(1, 2)
    sn = sk @ neg.flatten(1, 2).transpose(1, 2)
    # Remove the diagonal sigmoid(0) and add the query's own hit at its rank.
    rank = .5 + torch.sigmoid((sp.unsqueeze(2) - sp.unsqueeze(3)) / tau).sum(-1)
    errors = torch.sigmoid((sn.unsqueeze(2) - sp.unsqueeze(3)) / tau).sum(-1)
    return (errors / (rank + errors)).mean()


def auxiliary(result, method, temp):
    gap = result['gap']
    if method == 'smooth':
        return result['sketch_damage'].mean()
    if method == 'uniform':
        return gap.relu().mean()
    score = result['excess' if method in ('shuffle', 'joint', 'null') else method].detach()
    if method in ('shuffle', 'null'):
        # Preserve the weight distribution but break its assignment to pairs.
        score = score.gather(1, torch.rand_like(score).argsort(1))
    if method in ('joint', 'null'):
        # Hold the independent part fixed and amplify only the interaction.
        score = result['independent'].detach() + 4 * score
    weights = (score / temp).softmax(1)
    return (weights * gap.relu()).sum(1).mean()


def fit(bank, args, method, seed):
    from src.losses import nt_xent_loss
    torch.manual_seed(seed)
    dim = bank.sk.size(1)
    head = nn.Linear(dim, dim, bias=False, device=bank.device)
    nn.init.zeros_(head.weight)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr)
    def project(x):
        return F.normalize(x + head(x), dim=-1)

    for step in range(args.steps):
        torch.manual_seed(seed * 100000 + step)
        _, ((sk, ref, pos, neg),) = bank.sample(args.batch, args.q)
        z = project(sk)
        loss = nt_xent_loss(z[:, 0], pos[:, 0])
        if args.anchor:
            loss = loss + args.anchor * (z - sk).square().sum(-1).mean()
        if method == 'smooth_ap':
            loss = loss + args.lam * smooth_ap((z, ref, pos, neg), args.tau)
        elif method != 'base':
            result = stats((z, ref, pos, neg), args.tau)
            loss = loss + args.lam * auxiliary(result, method, args.temp)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return project, head


@torch.no_grad()
def evaluate(bank, project, dataset, classes, path):
    from src.eval import compute_retrieval_metrics_batched, get_metric_config
    ids = torch.tensor(classes, device=bank.device)
    s, p = torch.isin(bank.sy, ids), torch.isin(bank.py, ids)
    metrics = compute_retrieval_metrics_batched(project(bank.sk[s]), bank.ph[p],
                                               bank.sy[s], bank.py[p], return_per_query=True,
                                               **get_metric_config(dataset))
    np.savez(str(path) + '_ap.npz', ap=metrics['ap'].numpy(), target=bank.sy[s].cpu().numpy())
    return {k: float(metrics[k]) for k in ('mAP', 'precision')}


@torch.no_grad()
def probe(bank, project, seed, q, rounds, retest=None):
    # Mine once on the frozen baseline. All heads retest the same pairs.
    torch.manual_seed(seed)
    rows = []
    keys = ['excess', 'gap', 'additive', 'sketch_damage', 'independent']
    for _ in range(rounds):
        labels, (first, second) = bank.sample(len(bank.classes), q, halves=2, indices=True)
        mine = stats((bank.sk[first[0]], *first[1:]))
        ids, *gallery = second
        sk = (bank.sk if retest is None else retest)[ids]
        test = stats((project(sk), *gallery))
        perm = torch.rand_like(mine['gap']).argsort(1)
        fields = [labels, test['excess'].mean(1), test['gap'].mean(1)]
        for key in keys:
            pick = mine[key].gather(1, perm).argmax(1, keepdim=True)
            idx = perm.gather(1, pick)
            for field in ('gap', 'excess', 'sketch_damage', 'photo_damage'):
                fields.append(test[field].gather(1, idx).flatten())
        rows.append(torch.stack(fields, 1))
    columns = ['target', 'random_E', 'random_G']
    columns += [k + '_' + f for k in keys for f in ('G', 'E', 'sk', 'ph')]
    return dict(zip(columns, torch.cat(rows).cpu().numpy().T))


def main(args):
    bank = Bank(args.cache, 'cuda' if torch.cuda.is_available() else 'cpu')
    dataset = args.cache.stem.removesuffix('_clip')
    rng = np.random.default_rng(args.seed)
    val = rng.permutation(bank.seen)[:20].tolist()
    train = sorted(set(bank.seen) - set(val))
    if args.split == 'test':
        if args.cache.stem.endswith('_clip') and (dataset != 'sketchy_2' or
                (len(bank.sk), len(bank.ph)) != (70281, 85497)):
            raise ValueError('Use the complete Sketchy-2 CLIP cache for testing')
        train, val = bank.seen, bank.test
    args.output.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        bank.prepare(train, hard=args.hard)
        assert (bank.si >= 0).sum(1).min() >= args.q
        assert (bank.pi >= 0).sum(1).min() >= 8
        name = f'{args.cache.stem}_{args.split}_{args.seed}_{method}_{args.tag}'
        path = args.output / name
        if method == 'frozen':
            project = nn.Identity()
        else:
            project, head = fit(bank, args, method, args.seed)
            torch.save(head.state_dict(), str(path) + '.pt')
        metrics = evaluate(bank, project, dataset, val, path)
        bank.prepare(val, unique=dataset.startswith('sketchy'))
        sizes = (bank.si >= 0).sum(1)
        photos = (bank.pi >= 0).sum(1)
        for q in args.probes:
            good = (sizes >= 2*q) & (photos >= 16)
            eligible = [c for c, ok in zip(val, good.tolist()) if ok]
            if len(eligible) < 9:
                print('Skipping probe', q, len(eligible), flush=True)
                continue
            bank.prepare(eligible, unique=dataset.startswith('sketchy'))
            rows = probe(bank, project, args.seed, q, args.rounds)
            np.savez(str(path) + f'_q{q}.npz', **rows)
            metrics[f'E{q}'] = float((rows['excess_E'] - rows['random_E']).mean())
            metrics[f'G{q}'] = float(rows['excess_G'].mean())
        print(name, metrics, flush=True)
        record = dict(vars(args), method=method, train=train, val=val, **metrics)
        Path(str(path) + '.json').write_text(json.dumps(record, default=str, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('cache', type=Path)
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/results'))
    parser.add_argument('--methods', nargs='+', default=['frozen', 'base', 'smooth', 'uniform',
                        'shuffle', 'gap', 'additive', 'sketch_damage', 'independent', 'excess'])
    parser.add_argument('--split', choices=['val', 'test'], default='val')
    parser.add_argument('--tag', default='default')
    parser.add_argument('--probes', type=int, nargs='*', default=[4, 8, 16])
    for key, value in dict(seed=7, steps=500, batch=32, q=4, rounds=30, hard=0, anchor=0.,
                           lr=0.0001, tau=0.02, temp=0.01, lam=1.).items():
        parser.add_argument('--' + key, type=type(value), default=value)
    main(parser.parse_args())
