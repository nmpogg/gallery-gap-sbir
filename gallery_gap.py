"""Shared distractor pairs for categorical ZS-SBIR. Standalone PyTorch pilot.

python gallery_gap.py                         # math and gradient tests
python gallery_gap.py seen_features.npz        # split-half diagnostic
NPZ keys: sk, ph (2-D float embeddings), sk_y, ph_y (1-D integer labels).
Use held-out validation classes only. One row per distinct image or sketch.
This module never alters your training files or benchmark evaluator.
"""
import argparse
import math
from itertools import combinations

import numpy as np
import torch
import torch.nn.functional as F


def _unit(x):
    return F.normalize(x.float() if x.dtype not in (torch.float32, torch.float64) else x, dim=-1)


def _damage(query, pos, neg, pairs, tau):
    # query [Q,D], pos [P,D], neg [C,M,D]. One query category.
    q = _unit(query)
    sp = (q @ _unit(pos).T).sort(dim=1, descending=True).values
    sn = torch.einsum("qd,cmd->qcm", q, _unit(neg))
    diff = sn[:, :, None, :] - sp[:, None, :, None]  # Q,C,P,M
    outranks = (diff >= 0).to(sp.dtype) if tau == 0 else torch.sigmoid(diff / tau)
    n = outranks.sum(-1)  # Q,C,P
    j = torch.arange(1, sp.shape[1]+1, device=q.device, dtype=q.dtype)

    def mean_loss(count):
        return (count / (j + count)).mean(dim=(0, 2))

    left, right = n[:, pairs[0]], n[:, pairs[1]]
    # Exact mean over all permutations of query identities for the second class.
    # O(Q^2 * P * C^2) for small probe groups. Only used for mining.
    with torch.no_grad():
        crossed = left[:, None] + right[None, :]
        independent = (crossed / (j + crossed)).mean(dim=(0, 1, 3))
    return mean_loss(n), mean_loss(left + right), independent


def pair_stats(sk, ref, pos, neg, tau=0.0):
    """Compare sketch vs photo queries on exactly the same gallery.
    sk [Q,D] and ref [R,D] query the same target category; ref and pos [P,D]
    MUST be disjoint photos. neg [C,M,D] has C other classes of M photos.
    tau=0: all-ranks AP with negative-first ties, no score threshold.
    tau>0: smooth surrogate. Photo embeddings are detached by design.
    """
    if tau < 0 or not math.isfinite(tau):
        raise ValueError("tau must be finite and nonnegative")
    if any(t.ndim != 2 for t in (sk, ref, pos)) or neg.ndim != 3 or len(neg) < 2:
        raise ValueError("expected sk[Q,D], ref[R,D], pos[P,D], neg[C,M,D], C >= 2")
    if any(t.numel() == 0 or t.shape[-1] != sk.shape[1] or t.device != sk.device
           for t in (sk, ref, pos, neg)):
        raise ValueError("use nonempty embeddings with the same dimension and device")
    pairs = torch.triu_indices(len(neg), len(neg), offset=1, device=sk.device)
    ref, pos, neg = ref.detach().to(sk.dtype), pos.detach().to(sk.dtype), neg.detach().to(sk.dtype)
    s1, s2, si = _damage(sk, pos, neg, pairs, tau)
    p1, p2, pi = _damage(ref, pos, neg, pairs, tau)
    single, gap = s1 - p1, s2 - p2
    additive = single[pairs[0]] + single[pairs[1]]
    return dict(pairs=pairs.T, single=single, gap=gap, interaction=gap-additive,
                additive=additive, sketch_damage=s2, photo_damage=p2,
                independent=si-pi, excess=gap.detach()-(si-pi))


def gallery_gap_loss(sk, ref, pos, neg, tau=0.02, selection_temp=0.01):
    """Auxiliary loss. Pass sk with gradients on and a fixed photo bank."""
    if tau <= 0 or selection_temp <= 0 or not math.isfinite(selection_temp):
        raise ValueError("use positive finite temperatures")
    if len(sk) < 2 or len(ref) < 2:
        raise ValueError("need multiple queries per modality for the interaction")
    stats = pair_stats(sk, ref, pos, neg, tau)
    w = (stats["excess"] / selection_temp).softmax(dim=0)  # detached
    return (w * stats["gap"].relu()).sum()


@torch.no_grad()
def pilot(path, episodes=300, classes=8, m=4, q=4, seed=7):
    """Mine with one half. Evaluate those exact class pairs on independent samples.
    Reports diagnostic means only, not official mAP or independent confidence intervals.
    """
    if min(episodes, m, q) < 1 or classes < 3:
        raise ValueError("need positive episodes/m/q and >=3 distractor classes")
    with np.load(path, allow_pickle=False) as data:
        sk, ph = [torch.as_tensor(data[k], dtype=torch.float32) for k in ("sk", "ph")]
        sy, py = data["sk_y"], data["ph_y"]
    for x, y in [(sk, sy), (ph, py)]:
        if x.ndim != 2 or y.shape != (len(x),) or not torch.isfinite(x).all() or (x.norm(dim=-1) == 0).any():
            raise ValueError("check shapes, NaNs or zero embeddings")
    rng = np.random.default_rng(seed)
    si = {a: np.flatnonzero(sy == a) for a in np.unique(sy)}
    pi = {a: np.flatnonzero(py == a) for a in np.unique(py)}
    pool = [a for a in pi if len(pi[a]) >= 2*m]
    targets = [a for a in pool if a in si and len(si[a]) >= 2*q and len(pi[a]) >= 4*m]
    if len(pool) <= classes or not targets:
        raise ValueError("insufficient classes or disjoint images; reduce --classes, --m or --q")
    rows = []
    for _ in range(episodes):
        y = rng.choice(targets)
        others = rng.choice([a for a in pool if a != y], classes, replace=False)
        sq = sk[rng.choice(si[y], 2*q, replace=False)].reshape(2, q, -1)
        photos = ph[rng.choice(pi[y], 4*m, replace=False)].reshape(2, 2, m, -1)
        ns = np.stack([rng.choice(pi[a], 2*m, replace=False) for a in others])
        neg = ph[ns].reshape(classes, 2, m, -1)
        mine, test = [pair_stats(sq[i], photos[i, 0], photos[i, 1], neg[:, i])
                      for i in range(2)]
        # Randomize ties reproducibly. All choices are made only on the mining half.
        perm = torch.as_tensor(rng.permutation(len(mine["gap"])))
        def choose(key):
            return perm[mine[key][perm].argmax()]
        a, b, c = [choose(k) for k in ("gap", "additive", "sketch_damage")]
        d, e = choose("independent"), choose("excess")
        rows.append([test["gap"][a], test["gap"][b], test["gap"][c],
                     test["gap"].mean(), test["gap"][d], test["gap"][e],
                     test["excess"][e], test["excess"].mean(), float(a != b)])
    names = ["gap_joint", "gap_additive", "gap_sk_only", "gap_random_mean",
             "gap_independent", "gap_excess_choice", "excess_retested",
             "excess_random_mean", "different_choice_rate"]
    return dict(zip(names, np.asarray(rows, dtype=float).mean(0).tolist()))


def self_test():
    # q1 and q2 suffer different mistakes in sketch, the same mistake in photo.
    sk = torch.tensor([[1.,0.,0.,0.], [0.,1.,0.,0.]])
    ref = torch.tensor([[0.,0.,1.,0.], [0.,0.,0.,1.]])
    pos = torch.ones(1, 4)
    neg = torch.tensor([[[1.,0.,1.,0.]], [[0.,1.,1.,0.]]])
    ex = pair_stats(sk, ref, pos, neg)
    assert torch.allclose(ex["single"], torch.zeros(2))
    assert abs(ex["gap"].item() - 1/6) < 1e-6
    assert abs(ex["independent"].item()) < 1e-6
    assert abs(ex["excess"].item() - 1/6) < 1e-6
    print("Example: individual gaps 0, 0; joint gap = excess = 1/6")

    # Independently sort each gallery to verify the count formula.
    torch.manual_seed(19)
    checked = 0
    for _ in range(50):
        sk, ref, pos, neg = [torch.randn(*shape, dtype=torch.double) for shape in
                            [(4,16), (3,16), (5,16), (8,4,16)]]
        out = pair_stats(sk, ref, pos, neg)
        for i, (a,b) in enumerate(combinations(range(len(neg)), 2)):
            gallery = _unit(torch.cat([neg[a], neg[b], pos]))
            for query, key in [(sk, "sketch_damage"), (ref, "photo_damage")]:
                order = (_unit(query) @ gallery.T).argsort(descending=True, stable=True)
                hit = (order >= 2*neg.shape[1]).double()
                prec = hit.cumsum(1) / torch.arange(1, len(gallery)+1)
                ap = (prec * hit).sum(1).mean() / len(pos)
                assert abs((1-ap-out[key][i]).item()) < 1e-10
                checked += 1
    print("Direct AP agreement:", checked, "query-group/gallery checks")
    x = sk.requires_grad_()
    ref.requires_grad_()
    # Freeze mining weights during finite differences (stop-gradient in loss).
    weights = (pair_stats(x, ref, pos, neg, 0.08)["excess"] / 0.01).softmax(0)
    def f(v):
        return (weights * pair_stats(v, ref, pos, neg, 0.08)["gap"].relu()).sum()
    assert torch.autograd.gradcheck(f, (x,), fast_mode=True)
    loss = gallery_gap_loss(x, ref, pos, neg, tau=0.08)
    assert torch.allclose(loss, f(x))
    assert torch.allclose(torch.autograd.grad(loss, x, retain_graph=True)[0],
                          torch.autograd.grad(f(x), x)[0])
    loss.backward()
    assert ref.grad is None and torch.isfinite(x.grad).all() and x.grad.norm() > 0
    print("Gradient check passed. No gradient to photo reference.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?")
    for key, val in [("episodes",300), ("classes",8), ("m",4), ("q",4), ("seed",7)]:
        parser.add_argument("--"+key, type=int, default=val)
    args = parser.parse_args()
    if args.path:
        print(pilot(**vars(args)))
    else:
        self_test()
