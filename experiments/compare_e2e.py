"""Compare paired baseline and Gallery Gap metrics from the Kaggle archive."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from experiments.summarize_gap import interval


def read(path):
    data = torch.load(path, map_location='cpu', weights_only=True)
    ap, labels = data['ap'].numpy(), data['target'].numpy()
    assert np.isfinite(ap).all() and ap.shape == labels.shape
    return ap, labels, float(data['precision'])


def compare(folder):
    pairs = {}
    for path in sorted((folder / 'checkpoints').glob('base_*/metrics_*.pt')):
        seed = int(path.parent.name.split('_')[1])
        epoch = int(path.stem.split('_')[1])
        other = path.parent.with_name(f'gap_{seed}') / path.name
        if not other.is_file():
            raise FileNotFoundError(other)
        base, target, pb = read(path)
        gap, labels, pg = read(other)
        np.testing.assert_array_equal(target, labels)
        pairs.setdefault(epoch, []).append((seed, target, base, gap, pb, pg))

    if not pairs:
        raise ValueError('No paired results in checkpoints/')
    with (folder / 'paired.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'seed', 'base_mAP', 'gap_mAP', 'delta', 'base_P200', 'gap_P200'])
        for epoch, entries in sorted(pairs.items()):
            y = entries[0][1]
            rows = []
            for seed, target, base, gap, pb, pg in entries:
                np.testing.assert_array_equal(y, target)
                rows.append([base.mean(), gap.mean(), (gap-base).mean(), pb, pg])
                writer.writerow([epoch, seed, *rows[-1]])
            diff = np.mean([gap-base for _, _, base, gap, _, _ in entries], axis=0)
            values = [(diff[y == c].sum(), (y == c).sum()) for c in np.unique(y)]
            mean, lo, hi = interval(values)
            print('epoch', epoch, 'seeds', len(entries), 'queries', len(y), 'classes', len(values),
                  'base/gap/difference/P200', np.mean(rows, axis=0), 'paired CI', lo, hi)
            writer.writerow([epoch, 'mean', *np.mean(rows, axis=0)])
            np.testing.assert_allclose(mean, np.mean(rows, axis=0)[2], atol=1e-7)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path, help='Folder containing extracted checkpoints/metrics files')
    compare(parser.parse_args().folder)
