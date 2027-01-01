"""Class bootstrap for paired Gallery Gap experiments. Run on extracted results."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(values, seed=7):
    # Sum and count per class. Resample whole classes and preserve query weighting.
    sums, counts = np.asarray(values, dtype=float).T
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(sums), size=(5000, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    lo, hi = np.quantile(means, [.025, .975])
    return sums.sum() / counts.sum(), lo, hi


def summarize(folder):
    groups = defaultdict(dict)
    for path in sorted(folder.rglob('*.json')):
        record = json.loads(path.read_text())
        if 'method' not in record:
            continue
        key = Path(record['cache']).stem, record['split'], record['tag'], record['seed']
        groups[key][record['method']] = path.with_suffix('')
    stats = defaultdict(lambda: defaultdict(list))
    for (dataset, split, tag, seed), paths in groups.items():
        for method, path in paths.items():
            def add(metric, target, diff):
                key = dataset, split, tag, method, metric
                for c in np.unique(target):
                    x = diff[target == c].astype(float)
                    stats[key][int(c)].append((x.sum(), len(x)))

            with np.load(str(path) + '_ap.npz') as data:
                add('mAP', data['target'], data['ap'])
                for base in ('frozen', 'base', 'smooth', 'smooth_ap', 'uniform', 'shuffle',
                             'gap', 'independent', 'null', 'sketch_damage'):
                    if base not in paths or base == method:
                        continue
                    with np.load(str(paths[base]) + '_ap.npz') as other:
                        np.testing.assert_array_equal(data['target'], other['target'])
                        add('mAP-' + base, data['target'], data['ap'] - other['ap'])
            for probe in path.parent.glob(path.name + '_q*.npz'):
                q = probe.stem.split('_')[-1]
                with np.load(probe) as rows:
                    for field in ('E', 'G'):
                        add(q + '_' + field + '-random', rows['target'],
                            rows['excess_' + field] - rows['random_' + field])
                    for field in ('sk', 'ph'):
                        add(q + '_AP_' + field, rows['target'], 1 - rows['excess_' + field])
                    if 'frozen' in paths and method != 'frozen':
                        with np.load(str(paths['frozen']) + '_' + q + '.npz') as ref:
                            np.testing.assert_array_equal(ref['target'], rows['target'])
                            np.testing.assert_allclose(ref['excess_ph'], rows['excess_ph'])
                            add(q + '_G-frozen', rows['target'], rows['excess_G'] - ref['excess_G'])
    for key, classes in sorted(stats.items()):
        # Average seeds within a class before bootstrapping. Validation class sets can vary.
        values = [np.mean(v, axis=0) for v in classes.values()]
        yield (*key, len(values), *interval(values))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    with (args.folder / 'summary.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset', 'split', 'tag', 'method', 'metric', 'classes', 'mean', 'lo', 'hi'])
        writer.writerows(summarize(args.folder))
