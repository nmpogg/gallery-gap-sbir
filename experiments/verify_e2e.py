"""Compare the first and last stored epoch of the paired training runs."""
import json
from pathlib import Path
import torch


def inspect(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    weights = ckpt['state_dict']
    keys = ['sketch_visual.ln_post.weight', 'clip.visual.ln_post.weight', 'sk_prompt', 'img_prompt']
    return ckpt['epoch'] + 1, ckpt['global_step'], {key: weights[key].clone() for key in keys}


if __name__ == '__main__':
    results = {}
    for name in ['base_42', 'gap_42']:
        folder, = Path('/kaggle/input').rglob(name)
        first, start, x = inspect(folder / 'best.ckpt')
        last, end, y = inspect(folder / 'last.ckpt')
        delta = {key: (x[key] - y[key]).norm().item() for key in x}
        results[name] = dict(first=first, last=last, start=start, end=end, delta=delta)
        print(name, results[name], flush=True)
        assert first == 1 and last == 3 and start == 900 and end == 2700
        assert all(v > 0 for v in delta.values())
    Path('/kaggle/working/verification.json').write_text(json.dumps(results, indent=2))
