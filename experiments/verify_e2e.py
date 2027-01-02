"""Check saved encoder changes against the original seed-42 CLIP initialization."""
import json
from pathlib import Path
import torch
from experiments.options import parser
from src.model import BaselineModel


def inspect(path, initial):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    weights = ckpt['state_dict']
    opt = ckpt['optimizer_states'][0]
    params = opt['param_groups'][0]['params']
    prompt_steps = [int(opt['state'][p]['step']) for p in params]
    delta = {key: (weights[key] - value).norm().item() for key, value in initial.items()}
    return dict(epoch=ckpt['epoch']+1, step=ckpt['global_step'], prompt_steps=prompt_steps, delta=delta)


if __name__ == '__main__':
    results = {}
    torch.manual_seed(42)
    model = BaselineModel(parser.parse_args(['--n_prompts','1']), ['dummy'])
    keys = ['sketch_visual.ln_post.weight', 'clip.visual.ln_post.weight', 'sk_prompt', 'img_prompt']
    initial = {key: model.state_dict()[key].clone() for key in keys}
    del model
    for name in ['base_42', 'gap_42']:
        folder, = Path('/kaggle/input').rglob(name)
        for path in folder.glob('*.ckpt'):
            result = inspect(path, initial)
            results[name + '/' + path.name] = result
            print(name, path.name, result, flush=True)
            assert min(result['prompt_steps']) > 0 and all(v > 0 for v in result['delta'].values())
    assert len(results) >= 4
    Path('/kaggle/working/verification.json').write_text(json.dumps(results, indent=2))
