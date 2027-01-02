"""Single-GPU PyTorch loop with the same BaselineModel loss and optimizer."""
import faulthandler
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from experiments.options import parser
from src.dataset_retrieval import TrainDataset, ValDataset, Pixels
from src.eval import compute_retrieval_metrics_batched, get_metric_config
from src.model import BaselineModel


@torch.no_grad()
def evaluate(opts, model, pixels):
    model.eval()
    inputs = {}
    for mode in ['sketch', 'photo']:
        dataset = ValDataset(opts, mode, pixels)
        loader = DataLoader(dataset, batch_size=opts.test_batch_size)
        features, labels = [], []
        for x, y in loader:
            with torch.autocast('cuda', enabled=opts.precision == '16-mixed'):
                features.append(model(x.cuda(), mode))
            labels.append(y)
        inputs[mode] = torch.cat(features), torch.cat(labels)
    sk, sy = inputs['sketch']
    ph, py = inputs['photo']
    result = compute_retrieval_metrics_batched(sk, ph, sy, py, return_per_query=True,
                                               **get_metric_config(opts.dataset))
    return dict(ap=result['ap'], target=sy, precision=result['precision'])


def train(opts):
    def report(*values):
        print(opts.exp_name, *values, flush=True)

    faulthandler.dump_traceback_later(180, repeat=True)
    torch.set_num_threads(1)
    torch.manual_seed(opts.seed)
    np.random.seed(opts.seed)
    folder = Path(opts.ckpt_dir) / opts.exp_name
    folder.mkdir(parents=True, exist_ok=True)
    report('Loading pixels')
    pixels = Pixels(opts)
    ds = TrainDataset(opts, pixels)
    loader = DataLoader(ds, batch_size=opts.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(opts.seed),
                        collate_fn=ds.collate_gap if opts.gap_weight else None,
                        num_workers=opts.num_workers, persistent_workers=opts.num_workers > 0)
    report('Loading CLIP', len(ds), 'sketches')
    model = BaselineModel(opts, ds.seen_classes).cuda()
    opt = model.configure_optimizers()
    amp = opts.precision == '16-mixed'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    params = [model.sketch_visual.ln_post.weight, model.clip.visual.ln_post.weight,
              model.sk_prompt, model.img_prompt]
    initial = [p.detach().clone() for p in params]
    for epoch in range(1, opts.max_epochs + 1):
        model.train()
        report('epoch', epoch, 'starting')
        total = torch.zeros(2, device='cuda')
        for step, batch in enumerate(loader, 1):
            batch = [x.cuda() for x in batch]
            if step == 1:
                report('first batch', batch[3][:8].tolist())
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', enabled=amp):
                loss, gap = model.compute_loss(batch)
            if step == 1:
                report('forward', loss.item())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total[0] += loss.detach()
            if gap is not None:
                total[1] += gap.detach()
            if step in (1, 10) or step % 100 == 0:
                faulthandler.cancel_dump_traceback_later()
                faulthandler.dump_traceback_later(180, repeat=True)
                changes = [(p.detach()-q).norm().item() for p, q in zip(params, initial)]
                report('step', step, 'loss/gap', (total/step).tolist(), 'delta [sk, ph, sk_p, ph_p]', changes)
        assert all((p.detach()-q).norm().item() > 0 for p, q in zip(params, initial))
        result = evaluate(opts, model, pixels)
        result.update(loss=total.cpu()/len(loader), delta=changes)
        torch.save(result, folder / f'metrics_{epoch}.pt')
        report('epoch', epoch, 'mAP', result['ap'].mean().item(), 'P', result['precision'].item())
    if not opts.metrics_only:
        torch.save({'state_dict': model.state_dict()}, folder / 'last.pt')
    faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    train(parser.parse_args())
