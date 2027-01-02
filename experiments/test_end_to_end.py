"""Exercise the baseline training step without downloading CLIP."""
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn

from experiments.cache_pixels import cache
from experiments.options import parser
from gallery_gap import gallery_gap_loss
from src.clip.model import VisionTransformer
from src.dataset_retrieval import Pixels, TrainDataset
from src.model import BaselineModel


class TinyClip(nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.visual = VisionTransformer(16, 8, 32, 1, 2, 16)
        self.logit_scale = nn.Parameter(torch.tensor(1.))

    def encode_text(self, tokens):
        return torch.randn(len(tokens), 16)


class EndToEndTest(unittest.TestCase):
    def test_save_after_fit(self):
        from experiments import train
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, 'argv', [
                'train.py', '--pixel_cache', tmp, '--ckpt_dir', tmp, '--exp_name', 'pair']), \
                patch.object(train, 'Pixels'), patch.object(train, 'TrainDataset'), \
                patch.object(train, 'ValDataset'), patch.object(train, 'DataLoader'), \
                patch.object(train, 'BaselineModel'), patch.object(train, 'TensorBoardLogger'), \
                patch.object(train.pl, 'Trainer') as trainer:
            train.BaselineModel.return_value.best_map = 0.
            train.main()
            run = trainer.return_value
            run.fit.assert_called_once()
            run.save_checkpoint.assert_called_once()
            self.assertEqual(Path(run.save_checkpoint.call_args.args[0]), Path(tmp)/'pair'/'last.ckpt')

    def test_step(self):
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for mode in ('sketch', 'photo'):
                for c in range(9):
                    folder = root / mode / str(c)
                    folder.mkdir(parents=True)
                    for i in range(8):
                        Image.new('RGB', (12, 14), (c * 25, i * 25, 150)).save(folder / f'{i}.png')
            cache(root, root/'cache', 16)
            opts = parser.parse_args(['--root', tmp, '--image_size', '16', '--pixel_cache', str(root/'cache'),
                                      '--gap_weight', '1', '--n_prompts', '1', '--triplet_weight', '0'])
            ds = TrainDataset(opts, Pixels(opts))
            batch = ds.collate_gap([ds[i] for i in range(0, 72, 8)])
            cache(root, root/'packed', 16, compressed=True)
            opts.pixel_cache = root/'packed'
            packed = Pixels(opts)
            torch.testing.assert_close(packed(ds.all_sketches_path[0]), batch[0][0])
            with patch('src.model.clip.load', return_value=(TinyClip(), None)):
                model = BaselineModel(opts, ds.seen_classes)
            model.log = lambda *a, **k: None
            raw = TrainDataset(opts).read(str(root / ds.all_sketches_path[0]))
            del ds
            torch.testing.assert_close(model(raw[None], 'sketch'), model(batch[0][:1], 'sketch'))
            sk, ph = batch[-2:]
            for block in ph.split(40):
                self.assertEqual(len(block[:8].unique(dim=0)), 8)
                self.assertEqual(len(block[8:, 8, 8, 0].unique()), 8)
                self.assertFalse((block[8:, 8, 8, 0] == block[0, 8, 8, 0]).any())
            z, p = model(sk, 'sketch'), model(ph, 'image')
            expected = torch.stack([gallery_gap_loss(s, x[:4], x[4:8], x[8:].reshape(8, 4, -1))
                                    for s, x in zip(z.split(4), p.split(40))]).mean()
            aux = model.gap_loss(sk, ph)
            torch.testing.assert_close(aux, expected)
            aux.backward()
            self.assertIsNone(model.img_prompt.grad)
            self.assertIsNotNone(model.sk_prompt.grad)
            opt = model.configure_optimizers()
            opt.zero_grad()
            loss = model.training_step(batch, 0)
            opts.gap_weight = 0
            base = model.training_step(batch[:4], 0)
            torch.testing.assert_close(loss, base + expected)
            params = [model.sk_prompt, model.img_prompt, model.sketch_visual.ln_post.weight,
                      model.clip.visual.ln_post.weight]
            before = [p.detach().clone() for p in params]
            loss.backward()
            opt.step()
            for p, old in zip(params, before):
                self.assertGreater((p - old).norm().item(), 0)


if __name__ == '__main__':
    unittest.main()
