import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger

from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from torch.utils.data import DataLoader

from experiments.options import parser
from src.model import BaselineModel
from src.dataset_retrieval import TrainDataset, ValDataset, Pixels
from src.utils import CustomProgressBar


class TrainingCheck(pl.Callback):
    def on_train_start(self, trainer, model):
        self.params = [model.sketch_visual.ln_post.weight, model.clip.visual.ln_post.weight,
                       model.sk_prompt, model.img_prompt]
        self.initial = [p.detach().clone() for p in self.params]

    def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
        if batch_idx in (0, 9) or (batch_idx + 1) % 100 == 0:
            changes = [(p.detach() - init).norm().item() for p, init in zip(self.params, self.initial)]
            print(model.opts.exp_name, 'step', trainer.global_step,
                  'delta [sk_ln, ph_ln, sk_prompt, ph_prompt]', changes, flush=True)


def main():
    opts = parser.parse_args()

    pl.seed_everything(opts.seed, workers=True)

    if opts.gap_weight and (opts.gap_episodes < 1 or opts.gap_tau <= 0 or opts.gap_temp <= 0):
        parser.error('Gap requires positive episodes and temperatures')
    pixels = Pixels(opts) if opts.pixel_cache else None
    train_ds = TrainDataset(opts, pixels)
    val_sk_ds = ValDataset(opts, modality='sketch', pixels=pixels)
    val_ph_ds = ValDataset(opts, modality='photo', pixels=pixels)
    print(opts.exp_name, 'train, queries, gallery:', len(train_ds), len(val_sk_ds), len(val_ph_ds), flush=True)

    seen_class_names = train_ds.seen_classes

    train_loader = DataLoader(
        dataset = train_ds,
        batch_size = opts.batch_size,
        shuffle = True,
        collate_fn = train_ds.collate_gap if opts.gap_weight else None,
        generator = torch.Generator().manual_seed(opts.seed),
        persistent_workers = pixels is not None and opts.num_workers > 0,
        num_workers = opts.num_workers
    )

    val_sk_loader = DataLoader(
        dataset = val_sk_ds,
        batch_size = opts.test_batch_size,
        shuffle = False,
        num_workers = opts.num_workers
    )
    val_ph_loader = DataLoader(
        dataset = val_ph_ds,
        batch_size = opts.test_batch_size,
        shuffle = False,
        num_workers = opts.num_workers
    )

    model = BaselineModel(opts, seen_class_names=seen_class_names)

    logger = TensorBoardLogger(save_dir=opts.log_dir)

    checkpoint_cb = ModelCheckpoint(
        dirpath   = os.path.join(opts.ckpt_dir, opts.exp_name),
        filename  = 'best',
        monitor   = 'mAP',
        mode      = 'max',
        save_top_k = 1,
        save_last = not opts.pixel_cache,
    )
    early_stop_cb = EarlyStopping(
        monitor='mAP',
        patience=5,
        mode='max',
        verbose=False,
    )
    prog_bar = CustomProgressBar()

    callbacks = [early_stop_cb] if opts.metrics_only else [checkpoint_cb, early_stop_cb]
    if opts.pixel_cache:
        callbacks.append(TrainingCheck())
    else:
        callbacks.append(prog_bar)

    trainer = pl.Trainer(
        min_epochs = 1,
        max_epochs = opts.max_epochs,
        benchmark = False,
        deterministic=True,
        logger = logger,
        accelerator = 'gpu',
        devices = opts.gpus,
        precision = opts.precision,
        callbacks = callbacks,
        enable_progress_bar = not opts.pixel_cache,
        enable_checkpointing = not opts.metrics_only,
        check_val_every_n_epoch = opts.val_every,
        val_check_interval = opts.val_interval,
        num_sanity_val_steps = opts.sanity_steps
    )

    if opts.ckpt_path:
        print(f"\n[INFO] Resuming training from: {opts.ckpt_path}\n")

    trainer.fit(
        model = model,
        train_dataloaders = train_loader,
        val_dataloaders = [val_sk_loader, val_ph_loader],
        ckpt_path = opts.ckpt_path
    )

    if opts.pixel_cache and not opts.metrics_only:
        # Some Lightning versions update last.ckpt only when the monitored score improves.
        trainer.save_checkpoint(os.path.join(checkpoint_cb.dirpath, 'last.ckpt'))

    print(f'\nTraining done. Best mAP: {model.best_map:.3f}')
    if not opts.metrics_only:
        print(f'  Best checkpoint: {checkpoint_cb.best_model_path}')

if __name__ == '__main__':
    main()
