import os
import glob
import io
import json
from pathlib import Path
import torch
import numpy as np
from PIL import Image, ImageOps

from torch.utils.data import Dataset, default_collate
from torchvision import transforms

from src.splits import UNSEEN_CLASSES, GENERALIZED_CLASSES, CROSS_DATASET_CLASSES

def normal_transform(image_size: int = 224):
    dataset_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                            std=[0.26862954, 0.26130258, 0.27577711])
    ])
    return dataset_transforms

class Pixels:
    def __init__(self, opts):
        folder = Path(opts.pixel_cache)
        meta = json.loads((folder / 'index.json').read_text())
        self.raw = meta['raw']
        self.size = meta['size']
        assert self.size == opts.image_size
        path = folder / 'pixels.bin'
        self.data = (np.memmap(path, dtype='uint8', mode='c') if self.raw
                     else np.fromfile(path, dtype='uint8'))
        self.paths = {}
        self.index = meta['index']
        for path in self.index:
            mode, name, _ = path.split('/')
            self.paths.setdefault((mode, name), []).append(path)

    def __call__(self, path):
        offset, length = self.index[path]
        data = self.data[offset:offset+length]
        if self.raw:
            return torch.from_numpy(data.reshape(self.size, self.size, 3))
        with Image.open(io.BytesIO(data)) as img:
            return torch.from_numpy(np.array(ImageOps.pad(img.convert('RGB'), (self.size, self.size))))


class TrainDataset(Dataset):

    def __init__(self, opts, pixels=None):
        self.opts = opts
        self.pixels = pixels
        self.transform = normal_transform(opts.image_size)

        all_classes = ([c for mode, c in pixels.paths if mode == 'sketch'] if pixels
                       else os.listdir(os.path.join(self.opts.root, 'sketch')))
        unseen_classes = UNSEEN_CLASSES[self.opts.dataset]
        self.seen_classes = sorted(list(set(all_classes) - set(unseen_classes)))

        self.all_sketches_path = []
        self.sketches = {}
        self.all_photos_path = {}

        for cls in self.seen_classes:
            if pixels:
                sketch_paths = pixels.paths['sketch', cls]
                photo_paths = pixels.paths['photo', cls]
            else:
                sketch_paths = glob.glob(os.path.join(self.opts.root, 'sketch', cls, '*'))
                photo_paths = glob.glob(os.path.join(self.opts.root, 'photo', cls, '*'))

            self.sketches[cls] = sketch_paths
            self.all_sketches_path.extend(sketch_paths)
            self.all_photos_path[cls] = photo_paths

    def __len__(self):
        return len(self.all_sketches_path)

    def __getitem__(self, index):
        sk_path = self.all_sketches_path[index]                
        cls = Path(sk_path).parent.name

        neg_classes = self.seen_classes.copy()
        neg_classes.remove(cls)

        positives = self.all_photos_path[cls]
        pos_path = positives[np.random.randint(len(positives))]
        negatives = self.all_photos_path[neg_classes[np.random.randint(len(neg_classes))]]
        neg_path = negatives[np.random.randint(len(negatives))]

        neg = self.read(neg_path) if self.opts.triplet_weight else torch.empty(0)
        return self.read(sk_path), self.read(pos_path), neg, self.seen_classes.index(cls)

    def read(self, path):
        if self.pixels:
            return self.pixels(path)
        with Image.open(path) as img:
            return self.transform(ImageOps.pad(img.convert('RGB'), (self.opts.image_size,)*2))

    def collate_gap(self, samples):
        # A separate RNG keeps the baseline pairs identical when gap is enabled.
        if not hasattr(self, 'gap_rng'):
            self.gap_rng = np.random.default_rng(torch.initial_seed())
        rng = self.gap_rng
        sketches, photos = [], []
        for _ in range(self.opts.gap_episodes):
            target, *others = rng.choice(self.seen_classes, 9, replace=False)
            sketches.extend(rng.choice(self.sketches[target], 4, replace=False))
            # First four are references, next four are gallery positives.
            photos.extend(rng.choice(self.all_photos_path[target], 8, replace=False))
            for name in others:
                photos.extend(rng.choice(self.all_photos_path[name], 4, replace=False))
        return (*default_collate(samples), torch.stack(list(map(self.read, sketches))),
                torch.stack(list(map(self.read, photos))))


class ValDataset(Dataset):
   
    def __init__(self, opts, modality = 'photo', pixels=None):
        super().__init__()
        self.transform = normal_transform(opts.image_size)
        self.modality  = modality
        self.pixels = pixels
        self.opts = opts
        self.seed = 42

        if getattr(self.opts, "cross_dataset", False):
            self.unseen_classes = CROSS_DATASET_CLASSES[(self.opts.train_dataset, self.opts.dataset)]
        else:
            self.unseen_classes = UNSEEN_CLASSES[self.opts.dataset]

        if self.opts.split == 'gzs':
            self.generalized_classes = GENERALIZED_CLASSES[self.opts.dataset]
        else:
            self.generalized_classes = []

        self.val_classes = self.unseen_classes + self.generalized_classes
        if pixels:
            classes = self.val_classes if modality == 'photo' else self.unseen_classes
            self.paths = [p for c in classes for p in pixels.paths[modality, c]]
            return

        unseen_paths = []
        for cls in self.unseen_classes:
            if self.modality == 'photo':
                unseen_paths.extend(glob.glob(os.path.join(self.opts.root, 'photo', cls, '*')))
            else:
                unseen_paths.extend(glob.glob(os.path.join(self.opts.root, 'sketch', cls, '*')))

        self.paths = list(unseen_paths)

        if self.modality == 'photo':
            if self.opts.split == 'gzs':
                for cls in self.generalized_classes:
                    self.paths.extend(glob.glob(os.path.join(self.opts.root, 'photo', cls, '*')))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        filepath = self.paths[index]                
        if self.pixels:
            return self.pixels(filepath), self.val_classes.index(Path(filepath).parent.name)
        cls = filepath.split(os.path.sep)[-2]
        
        image = ImageOps.pad(Image.open(filepath).convert('RGB'),  size=(self.opts.image_size, self.opts.image_size))
        image_tensor = self.transform(image)

        return image_tensor, self.val_classes.index(cls)

