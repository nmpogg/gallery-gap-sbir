"""Warm a session once. Store padded RGB pixels, never encoder outputs."""
import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def cache(root, output, size=224, compressed=False):
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for mode in ('sketch', 'photo') for p in (root / mode).glob('*/*') if p.is_file())
    assert paths
    shape = (len(paths), size, size, 3)
    # On small disks keep the original compressed bytes and decode on demand.
    raw = not compressed and shutil.disk_usage(output).free > int(np.prod(shape)) + 1024**3
    print('Images:', len(paths), 'store padded RGB:', raw, flush=True)

    def read(path):
        if not raw:
            return path.read_bytes()
        with Image.open(path) as img:
            return np.asarray(ImageOps.pad(img.convert('RGB'), (size, size)))

    index = {}
    with ThreadPoolExecutor(24) as pool, (output / 'pixels.bin').open('wb') as f:
        for i in range(0, len(paths), 512):
            chunk = paths[i:i+512]
            for path, data in zip(chunk, pool.map(read, chunk)):
                offset = f.tell()
                length = f.write(data)
                index[path.relative_to(root).as_posix()] = (offset, length)
            if i % 8192 == 0:
                print('Cached', i, '/', len(paths), flush=True)
    (output / 'index.json').write_text(json.dumps(dict(raw=raw, size=size, index=index)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--pixel_cache', type=Path, required=True)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--compressed', action='store_true', help='Keep PNG/JPEG bytes for in-memory training')
    args = parser.parse_args()
    cache(args.root, args.pixel_cache, args.image_size, args.compressed)
