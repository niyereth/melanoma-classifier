"""Data preparation: download the official ISIC 2020 training JPEGs and build the image cache.

Each image is decoded once and written in three versions (see config.VARIANTS):
square 384 px (identical to Milestone C), aspect-preserving 384 px, and square 512 px.
A 256-bit difference hash of every image is saved for the duplicate screen.

Usage:  python -m src.data_prep
"""
import io
import multiprocessing
import os
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .config import DATA_DIR, EXPECTED_IMAGES, ISIC_IMAGES, ISIC_URL, RAW_DIR, VARIANTS

_SOURCE_ZIP = None


def curl_download(url, target, expected_bytes=None):
    """Download with resume; a complete file of the expected size is not fetched again."""
    target = Path(target)
    if target.is_file() and (expected_bytes is None or target.stat().st_size == expected_bytes):
        return target
    subprocess.run(['curl', '-L', '--fail', '--retry', '5', '--retry-delay', '10',
                    '-C', '-', '-o', str(target), url], check=True)
    if expected_bytes is not None and target.stat().st_size != expected_bytes:
        raise IOError(f'{target.name}: {target.stat().st_size:,} bytes, expected {expected_bytes:,}')
    return target


def _open_source(archive_path):
    """Give each worker process its own handle on the archive."""
    global _SOURCE_ZIP
    _SOURCE_ZIP = zipfile.ZipFile(archive_path)


def save_jpeg(image, target):
    temporary = target.with_suffix('.tmp')
    image.save(temporary, format='JPEG', quality=95)
    temporary.replace(target)  # an interrupted write never leaves a partial .jpg


def pad_to_square(image, size):
    """Resize the longer side to `size` and pad the shorter side with black."""
    scale = size / max(image.size)
    resized = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                           Image.BILINEAR)
    canvas = Image.new('RGB', (size, size))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return canvas


def resize_one(task):
    """Write the three cached versions of one image; finished images are skipped on a rerun."""
    image_name, member = task
    targets = {variant: DATA_DIR / variant / f'{image_name}.jpg' for variant in VARIANTS}
    if all(path.is_file() for path in targets.values()):
        return
    raw = _SOURCE_ZIP.read(member)
    # Same decode and resize as the Milestone C cache, so square_384 matches its inputs.
    with Image.open(io.BytesIO(raw)) as image:
        image.draft('RGB', (768, 768))
        rgb = image.convert('RGB')
    save_jpeg(rgb.resize((384, 384), Image.BILINEAR), targets['square_384'])
    save_jpeg(pad_to_square(rgb, 384), targets['pad_384'])
    with Image.open(io.BytesIO(raw)) as image:
        image.draft('RGB', (1024, 1024))
        rgb = image.convert('RGB')
    save_jpeg(rgb.resize((512, 512), Image.BILINEAR), targets['square_512'])


def difference_hash(image_name, hash_size=16):
    """Milestone C duplicate hash: a 256-bit gradient hash of the square 384 px image."""
    with Image.open(DATA_DIR / 'square_384' / f'{image_name}.jpg') as image:
        image.draft('L', (64, 64))
        small = image.convert('L').resize((hash_size + 1, hash_size), Image.BILINEAR)
    pixels = np.asarray(small, dtype=np.int16)
    return np.packbits(pixels[:, 1:] > pixels[:, :-1]).tobytes().hex()


def parallel_map(function, items, label, initializer=None, initargs=()):
    """Map over items with one process per CPU core, printing progress."""
    results, start = [], time.time()
    with ProcessPoolExecutor(max_workers=os.cpu_count(), initializer=initializer,
                             initargs=initargs,
                             mp_context=multiprocessing.get_context('fork')) as pool:
        for count, result in enumerate(pool.map(function, items, chunksize=32), 1):
            results.append(result)
            if count % 5000 == 0 or count == len(items):
                print(f'{label}: {count:,}/{len(items):,} '
                      f'({(time.time() - start) / 60:.1f} min)', flush=True)
    return results


def build_cache():
    """Download the ISIC files, write the three image versions and the hash table."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    archive = curl_download(ISIC_URL + ISIC_IMAGES[0], RAW_DIR / ISIC_IMAGES[0], ISIC_IMAGES[1])
    curl_download(ISIC_URL + 'ISIC_2020_Training_GroundTruth.csv', DATA_DIR / 'labels.csv')
    curl_download(ISIC_URL + 'ISIC_2020_Training_Duplicates.csv', DATA_DIR / 'duplicates.csv')

    with zipfile.ZipFile(archive) as source:
        members = {Path(name).stem: name for name in source.namelist()
                   if name.lower().endswith('.jpg')}
    names = pd.read_csv(DATA_DIR / 'labels.csv')['image_name'].tolist()
    assert len(names) == EXPECTED_IMAGES, f'Expected {EXPECTED_IMAGES} labels, found {len(names)}'
    missing = sorted(set(names) - set(members))
    if missing:
        raise FileNotFoundError(f'{len(missing)} labelled images are not in the archive')

    for variant in VARIANTS:
        (DATA_DIR / variant).mkdir(exist_ok=True)
    parallel_map(resize_one, [(name, members[name]) for name in names], 'Resizing',
                 _open_source, (str(archive),))
    hashes = parallel_map(difference_hash, names, 'Hashing')
    pd.DataFrame({'image_name': names, 'hash': hashes}).to_csv(DATA_DIR / 'image_hashes.csv',
                                                               index=False)
    print('Image cache ready in', DATA_DIR)


if __name__ == '__main__':
    build_cache()
