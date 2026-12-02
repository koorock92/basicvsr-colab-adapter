"""Existing RRN HR LMDB keys + BasicSR bicubic LR keys; RGB, 14 frames.

Augmentation is keyed by occurrence, so prefetch/worker restarts do not change it.
"""
import hashlib
from io import BytesIO
from pathlib import Path
import random

import lmdb
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def open_lmdb(path):
    return lmdb.open(str(path), readonly=True, lock=False, readahead=False, meminit=False)


def clip_list(path):
    with open_lmdb(path) as env:
        with env.begin() as tx:
            value = tx.get(b'__lists__/sep_trainlist.txt')
            if value is None:
                raise ValueError(f'Missing training list: {path}')
            return value.decode('utf-8-sig').splitlines()


def shuffled_order(n, seed, epoch):
    result = list(range(n))
    random.Random(seed + epoch).shuffle(result)
    return result


class PairedShard(Dataset):
    def __init__(self, hr, lr, epoch, position, seed=0, offset=0, gt_size=256, flip=True):
        self.hr, self.lr = Path(hr), Path(lr)
        self.clips = clip_list(hr)
        self.order = shuffled_order(len(self.clips), seed + position * 100003, epoch)
        self.epoch, self.position, self.seed = epoch, position, seed
        self.offset, self.gt_size, self.flip = offset, gt_size, flip
        self.envs = None

    def __len__(self):
        return len(self.clips) - self.offset

    def __getstate__(self):
        return dict(self.__dict__, envs=None)

    def close(self):
        if self.envs:
            for env in self.envs:
                env.close()
            self.envs = None

    def __getitem__(self, index):
        index += self.offset
        clip = self.clips[self.order[index]]
        if self.envs is None:
            self.envs = (open_lmdb(self.hr), open_lmdb(self.lr))
        hr, lr = [], []
        with self.envs[0].begin() as ht, self.envs[1].begin() as lt:
            for frame in range(1, 8):
                hk = f'sequences/{clip}/im{frame}.png'.encode()
                lk = f'{clip}/im{frame}'.encode()
                h, l = ht.get(hk), lt.get(lk)
                if h is None or l is None:
                    raise KeyError(f'Missing pair: {clip}/im{frame}')
                hr.append(np.array(Image.open(BytesIO(h)).convert('RGB')))
                lr.append(np.array(Image.open(BytesIO(l)).convert('RGB')))
        for h, l in zip(hr, lr):
            if h.shape[:2] != (l.shape[0] * 4, l.shape[1] * 4):
                raise ValueError(f'Scale mismatch: {clip}, {h.shape}, {l.shape}')
        identity = f'{self.seed}/{self.epoch}/{self.position}/{index}'.encode()
        rng = random.Random(int.from_bytes(hashlib.sha256(identity).digest()[:8], 'big'))
        size = self.gt_size // 4
        height, width = lr[0].shape[:2]
        top, left = rng.randint(0, height-size), rng.randint(0, width-size)
        hr = [h[top*4:(top+size)*4, left*4:(left+size)*4] for h in hr]
        lr = [l[top:top+size, left:left+size] for l in lr]
        hf, vf, transpose = [rng.random() < .5 for _ in range(3)]
        def tensor(images):
            arrays = []
            for image in images:
                if hf: image = image[:, ::-1]
                if vf: image = image[::-1, :]
                if transpose: image = image.transpose(1, 0, 2)
                arrays.append(image)
            value = torch.from_numpy(np.stack(arrays).transpose(0, 3, 1, 2).copy()).float() / 255
            return torch.cat((value, value.flip(0)), 0) if self.flip else value
        return {'lq': tensor(lr), 'gt': tensor(hr), 'key': clip,
                'cursor': (self.epoch, self.position, index + 1)}
