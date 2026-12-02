"""Resumable local cache. Deletes only verified direct children of cache root."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import threading
import time


class Stager:
    def __init__(self, source, cache, reserve_gib=15):
        self.source, self.cache = Path(source).resolve(), Path(cache).resolve()
        if self.source == self.cache or self.source in self.cache.parents or self.cache in self.source.parents:
            raise ValueError('Source/cache must be separate directory trees')
        self.cache.mkdir(parents=True, exist_ok=True)
        self.reserve = int(reserve_gib * 2**30)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.futures, self.protected = {}, set()
        self.lock = threading.Lock()

    def path(self, name):
        path = (self.cache / name).resolve()
        if path.parent != self.cache or name.startswith('.'):
            raise ValueError(f'Unsafe cache name: {name}')
        return path

    def make_space(self, required):
        for candidate in sorted(self.cache.iterdir(), key=lambda p: p.stat().st_mtime):
            if shutil.disk_usage(self.cache).free >= required + self.reserve:
                return
            with self.lock:
                if candidate.name in self.protected or candidate.name in self.futures:
                    continue
                if candidate.is_dir() and (candidate / 'READY.json').is_file():
                    target = self.path(candidate.name)
                    print(f'CACHE_EVICT name={candidate.name}', flush=True)
                    shutil.rmtree(target)
        if shutil.disk_usage(self.cache).free < required + self.reserve:
            raise RuntimeError('Insufficient cache space after safe eviction')

    def _copy(self, name):
        source, target = self.source / name, self.path(name)
        if source.resolve().parent != self.source:
            raise ValueError(name)
        files = [p for p in source.rglob('*') if p.is_file() and p.name != 'lock.mdb']
        if not files:
            raise FileNotFoundError(source)
        expected = {str(p.relative_to(source)): p.stat().st_size for p in files}
        ready = target / 'READY.json'
        if ready.is_file() and json.loads(ready.read_text()) == expected and all(
                (target / key).is_file() and (target / key).stat().st_size == size for key, size in expected.items()):
            print(f'CACHE_HIT name={name}', flush=True)
            return target
        partial = self.cache / f'.{name}.copying'
        partial.mkdir(exist_ok=True)
        remaining = sum(max(0, size - ((partial/key).stat().st_size if (partial/key).exists() else 0))
                        for key, size in expected.items())
        self.make_space(remaining)
        for attempt in range(3):
            try:
                started, last, copied = time.monotonic(), 0, 0
                total = sum(expected.values())
                for src in files:
                    dst = partial / src.relative_to(source)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    size = src.stat().st_size
                    offset = dst.stat().st_size if dst.exists() else 0
                    if offset > size:
                        raise RuntimeError(f'Partial file larger than source: {dst}')
                    copied += offset
                    with src.open('rb') as reader, dst.open('ab') as writer:
                        reader.seek(offset)
                        while chunk := reader.read(8 * 1024**2):
                            writer.write(chunk)
                            copied += len(chunk)
                            now = time.monotonic()
                            if now - last >= 5:
                                print(f'STAGING name={name} percent={100*copied/max(total,1):.1f} gib={copied/2**30:.2f}/{total/2**30:.2f}', flush=True)
                                last = now
                if not all((partial/key).stat().st_size == size for key,size in expected.items()):
                    raise RuntimeError('Size verification failed')
                (partial/'READY.json').write_text(json.dumps(expected, sort_keys=True))
                if target.exists():
                    raise RuntimeError(f'Incomplete target requires inspection: {target}')
                partial.replace(target)
                print(f'CACHE_READY name={name} seconds={time.monotonic()-started:.1f}', flush=True)
                return target
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)

    def prefetch(self, name):
        if name not in self.futures:
            self.futures[name] = self.pool.submit(self._copy, name)

    def get(self, name):
        self.prefetch(name)
        result = self.futures[name].result()
        del self.futures[name]
        return result

    def close(self):
        self.pool.shutdown(wait=True)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            value.update(chunk)
    return value.hexdigest()


def save_checkpoint(path, payload):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    with temp.open('wb') as writer:
        torch.save(payload, writer)
        writer.flush()
        os.fsync(writer.fileno())
    checksum = digest(temp)
    if path.exists():
        os.replace(path, path.with_suffix('.previous.pt'))
    os.replace(temp, path)
    if digest(path) != checksum:
        raise RuntimeError(f'Checkpoint readback failed: {path}')
    print(f'CHECKPOINT update={payload["update"]} path={path} sha256={checksum}', flush=True)
