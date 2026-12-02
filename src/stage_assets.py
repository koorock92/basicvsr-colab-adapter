"""Reconstruct chunked LR into /content; verify each part and whole LMDB hash."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

from staging import digest


def stage(source, target):
    source, target = Path(source), Path(target)
    if '/drive/' in str(target.resolve()).replace('\\','/'):
        raise ValueError('Asset target must be local /content, not Drive')
    target.mkdir(parents=True, exist_ok=True)
    info = json.loads((source/'parts.json').read_text())
    data = target/'data.mdb'
    if not data.exists() or digest(data) != info['sha256']:
        temp = target/'data.mdb.partial'
        # Resume only complete verified part boundaries.
        verified, offset = [], 0
        if temp.exists():
            import hashlib
            with temp.open('rb') as reader:
                for part in info['parts']:
                    block = reader.read(part['size'])
                    if len(block) != part['size'] or hashlib.sha256(block).hexdigest() != part['sha256']: break
                    verified.append(part['name']); offset += part['size']
        if shutil.disk_usage(target).free < info['size'] - offset + 15*2**30:
            raise RuntimeError('Not enough disk space to reconstruct LR safely')
        with temp.open('r+b' if temp.exists() else 'w+b') as writer:
            writer.truncate(offset); writer.seek(offset)
            for part in info['parts']:
                if part['name'] in verified: continue
                src = source/part['name']
                if src.stat().st_size != part['size'] or digest(src) != part['sha256']:
                    raise RuntimeError(f'Upload integrity mismatch: {src}')
                with src.open('rb') as reader: shutil.copyfileobj(reader, writer, 8*1024**2)
                writer.flush()
                print('LR_STAGING',part['name'],flush=True)
        if temp.stat().st_size != info['size'] or digest(temp) != info['sha256']:
            raise RuntimeError('Reconstructed LR checksum mismatch')
        temp.replace(data)
    for name in ('meta_info.txt','preparation.json','status.json','execution.json'):
        if (source/name).is_file(): shutil.copyfile(source/name,target/name)
    print('LR_READY',target,info['sha256'],flush=True)


def extract_vid4(archive, target):
    target=Path(target).resolve(); target.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            resolved=(target/item.filename).resolve()
            if target not in resolved.parents: raise ValueError('Unsafe ZIP member')
        z.extractall(target)
    for split in ('GT','BIx4'):
        for seq in ('calendar','city','foliage','walk'):
            if not list((target/split/seq).glob('*.png')): raise ValueError('Incomplete Vid4')
    print('VID4_READY',target,flush=True)


def stage_vid4(source, target):
    source,target=Path(source),Path(target)
    info=json.loads((source/'vid4_parts.json').read_text())
    target.mkdir(parents=True,exist_ok=True)
    archive=target/'Vid4_BIx4.zip'
    if not archive.exists() or digest(archive)!=info['sha256']:
        with archive.open('wb') as writer:
            for index in range(info['parts']):
                with (source/f'Vid4_BIx4.zip.part{index:03d}').open('rb') as reader:
                    shutil.copyfileobj(reader,writer,8*1024**2)
        if digest(archive)!=info['sha256']:raise RuntimeError('Vid4 archive checksum mismatch')
    extract_vid4(archive,target)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True);p.add_argument('--target',required=True)
    p.add_argument('--vid4-source',required=True);p.add_argument('--vid4-target',required=True)
    a=p.parse_args();stage(a.source,a.target);stage_vid4(a.vid4_source,a.vid4_target)
