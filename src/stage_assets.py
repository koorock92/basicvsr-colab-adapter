"""Stage full or chunked LR and Vid4 locally; verify original content hashes."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

from staging import digest


def asset_manifest():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/assets.json').read_text())


def stage(source, target, expected=None):
    source, target = Path(source), Path(target)
    if '/drive/' in str(target.resolve()).replace('\\','/'):
        raise ValueError('Asset target must be local /content, not Drive')
    target.mkdir(parents=True, exist_ok=True)
    if (source/'data.mdb').is_file():
        import time
        info=expected or asset_manifest()['lr']
        src=source/'data.mdb';data=target/'data.mdb'
        if src.stat().st_size!=info['size']:raise RuntimeError('LR source size mismatch')
        if not data.exists() or digest(data)!=info['sha256']:
            temp=target/'data.mdb.partial'
            offset=temp.stat().st_size if temp.exists() else 0
            if offset>info['size']:raise RuntimeError('Oversize partial LR')
            if shutil.disk_usage(target).free<info['size']-offset+15*2**30:
                raise RuntimeError('Insufficient disk space for local LR staging')
            copied=offset;last=0
            with src.open('rb') as reader,temp.open('ab') as writer:
                reader.seek(offset)
                while block:=reader.read(8*1024**2):
                    writer.write(block);copied+=len(block)
                    if time.monotonic()-last>=5:
                        print(f'LR_STAGING percent={100*copied/info["size"]:.1f} gib={copied/2**30:.2f}',flush=True)
                        last=time.monotonic()
            if digest(temp)!=info['sha256']:raise RuntimeError('LR SHA256 mismatch; inspect partial file before retry')
            temp.replace(data)
        for name in ('meta_info.txt','preparation.json','status.json','execution.json'):
            if (source/name).is_file():shutil.copyfile(source/name,target/name)
        (target/'verified.json').write_text(json.dumps(info,sort_keys=True))
        print('LR_READY',target,info['sha256'],flush=True)
        return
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
    (target/'verified.json').write_text(json.dumps({'size':info['size'],'sha256':info['sha256']},sort_keys=True))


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
    if (source/'GT').is_dir() and (source/'BIx4').is_dir():
        inventory=asset_manifest()['vid4']
        target.mkdir(parents=True,exist_ok=True)
        for relative,info in inventory.items():
            src=source/relative;dst=target/relative
            if src.stat().st_size!=info['size']:raise RuntimeError(f'Vid4 source size mismatch: {relative}')
            if not dst.exists() or digest(dst)!=info['sha256']:
                dst.parent.mkdir(parents=True,exist_ok=True)
                temporary=dst.with_suffix('.copying');shutil.copyfile(src,temporary)
                if digest(temporary)!=info['sha256']:raise RuntimeError(f'Vid4 SHA256 mismatch: {relative}')
                temporary.replace(dst)
        (target/'verified.json').write_text(json.dumps({'files':len(inventory),'sha256_verified':True}))
        print('VID4_READY',target,'verified_files',len(inventory),flush=True)
        return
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
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--lr-only',action='store_true')
    mode.add_argument('--vid4-only',action='store_true')
    a=p.parse_args()
    if not a.vid4_only: stage(a.source,a.target)
    if not a.lr_only: stage_vid4(a.vid4_source,a.vid4_target)
