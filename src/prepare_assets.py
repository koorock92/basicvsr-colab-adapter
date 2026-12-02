"""Prepare upload parts locally; no changes to the original datasets."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def prepare(lr, vid4, output, part_mib=96):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    src = Path(lr)/'data.mdb'
    parts, full = [], hashlib.sha256()
    with src.open('rb') as reader:
        index = 0
        while True:
            block = reader.read(part_mib * 1024**2)
            if not block: break
            name = f'data.mdb.part{index:03d}'
            part = output/name
            checksum = hashlib.sha256(block).hexdigest()
            if not part.exists() or part.stat().st_size != len(block):
                part.write_bytes(block)
            full.update(block)
            parts.append({'name':name, 'size':len(block), 'sha256':checksum})
            print('PREPARED', name, len(block), checksum, flush=True)
            index += 1
    manifest = {'size':src.stat().st_size, 'sha256':full.hexdigest(), 'parts':parts}
    (output/'parts.json').write_text(json.dumps(manifest,indent=2))
    archive_path=output/'Vid4_BIx4.zip'
    with zipfile.ZipFile(archive_path,'w',compression=zipfile.ZIP_STORED) as archive:
        for split in ('GT','BIx4'):
            for seq in ('calendar','city','foliage','walk'):
                paths = sorted((Path(vid4)/split/seq).glob('*.png'))
                if not paths: raise ValueError(f'Empty Vid4 {split}/{seq}')
                for path in paths: archive.write(path,str(path.relative_to(vid4)))
    # The connector's downstream transport has a 100 MiB limit too.
    with archive_path.open('rb') as reader:
        index=0
        while True:
            block=reader.read(part_mib*1024**2)
            if not block:break
            (output/f'Vid4_BIx4.zip.part{index:03d}').write_bytes(block)
            index+=1
    (output/'vid4_parts.json').write_text(json.dumps({'parts':index,'sha256':hashlib.sha256(archive_path.read_bytes()).hexdigest()}))
    print('ASSETS_READY',json.dumps(manifest),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--lr',required=True); p.add_argument('--vid4',required=True); p.add_argument('--output',required=True)
    p.add_argument('--part-mib',type=int,default=96)
    a=p.parse_args(); prepare(a.lr,a.vid4,a.output,a.part_mib)
