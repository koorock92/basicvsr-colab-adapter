"""Fetch the two official BasicSR artifacts, recording verified local hashes."""
import argparse
import hashlib
from pathlib import Path

import gdown


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    weights=[('spynet_sintel_final-3d2a1287.pth','1VZz1cikwTRVX7zXoD247DB7n5Tj_LQpF'),
             ('BasicVSR_Vimeo90K_BIx4-2a29695a.pth','1ykIu1jv5wo95Kca2TjlieJFxeV4VVfHP')]
    for name,file_id in weights:
        path=root/name
        if not path.exists():
            temp=path.with_suffix('.download')
            if not gdown.download(id=file_id,output=str(temp),quiet=False):raise RuntimeError(name)
            checksum=hashlib.sha256(temp.read_bytes()).hexdigest()
            prefix=name.rsplit('-',1)[1].split('.')[0]
            if not checksum.startswith(prefix):raise RuntimeError(f'Official weight checksum mismatch: {name}: {checksum}')
            temp.replace(path)
        checksum=hashlib.sha256(path.read_bytes()).hexdigest()
        if not checksum.startswith(name.rsplit('-',1)[1].split('.')[0]):
            raise RuntimeError(f'Cached weight checksum mismatch: {name}')
        print('WEIGHT_READY',name,checksum,flush=True)


if __name__=='__main__':main()
