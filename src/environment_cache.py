"""Restore or build a tested Linux environment at fixed /content paths.

Run with Colab's host Python. Archive Python itself, the venv, and the pinned
editable BasicSR checkout; no account credentials, data, or notebooks are packed.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path('/content')
ENV=ROOT/'tmp/basicvsr_env'
PYTHONS=ROOT/'tmp/python'
SOURCE=ROOT/'BasicSR'
PYTHON=ENV/'bin/python'


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as reader:
        while block:=reader.read(8*1024**2):value.update(block)
    return value.hexdigest()


def run(command):
    print('ENV_COMMAND',' '.join(map(str,command)),flush=True)
    subprocess.run(list(map(str,command)),check=True)


def identity(adapter):
    return {'schema':1,'machine':platform.machine(),'libc':platform.libc_ver(),
            'requirements':digest(adapter/'requirements-linux-py310.txt'),
            'bootstrap':digest(adapter/'src/bootstrap.py')}


def verify():
    # Older verified archives predate TensorBoard logging. Repair only this
    # tiny dependency, retaining the existing torch/BasicSR environment cache.
    six_ok=subprocess.check_output([str(PYTHON),'-c',
        "import importlib.util; s=importlib.util.find_spec('six'); print(bool(s) and __import__('six').__version__=='1.17.0')"],text=True).strip()
    if six_ok!='True': run([PYTHON,'-m','pip','install','six==1.17.0'])
    run([PYTHON,'-m','pip','check'])
    run([PYTHON,'-c',"from torch.utils.tensorboard import SummaryWriter; print('TENSORBOARD_IMPORT_OK')"])
    run([PYTHON,'-c',"import sys,torch,torchvision,numpy,basicsr; from basicsr.archs.basicvsr_arch import BasicVSR; assert sys.version_info[:2]==(3,10); assert torch.__version__=='1.13.1+cu117'; print('ENVIRONMENT_VERIFIED',sys.version,torch.__version__,torchvision.__version__,numpy.__version__,basicsr.__version__)"])


def restore(archive):
    allowed=[ENV,PYTHONS,SOURCE]
    with tarfile.open(archive,'r:gz') as packed:
        for member in packed.getmembers():
            target=ROOT/member.name
            absolute=Path(os.path.abspath(target))
            if not any(absolute==p or p in absolute.parents for p in allowed):
                raise ValueError(f'Unsafe environment member: {member.name}')
            if member.issym() or member.islnk():
                link=Path(member.linkname)
                resolved=Path(os.path.abspath(link if link.is_absolute() else target.parent/link))
                if not any(resolved==p or p in resolved.parents for p in allowed):
                    raise ValueError(f'Unsafe environment link: {member.name}')
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f'Unsupported archive member: {member.name}')
        # Validated names and symlinks; fixed absolute paths are intentional.
        packed.extractall(ROOT,filter='fully_trusted')


def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True)
    a=p.parse_args();adapter=Path(__file__).resolve().parents[1]
    cache=Path(a.cache);cache.mkdir(parents=True,exist_ok=True)
    spec=identity(adapter)
    # JSON roundtrip normalizes libc tuples before comparison.
    spec=json.loads(json.dumps(spec))
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    meta=cache/f'linux-py310-{key}.json';remote=cache/f'linux-py310-{key}.tar.gz'
    local=ROOT/f'tmp/linux-py310-{key}.tar.gz';local.parent.mkdir(parents=True,exist_ok=True)
    marker=ENV/'CACHE_ID.json'
    if PYTHON.exists() and marker.exists() and meta.exists() and remote.exists() and json.loads(marker.read_text())==spec:
        verify();print('ENV_LOCAL_CACHE_HIT',key,flush=True);return
    if meta.exists() and remote.exists():
        metadata=json.loads(meta.read_text())
        if metadata['identity']!=spec:raise RuntimeError('Environment cache identity mismatch')
        print('ENV_DRIVE_CACHE_RESTORE',remote,flush=True)
        shutil.copyfile(remote,local)
        if digest(local)!=metadata['sha256']:raise RuntimeError('Environment archive SHA256 mismatch')
        restore(local);verify()
        marker.write_text(json.dumps(spec,sort_keys=True))
        print('ENV_DRIVE_CACHE_READY',key,flush=True);return
    print('ENV_BUILD_FIRST_TIME',key,flush=True)
    os.environ['UV_PYTHON_INSTALL_DIR']=str(PYTHONS)
    if not PYTHON.exists():
        run([sys.executable,'-m','pip','install','uv==0.13.12'])
        run([sys.executable,'-m','uv','venv','--seed','--managed-python','--python','3.10.19',ENV])
    run([PYTHON,'-m','pip','install','-r',adapter/'requirements-linux-py310.txt'])
    run([PYTHON,adapter/'src/bootstrap.py'])
    verify()
    base=Path(subprocess.check_output([str(PYTHON),'-c','import sys; print(sys.base_prefix)'],text=True).strip())
    if PYTHONS not in base.parents:
        raise RuntimeError(f'Python is not self-contained under {PYTHONS}: {base}')
    freeze=subprocess.check_output([str(PYTHON),'-m','pip','freeze'],text=True)
    marker.write_text(json.dumps(spec,sort_keys=True))
    print('ENV_PACKING',local,flush=True);started=time.monotonic()
    with tarfile.open(local,'w:gz',compresslevel=1) as archive:
        for path in (ENV,PYTHONS,SOURCE):archive.add(path,arcname=str(path.relative_to(ROOT)))
    checksum=digest(local)
    temporary=remote.with_suffix('.uploading');shutil.copyfile(local,temporary)
    if digest(temporary)!=checksum:raise RuntimeError('Environment Drive readback SHA256 mismatch')
    temporary.replace(remote)
    metadata={'identity':spec,'sha256':checksum,'bytes':remote.stat().st_size,'pip_freeze':freeze}
    tmp=meta.with_suffix('.tmp');tmp.write_text(json.dumps(metadata,indent=2));tmp.replace(meta)
    print('ENV_DRIVE_CACHE_SAVED',remote,'seconds',time.monotonic()-started,flush=True)


if __name__=='__main__':main()
