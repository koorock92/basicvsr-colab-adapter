"""Generate a notebook with an exact, already-published adapter revision."""
import argparse
import json
from pathlib import Path
import textwrap


def build(revision):
    cells=[]
    def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(True)})
    def code(s):cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                              'source':textwrap.dedent(s).strip().splitlines(True)})
    md('# BasicVSR BI×4 — staged Vimeo90K / T4 test\nPrepare data and dependencies before allocating GPU time. Initial tests use T4 only. Formal training is a separate explicit cell. All progress prints here.')
    code(f'''
    from pathlib import Path
    import subprocess, sys, json, shutil
    ADAPTER_COMMIT = {revision!r}
    ADAPTER = Path('/content/basicvsr-colab-adapter')
    if not ADAPTER.exists():
        subprocess.run(['git','clone','https://github.com/koorock92/basicvsr-colab-adapter.git',str(ADAPTER)],check=True)
    subprocess.run(['git','-C',str(ADAPTER),'fetch','origin',ADAPTER_COMMIT],check=True)
    subprocess.run(['git','-C',str(ADAPTER),'checkout',ADAPTER_COMMIT],check=True)
    actual=subprocess.check_output(['git','-C',str(ADAPTER),'rev-parse','HEAD'],text=True).strip()
    assert actual==ADAPTER_COMMIT
    print('PINNED_ADAPTER',actual)
    subprocess.run([sys.executable,'-m','pip','install','-r',str(ADAPTER/'requirements-colab.txt')],check=True)
    subprocess.run([sys.executable,str(ADAPTER/'src/bootstrap.py')],check=True)
    ''')
    code('''
    from google.colab import drive
    drive.mount('/content/drive')
    ROOT=Path('/content/drive/MyDrive/train_ai')
    subprocess.run([sys.executable,str(ADAPTER/'src/check_assets.py'),'--root',str(ROOT)],check=True)
    ''')
    md('## CPU preparation\nReconstruct local LR and Vid4, prepare HR cache and weights. This cell does not need a GPU. A runtime type change may remove /content; cached files are checked and reused when present.')
    code('''
    LR=Path('/content/basicvsr_cache/lr')
    VID4=Path('/content/basicvsr_cache/Vid4')
    SHARDS=ROOT/'datasets/vimeo90k/vimeo90k_shards'
    PROJECT=ROOT/'projects/BasicVSR'
    subprocess.run([sys.executable,str(ADAPTER/'src/stage_assets.py'),
      '--source',str(ROOT/'datasets/vimeo90k/vimeo90k_train_LRx4.lmdb'),'--target',str(LR),
      '--vid4-source',str(ROOT/'datasets/Vid4'),'--vid4-target',str(VID4)],check=True)
    sys.path.insert(0,str(ADAPTER/'src'))
    from staging import Stager
    from paired_data import shuffled_order
    manifest=json.loads((SHARDS/'manifest.json').read_text())
    order=shuffled_order(8,0,1)
    stager=Stager(SHARDS,'/content/basicvsr_cache/hr')
    try:
        for index in order[:2]: stager.get(manifest['train_shards'][index]['name'])
    finally: stager.close()
    print('CPU_DATA_PREPARATION_OK')
    ''')
    code('''
    # Official IDs from BasicSR scripts/download_pretrained_models.py.
    import requests, hashlib
    subprocess.run([sys.executable,'-m','pip','install','gdown==5.2.0'],check=True)
    import gdown
    PRETRAINED=PROJECT/'pretrained';PRETRAINED.mkdir(parents=True,exist_ok=True)
    weights=[('spynet_sintel_final-3d2a1287.pth','1VZz1cikwTRVX7zXoD247DB7n5Tj_LQpF'),
      ('BasicVSR_Vimeo90K_BIx4-2a29695a.pth','1ykIu1jv5wo95Kca2TjlieJFxeV4VVfHP')]
    for name,file_id in weights:
        destination=PRETRAINED/name
        if not destination.exists():
            temporary=destination.with_suffix('.download')
            assert gdown.download(id=file_id,output=str(temporary),quiet=False)
            temporary.replace(destination)
        print('WEIGHT',name,hashlib.sha256(destination.read_bytes()).hexdigest())
    print('PREPARATION_COMPLETE — select T4 only when ready for the following tests.')
    ''')
    md('## T4 test gate\nRun this only after preparation. Expected full patch 256 / 14 frames / effective batch 8. No automatic L4 selection, AMP, patch reduction or shortened sequences.')
    code('''
    import torch, platform
    assert torch.cuda.is_available(),'Connect a T4 runtime when ready.'
    GPU=torch.cuda.get_device_name(0)
    assert 'T4' in GPU,f'Test is restricted to T4, received {GPU}'
    print('GPU',GPU,'VRAM GiB',torch.cuda.get_device_properties(0).total_memory/2**30)
    print('Python',platform.python_version(),'torch',torch.__version__,'CUDA',torch.version.cuda)
    print('Disk free GiB',shutil.disk_usage('/content').free/2**30)
    # Verify real CUDA kernel support before model execution.
    x=torch.ones(8,8,device='cuda'); print('CUDA_KERNEL_OK',float((x@x).mean()))
    ''')
    code('''
    def run_visible(command):
        print('COMMAND',' '.join(map(str,command)),flush=True)
        process=subprocess.Popen(list(map(str,command)),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        try:
            for line in process.stdout: print(line,end='',flush=True)
        except KeyboardInterrupt:
            process.send_signal(__import__('signal').SIGINT)
            for line in process.stdout: print(line,end='',flush=True)
        result=process.wait()
        if result: raise RuntimeError(f'Process exited {result}; inspect visible output before continuing.')
    COMMON=[sys.executable,ADAPTER/'src/train.py','--config',ADAPTER/'configs/baseline.json',
      '--shards',SHARDS,'--lr',LR,'--cache','/content/basicvsr_cache/hr','--vid4',VID4,
      '--spynet',PRETRAINED/'spynet_sintel_final-3d2a1287.pth','--microbatch','1','--workers','2','--require-t4']
    TEST=PROJECT/'runs/t4_integration_test'
    run_visible(COMMON+['--output',TEST,'--stop-after','3']+(['--resume'] if (TEST/'checkpoints/last.pt').exists() else []))
    ''')
    code('''
    # Resume the same isolated test for two updates; do not change the LR schedule.
    run_visible(COMMON+['--output',TEST,'--stop-after','2','--resume'])
    state=torch.load(TEST/'checkpoints/last.pt',map_location='cpu',weights_only=False)
    print('RESUME_TEST_SAVED_UPDATE',state['update'],'CURSOR',state['cursor'])
    ''')
    code('''
    # Evaluate official weights with the exact same Vid4 input/metric pipeline.
    run_visible([sys.executable,ADAPTER/'src/evaluate.py','--checkpoint',
      PRETRAINED/'BasicVSR_Vimeo90K_BIx4-2a29695a.pth','--key','params','--vid4',VID4,
      '--output',TEST/'evaluation/official_vid4_params.json'])
    ''')
    md('## Formal run — separate from tests\nEnable only after data, training, resume and evaluation tests pass. This starts/continues the 300k schedule and runs at most 300 additional optimizer updates. Stop the runtime when finished to avoid idle GPU credit usage.')
    code('''
    START_FORMAL_RUN=False
    if START_FORMAL_RUN:
        FORMAL=PROJECT/'runs/basicvsr_vimeo90k_bix4'
        run_visible(COMMON+['--output',FORMAL,'--stop-after','300']+
          (['--resume'] if (FORMAL/'checkpoints/last.pt').exists() else []))
    else:
        print('Formal run not started. Review test output first.')
    ''')
    notebook={'cells':cells,'metadata':{'colab':{'name':'BasicVSR_Sharded_GPU_Training.ipynb'},
      'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
      'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
    for i,cell in enumerate(cells):cell['id']=f'basicvsr-{i:02d}'
    return notebook


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--revision',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(build(a.revision),ensure_ascii=False,indent=1),encoding='utf-8')
