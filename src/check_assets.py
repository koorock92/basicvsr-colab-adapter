"""CPU-only Drive inventory gate; fails before allocating training GPU time."""
import argparse
import json
from pathlib import Path


def check(root):
    root=Path(root)
    hr=root/'datasets/vimeo90k/vimeo90k_shards'
    lr=root/'datasets/vimeo90k/vimeo90k_train_LRx4.lmdb'
    vid=root/'datasets/Vid4'
    manifest=json.loads((hr/'manifest.json').read_text())
    assert len(manifest['train_shards'])==8
    assert sum(s['samples'] for s in manifest['train_shards'])==64612
    for shard in manifest['train_shards']:
        path=hr/shard['name']/'data.mdb'
        if path.stat().st_size != shard['data_bytes']:raise ValueError(f'HR size: {path}')
    from stage_assets import asset_manifest
    expected=asset_manifest()
    if (lr/'data.mdb').is_file():
        if (lr/'data.mdb').stat().st_size!=expected['lr']['size']:raise ValueError('LR data.mdb size mismatch')
    else:
        parts=json.loads((lr/'parts.json').read_text())
        for part in parts['parts']:
            if (lr/part['name']).stat().st_size!=part['size']:raise ValueError(f'LR part size: {part}')
    prep=json.loads((lr/'preparation.json').read_text())
    if prep['clips']!=64612 or prep['frames']!=452284 or prep['scale']!=4:
        raise ValueError('LR preparation metadata mismatch')
    if not prep['antialiasing'] or prep['kernel']!='BasicSR MATLAB-compatible bicubic':
        raise ValueError('Wrong LR degradation')
    if (vid/'GT').is_dir():
        for relative,info in expected['vid4'].items():
            if (vid/relative).stat().st_size!=info['size']:raise ValueError(f'Vid4 size mismatch: {relative}')
    else:
        vi=json.loads((vid/'vid4_parts.json').read_text())
        for i in range(vi['parts']):
            if not (vid/f'Vid4_BIx4.zip.part{i:03d}').is_file():raise ValueError('Missing Vid4 part')
    print('ASSET_INVENTORY_OK full 64612-clip HR; paired LR; Vid4',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/content/drive/MyDrive/train_ai')
    check(p.parse_args().root)
