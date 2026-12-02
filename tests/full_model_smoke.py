"""Local CPU-only official architecture forward/backward; no Colab credits."""
from pathlib import Path
import sys
import time
import argparse
import torch

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser()
p.add_argument('--basicsr-root',type=Path,default=root.parent/'tmp/basicvsr-colab-adapter-work/BasicSR')
sys.path.insert(0,str(p.parse_args().basicsr_root))
from basicsr.archs.basicvsr_arch import BasicVSR
from basicsr.losses.basic_loss import CharbonnierLoss

torch.set_num_threads(2)
torch.manual_seed(0)
started=time.monotonic()
model=BasicVSR(num_feat=64,num_block=30).cpu()
# Spatial sizes and 14-frame mirror sequence match training. Flow is frozen
# during the initial phase, so this checks the initial training graph too.
for param in model.spynet.parameters():param.requires_grad_(False)
seven=torch.rand(1,7,3,64,64)
lq=torch.cat((seven,seven.flip(1)),dim=1)
gt=torch.rand(1,14,3,256,256)
prediction=model(lq)
assert prediction.shape==gt.shape
loss=CharbonnierLoss()(prediction,gt)
assert torch.isfinite(loss)
loss.backward()
assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
assert all(p.grad is None for p in model.spynet.parameters())
print('FULL_MODEL_CPU_FORWARD_BACKWARD_OK',float(loss),time.monotonic()-started,flush=True)
