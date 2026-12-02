"""Full-sequence Vid4; uint8 BGR -> BasicSR Y metrics, sequence-equal mean."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from performance_options import eager_evaluation


@torch.inference_mode()
def evaluate(model, root, device="cuda"):
    from basicsr.metrics import calculate_psnr, calculate_ssim
    from basicsr.utils import tensor2img

    was_training = model.training
    was_benchmarking = torch.backends.cudnn.benchmark
    # 所有分支使用相同 FP32 評估設定，不把推論精度變動混入品質比較。
    torch.backends.cudnn.benchmark = False
    model.eval()
    results = {}
    try:
        for seq in ["calendar", "city", "foliage", "walk"]:
            gt_paths = sorted((Path(root) / "GT" / seq).glob("*.png"))
            lr_paths = sorted((Path(root) / "BIx4" / seq).glob("*.png"))
            if not gt_paths or [p.name for p in gt_paths] != [p.name for p in lr_paths]:
                raise ValueError(f"Vid4 pairing mismatch: {seq}")
            inputs = []
            for p, gp in zip(lr_paths, gt_paths):
                lr = cv2.imread(str(p))
                gt = cv2.imread(str(gp))
                if gt.shape[:2] != (lr.shape[0] * 4, lr.shape[1] * 4):
                    raise ValueError(f"Vid4 scale mismatch: {p}")
                inputs.append(
                    torch.from_numpy(lr[:, :, ::-1].transpose(2, 0, 1).copy()).float()
                    / 255
                )
            x = torch.stack(inputs).unsqueeze(0).to(device)
            with eager_evaluation(model):
                output = model(x)[0].cpu()
            del x
            psnr, ssim = [], []
            for prediction, gp in zip(output, gt_paths):
                image = tensor2img(prediction)
                gt = cv2.imread(str(gp))
                psnr.append(
                    calculate_psnr(image, gt, crop_border=0, test_y_channel=True)
                )
                ssim.append(
                    calculate_ssim(image, gt, crop_border=0, test_y_channel=True)
                )
            results[seq] = {
                "psnr": float(np.mean(psnr)),
                "ssim": float(np.mean(ssim)),
                "frames": len(gt_paths),
            }
            print("VALIDATION_SEQUENCE", seq, results[seq], flush=True)
            del output
            if device == "cuda":
                torch.cuda.empty_cache()
    finally:
        model.train(was_training)
        torch.backends.cudnn.benchmark = was_benchmarking
    return {
        "sequences": results,
        "psnr": float(np.mean([v["psnr"] for v in results.values()])),
        "ssim": float(np.mean([v["ssim"] for v in results.values()])),
        "crop_border": 0,
        "test_y_channel": True,
        "temporal_chunking": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--vid4", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--key", default="params")
    a = p.parse_args()
    from basicsr.archs.basicvsr_arch import BasicVSR

    model = BasicVSR(num_feat=64, num_block=30).cuda()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state[a.key], strict=True)
    result = evaluate(model, a.vid4)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
