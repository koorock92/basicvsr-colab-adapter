"""沿用 Colab 的 Python / PyTorch，只準備 BasicSR 原始碼和小型相依套件。"""

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys


BASICSR_COMMIT = "8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a"
SMALL_DEPENDENCIES = {
    "lmdb": "lmdb==3.0.0",
    "addict": "addict==2.4.0",
    "yapf": "yapf==0.43.0",
}


def run(command):
    subprocess.run(list(map(str, command)), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="/content/BasicSR")
    args = parser.parse_args()
    source = Path(args.source)

    # 不安裝 Python、PyTorch、torchvision 或整套 CUDA。
    missing = [
        package
        for module, package in SMALL_DEPENDENCIES.items()
        if importlib.util.find_spec(module) is None
    ]
    if missing:
        run([sys.executable, "-m", "pip", "install", *missing])

    if not source.exists():
        run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "https://github.com/XPixelGroup/BasicSR.git",
                source,
            ]
        )
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != BASICSR_COMMIT:
        run(["git", "-C", source, "fetch", "origin", BASICSR_COMMIT])
        run(["git", "-C", source, "checkout", BASICSR_COMMIT])

    # 新 torchvision 將同一個 grayscale 函式移到了 functional。
    degradation = source / "basicsr/data/degradations.py"
    degradation.write_text(
        degradation.read_text().replace(
            "torchvision.transforms.functional_tensor",
            "torchvision.transforms.functional",
        )
    )
    version = source / "basicsr/version.py"
    if not version.exists():
        version.write_text(
            "__version__ = '1.4.2'\nshort_version = '1.4.2'\n"
            "version_info = (1, 4, 2)\n__gitsha__ = '" + BASICSR_COMMIT + "'\n"
        )

    sys.path.insert(0, str(source))
    import torch
    import torchvision
    import numpy
    import basicsr
    from basicsr.archs.basicvsr_arch import BasicVSR
    from torch.utils.tensorboard import SummaryWriter

    report = {
        "python": sys.version,
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": numpy.__version__,
        "cuda": torch.version.cuda,
        "basicsr": basicsr.__version__,
        "basicsr_commit": BASICSR_COMMIT,
        "source": str(source),
    }
    temporary = Path("/content/tmp")
    temporary.mkdir(exist_ok=True)
    (temporary / "basicvsr_native_environment.json").write_text(
        json.dumps(report, indent=2)
    )
    print("NATIVE_ENVIRONMENT_READY " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
