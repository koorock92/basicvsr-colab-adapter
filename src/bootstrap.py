"""Install the pinned official BasicSR source; record the actual Colab environment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

COMMIT = '8d56e3a045f9fb3e1d8872f92ee4a4f07f886b0a'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/content/BasicSR')
    a = p.parse_args()
    root = Path(a.root)
    if not root.exists():
        subprocess.run(['git', 'clone', 'https://github.com/XPixelGroup/BasicSR.git', str(root)], check=True)
    actual = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != COMMIT:
        subprocess.run(['git', '-C', str(root), 'checkout', COMMIT], check=True)
    # torchvision removed functional_tensor. This compatibility change only
    # redirects the same grayscale function; it does not modify BasicVSR.
    path = root / 'basicsr/data/degradations.py'
    original = path.read_text()
    path.write_text(original.replace('torchvision.transforms.functional_tensor', 'torchvision.transforms.functional'))
    # Python 3.13 no longer lets exec() populate optimized function locals.
    # BasicSR's legacy setup.py reads __version__ from locals() after exec.
    setup=root/'setup.py'
    content=setup.read_text()
    content=content.replace("exec(compile(f.read(), version_file, 'exec'))\n    return locals()['__version__']",
        "namespace = {}\n        exec(compile(f.read(), version_file, 'exec'), namespace)\n    return namespace['__version__']")
    setup.write_text(content)
    requirements=root/'requirements.txt'
    replacements={'tb-nightly':'tensorboard','opencv-python':'opencv-python-headless'}
    requirements.write_text('\n'.join(replacements.get(line,line) for line in requirements.read_text().splitlines())+'\n')
    subprocess.run([sys.executable, '-m', 'pip', 'install', '--no-deps', '--no-build-isolation', '-e', str(root)], check=True)
    subprocess.run([sys.executable, '-c', 'from basicsr.archs.basicvsr_arch import BasicVSR; print("BASICSR_IMPORT_OK")'], check=True)
    print(json.dumps({'basicsr_commit': COMMIT, 'python': sys.version,
                      'compatibility_patch': ['torchvision grayscale import', 'Python 3.13 setup version namespace',
                                              'stable tensorboard and headless OpenCV package metadata']}, indent=2))


if __name__ == '__main__':
    main()
