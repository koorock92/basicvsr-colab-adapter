"""Export append-only run logs to CSV and a baseline comparison figure."""
import argparse
import csv
import json
from pathlib import Path


def export(run):
    run = Path(run)
    rows = [json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines() if line.strip()]
    train = [r for r in rows if 'loss' in r]
    validation = [r for r in rows if r.get('event') == 'validation']
    for name, records in [('train', train), ('validation', validation)]:
        fields = sorted({k for row in records for k, v in row.items() if not isinstance(v, (dict, list, tuple))})
        if fields:
            with (run/(name+'.csv')).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, records, key, title in [
        (axes[0, 0], train, 'loss', 'Training loss'),
        (axes[0, 1], train, 'seconds', 'Seconds / optimizer update'),
        (axes[1, 0], validation, 'psnr', 'Vid4 Y PSNR (dB)'),
        (axes[1, 1], validation, 'ssim', 'Vid4 Y SSIM')]:
        ax.plot([r['update'] for r in records], [r[key] for r in records], marker='.' if key in ('psnr', 'ssim') else None)
        ax.set(title=title, xlabel='Optimizer update')
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run/'training_curves.png', dpi=160)
    plt.close(fig)
    print('METRICS_EXPORTED', run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    export(parser.parse_args().run)
