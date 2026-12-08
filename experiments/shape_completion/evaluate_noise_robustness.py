"""Evaluate existing checkpoints under coordinate noise (no retraining)."""
import csv, json, zlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE, OUT
from evaluate_fscore import metrics

SEEDS = [17, 23, 41]
NOISE_SIGMAS = [0.0, 0.002, 0.005, 0.01]  # normalized by the unit bounding-sphere radius
CONDITIONS = [
    ('view', 256, 'view256'),
    ('view', 512, 'view512'),
    ('sparse', 256, 'sparse256'),
    ('sparse', 512, 'sparse512'),
    ('block', 0.10, 'block10'),
    ('block', 0.25, 'block25'),
    ('block', 0.40, 'block40'),
]

def main():
    rows = []
    for seed in SEEDS:
        manifest = json.loads((OUT / f'split_seed{seed}.json').read_text())
        byname = {p.name: p for p in FEATURE.glob('mesh_*.ply')}
        files = [byname[n] for n in manifest['test']]
        models, devices = {}, {}
        for name, cls in [('pointnet', PointNet), ('geotransformer', GeoTransformer)]:
            net = cls()
            checkpoint = OUT / f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            net.eval()
            devices[name] = 'mps' if name == 'pointnet' and torch.backends.mps.is_available() else 'cpu'
            models[name] = net.to(devices[name])
        for mode, severity, label in CONDITIONS:
            ds = MeshSet(files, False, seed, mode, severity)
            for sample_i, (x, y) in enumerate(DataLoader(ds, batch_size=1, shuffle=False)):
                x, y = x.float(), y.float()
                file_key = zlib.crc32(files[sample_i].name.encode())
                for sigma in NOISE_SIGMAS:
                    rng = np.random.default_rng(seed * 1000003 + file_key + int(sigma * 1e6))
                    noisy = x + torch.from_numpy(rng.normal(0, sigma, size=x.shape).astype(np.float32))
                    predictions = {}
                    for name, net in models.items():
                        predictions[name] = net(noisy.to(devices[name])).cpu()
                    gate = 'geotransformer' if noisy.shape[1] <= 256 else 'pointnet'
                    predictions['input'] = noisy
                    predictions['routed'] = predictions[gate]
                    for model_name, pred in predictions.items():
                        score = metrics(pred, y)
                        rows.append({'seed': seed, 'mesh': files[sample_i].name, 'condition': label,
                                     'noise_sigma': sigma, 'model': model_name, **score})
        print(f'completed seed {seed}', flush=True)
    detail = OUT / 'noise_robustness_per_mesh.csv'
    with detail.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary = []
    for condition in [c[2] for c in CONDITIONS]:
        for sigma in NOISE_SIGMAS:
            for model_name in ['input', 'pointnet', 'geotransformer', 'routed']:
                subset = [r for r in rows if r['condition'] == condition and r['noise_sigma'] == sigma and r['model'] == model_name]
                summary.append({'condition': condition, 'noise_sigma': sigma, 'model': model_name,
                                **{k + '_mean': float(np.mean([r[k] for r in subset])) for k in ['cd_l1', 'fscore_0.02', 'fscore_0.05']},
                                **{k + '_sd': float(np.std([r[k] for r in subset], ddof=1)) for k in ['cd_l1', 'fscore_0.02', 'fscore_0.05']}})
    with (OUT / 'noise_robustness_summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys()); writer.writeheader(); writer.writerows(summary)

if __name__ == '__main__':
    main()
