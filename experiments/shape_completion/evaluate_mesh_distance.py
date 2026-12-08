"""Evaluate point-to-reference-mesh fidelity and reference-surface coverage."""
import csv, json, zlib
from pathlib import Path
import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from torch.utils.data import DataLoader
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE, OUT

SEEDS = [17, 23, 41]
CONDITIONS = [
    ('view', 256, 'view256'), ('view', 512, 'view512'),
    ('sparse', 256, 'sparse256'), ('sparse', 512, 'sparse512'),
    ('block', .10, 'block10'), ('block', .25, 'block25'), ('block', .40, 'block40'),
]
N_SURFACE = 8192

def main():
    rows = []
    for seed in SEEDS:
        manifest = json.loads((OUT / f'split_seed{seed}.json').read_text())
        byname = {p.name: p for p in FEATURE.glob('mesh_*.ply')}
        files = [byname[n] for n in manifest['test']]
        nets, devices = {}, {}
        for name, cls in [('pointnet', PointNet), ('geotransformer', GeoTransformer)]:
            net = cls()
            net.load_state_dict(torch.load(OUT / f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt', map_location='cpu', weights_only=True))
            net.eval()
            devices[name] = 'mps' if name == 'pointnet' and torch.backends.mps.is_available() else 'cpu'
            nets[name] = net.to(devices[name])
        for mode, severity, label in CONDITIONS:
            ds = MeshSet(files, False, seed, mode, severity)
            loader = DataLoader(ds, batch_size=1, shuffle=False)
            for i, (x, _) in enumerate(loader):
                path = files[i]
                mesh = trimesh.load(path, process=False, force='mesh')
                center = ((mesh.bounds[0] + mesh.bounds[1]) / 2).astype(np.float32)
                radius = np.linalg.norm(np.asarray(mesh.vertices) - center, axis=1).max()
                np_state = np.random.get_state()
                np.random.seed(zlib.crc32(path.name.encode()))
                sampled, _ = trimesh.sample.sample_surface(mesh, N_SURFACE)
                np.random.set_state(np_state)
                sample_tree = cKDTree(sampled)
                preds = {'input': x[0].numpy()}
                with torch.no_grad():
                    for name, net in nets.items():
                        preds[name] = net(x.to(devices[name])).cpu().squeeze(0).numpy()
                route_name = 'geotransformer' if x.shape[1] <= 256 else 'pointnet'
                preds['routed'] = preds[route_name]
                for name, pts_norm in preds.items():
                    pts_raw = pts_norm * radius + center
                    _, distances, _ = trimesh.proximity.closest_point(mesh, pts_raw)
                    coverage = sample_tree.query(pts_raw, k=1)[0]
                    rows.append({'seed': seed, 'mesh': path.name, 'condition': label, 'model': name,
                                 'points_to_mesh_mean': float(np.mean(distances)),
                                 'points_to_mesh_p95': float(np.quantile(distances, .95)),
                                 'mesh_sample_to_points_mean': float(np.mean(coverage)),
                                 'mesh_sample_to_points_p95': float(np.quantile(coverage, .95)),
                                 'approx_symmetric_l1': float(np.mean(distances) + np.mean(coverage)),
                                 'mesh_sample_count': N_SURFACE})
            print(f'completed seed={seed} condition={label}', flush=True)
    with (OUT / 'mesh_distance_per_mesh.csv').open('w') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    summary=[]
    metrics=['points_to_mesh_mean','points_to_mesh_p95','mesh_sample_to_points_mean','mesh_sample_to_points_p95','approx_symmetric_l1']
    for cond in [c[2] for c in CONDITIONS]:
        for name in ['input','pointnet','geotransformer','routed']:
            part=[r for r in rows if r['condition']==cond and r['model']==name]
            summary.append({'condition':cond,'model':name,**{m+'_mean':float(np.mean([r[m] for r in part])) for m in metrics},
                            **{m+'_sd':float(np.std([r[m] for r in part],ddof=1)) for m in metrics}})
    with (OUT / 'mesh_distance_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

if __name__ == '__main__': main()
