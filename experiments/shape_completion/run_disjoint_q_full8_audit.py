"""Standalone reproducible audit: 8-model disjoint-target sensitivity (CD-L1, F(0.02), F(0.05)).

Evaluates all eight primary/control models across 3 seeds (17, 23, 41) and 7 non-identity
partial-observation protocols on one matched evaluation batch per seed against:
  1. Standard 1,024-point target Q_std (drawn from the same 4,096-point S as X; ~25% overlap).
  2. Strictly disjoint 1,024-point target Q_disj (independently area-sampled from continuous mesh,
     seed = (crc32(filename) + 99991) % (2^32 - 1); 0% overlap with S and X).
  3. Strictly disjoint 2,048-point target Q_2048 (independently area-sampled from continuous mesh,
     seed = (crc32(filename) + 199999) % (2^32 - 1); 0% overlap with S and X).

Checkpoints required (per seed in {17, 23, 41}):
  - benchmark_v3_zbuf_pointnet_seed{seed}_ep20.pt
  - benchmark_v3_zbuf_geotransformer_seed{seed}_ep20.pt
  - reviewer_controls/pointnet_var_seed{seed}.pt
  - reviewer_controls/pcnlite_512_seed{seed}.pt
  - reviewer_controls/pcnlite_var_seed{seed}.pt
  - reviewer_controls/ablation_fps_anchors_seed{seed}.pt

Output:
  - reviewer_controls/p1_disjoint_q_full8_fscore.csv (168 rows = 3 seeds x 7 conditions x 8 models)
  - reviewer_controls/p1_disjoint_q_full8_metadata.json (runtime environment & dependency versions)

Usage:
  /opt/anaconda3/bin/python3 run_disjoint_q_full8_audit.py
"""
import csv
import json
import platform
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import trimesh

EXP = Path(__file__).resolve().parent
CTRL = EXP / 'reviewer_controls'
sys.path.insert(0, str(EXP))

import benchmark as bm
from run_retrain_controls import PCNLite, get_split_files
from run_ablation_controls import AblatedGeoTransformer

SEEDS = [17, 23, 41]
DISJOINT_SEED_OFFSET_1024 = 99991
DISJOINT_SEED_OFFSET_2048 = 199999

CONDS = [
    ('view1_256', 'view', 256),
    ('sparse256', 'sparse', 256),
    ('view1_512', 'view', 512),
    ('sparse512', 'sparse', 512),
    ('block10', 'block', 0.10),
    ('block25', 'block', 0.25),
    ('block40', 'block', 0.40),
]

MODEL_ORDER = ['input', 'pn512', 'pcn512', 'gt_idx', 'gt_fps', 'routed', 'pcnvar', 'pnvar']


@torch.no_grad()
def metrics_batch(pred: torch.Tensor, target: torch.Tensor):
    """Compute per-sample symmetric CD-L1, F(0.02), and F(0.05)."""
    dist = torch.cdist(pred, target)
    d_pred_to_gt = dist.min(dim=2).values
    d_gt_to_pred = dist.min(dim=1).values
    cd_l1 = (d_pred_to_gt.mean(dim=1) + d_gt_to_pred.mean(dim=1)).cpu().numpy()

    def fscore(tau: float):
        prec = (d_pred_to_gt < tau).float().mean(dim=1)
        rec = (d_gt_to_pred < tau).float().mean(dim=1)
        denom = prec + rec
        f = torch.where(denom > 0.0, 2.0 * prec * rec / torch.clamp(denom, min=1e-12), torch.zeros_like(denom))
        return f.cpu().numpy()

    return cd_l1, fscore(0.02), fscore(0.05)


def load_ckpt(model: torch.nn.Module, path: Path) -> torch.nn.Module:
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    elif isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    model.load_state_dict(sd)
    model.eval()
    return model


def sample_mesh_independent(path: Path, n: int, seed_offset: int) -> np.ndarray:
    """Area-weighted surface sampling from continuous mesh with an independent RNG offset."""
    mesh = trimesh.load(path, process=False, force='mesh')
    seed = (zlib.crc32(path.name.encode()) + seed_offset) % (2**32 - 1)
    state = np.random.get_state()
    np.random.seed(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    np.random.set_state(state)
    pts = np.asarray(pts, dtype=np.float32)
    center = (mesh.bounds[0] + mesh.bounds[1]).astype(np.float32) / 2.0
    radius = np.linalg.norm(np.asarray(mesh.vertices) - center, axis=1).max()
    return ((pts - center) / (radius + 1e-8)).astype(np.float32)


def main():
    CTRL.mkdir(parents=True, exist_ok=True)
    rows = []

    for seed in SEEDS:
        sp = get_split_files(seed)
        test_files = [Path(p) for p in (sp['test'] if isinstance(sp, dict) else sp[2])]

        pn512 = load_ckpt(bm.PointNet(), EXP / f'benchmark_v3_zbuf_pointnet_seed{seed}_ep20.pt')
        pnvar = load_ckpt(bm.PointNet(), CTRL / f'pointnet_var_seed{seed}.pt')
        pcn512 = load_ckpt(PCNLite(), CTRL / f'pcnlite_512_seed{seed}.pt')
        pcnvar = load_ckpt(PCNLite(), CTRL / f'pcnlite_var_seed{seed}.pt')
        gt_idx = load_ckpt(bm.GeoTransformer(), EXP / f'benchmark_v3_zbuf_geotransformer_seed{seed}_ep20.pt')
        gt_fps = load_ckpt(AblatedGeoTransformer(variant='fps_anchors'), CTRL / f'ablation_fps_anchors_seed{seed}.pt')

        S_list = [bm.sample_mesh(p, 4096, zlib.crc32(p.name.encode())) for p in test_files]
        Q_disj_t = torch.from_numpy(
            np.stack([sample_mesh_independent(p, 1024, DISJOINT_SEED_OFFSET_1024) for p in test_files])
        )
        Q_2048_t = torch.from_numpy(
            np.stack([sample_mesh_independent(p, 2048, DISJOINT_SEED_OFFSET_2048) for p in test_files])
        )

        for cname, mode, sev in CONDS:
            xs, qs_std = [], []
            for idx_f, y in enumerate(S_list):
                rng = np.random.default_rng(seed * 1000003 + idx_f)
                n_in = int(sev) if mode in ('sparse', 'view') else 512
                x = bm.make_partial(y, mode, sev, rng, n_in)
                q_std = y[rng.choice(len(y), 1024, replace=False)]
                xs.append(x)
                qs_std.append(q_std)
            X_t = torch.from_numpy(np.stack(xs))
            Q_std_t = torch.from_numpy(np.stack(qs_std))

            with torch.no_grad():
                preds = {
                    'input': X_t,
                    'pn512': pn512(X_t),
                    'pcn512': pcn512(X_t),
                    'gt_idx': gt_idx(X_t),
                    'gt_fps': gt_fps(X_t),
                    'pnvar': pnvar(X_t),
                    'pcnvar': pcnvar(X_t),
                }
                preds['routed'] = preds['gt_idx'] if cname in ('view1_256', 'sparse256') else preds['pn512']

                for mname in MODEL_ORDER:
                    pred = preds[mname]
                    cd_std, f02_std, f05_std = metrics_batch(pred, Q_std_t)
                    cd_disj, f02_disj, f05_disj = metrics_batch(pred, Q_disj_t)
                    cd_2048, f02_2048, f05_2048 = metrics_batch(pred, Q_2048_t)
                    rows.append({
                        'seed': seed,
                        'condition': cname,
                        'model': mname,
                        'cd_std_1024': float(cd_std.mean()),
                        'cd_disj_1024': float(cd_disj.mean()),
                        'cd_disj_2048': float(cd_2048.mean()),
                        'f02_std_1024': float(f02_std.mean()),
                        'f02_disj_1024': float(f02_disj.mean()),
                        'f05_std_1024': float(f05_std.mean()),
                        'f05_disj_1024': float(f05_disj.mean()),
                    })

    out_csv = CTRL / 'p1_disjoint_q_full8_fscore.csv'
    with out_csv.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    meta = {
        'script': Path(__file__).name,
        'seeds': SEEDS,
        'disjoint_seed_offset_1024': DISJOINT_SEED_OFFSET_1024,
        'disjoint_seed_offset_2048': DISJOINT_SEED_OFFSET_2048,
        'output_csv': str(out_csv),
        'python_version': platform.python_version(),
        'platform': platform.platform(),
        'torch_version': torch.__version__,
        'numpy_version': np.__version__,
        'trimesh_version': trimesh.__version__,
    }
    with (CTRL / 'p1_disjoint_q_full8_metadata.json').open('w') as f:
        json.dump(meta, f, indent=2)

    print(f'Saved {len(rows)} rows to {out_csv}')
    for m in MODEL_ORDER:
        sub = [r for r in rows if r['model'] == m]
        print(
            f"{m:7s} | std1024={np.mean([r['cd_std_1024'] for r in sub]):.4f} "
            f"| disj1024={np.mean([r['cd_disj_1024'] for r in sub]):.4f} "
            f"| disj2048={np.mean([r['cd_disj_2048'] for r in sub]):.4f} "
            f"| F02_std={np.mean([r['f02_std_1024'] for r in sub]):.4f} "
            f"| F02_disj={np.mean([r['f02_disj_1024'] for r in sub]):.4f} "
            f"| F05_std={np.mean([r['f05_std_1024'] for r in sub]):.4f} "
            f"| F05_disj={np.mean([r['f05_disj_1024'] for r in sub]):.4f}"
        )


if __name__ == '__main__':
    main()
