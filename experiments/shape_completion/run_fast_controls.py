"""Batch 1 reviewer-control experiments (evaluation-only on existing 3-seed checkpoints):
- Exp 2A: Equal-cardinality 768-point output control & supervised-only 768-slot diagnostic
- Exp 3:  Input point-order permutation stability (5 random permutations x 7 conditions x 3 seeds)
- Exp 4:  Continuous input-cardinality sweep (128..768) on view & sparse
- Exp 5:  Unified-CPU inference latency, parameter count, and analytical FLOPs
"""
import csv, json, time, statistics
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
import sys

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE
from evaluate_fscore import metrics

OUT_DIR = EXP / 'reviewer_controls'
OUT_DIR.mkdir(exist_ok=True)
SEEDS = [17, 23, 41]
CONDITIONS = [
    ('view', 256, 'view1_256'),
    ('view', 512, 'view1_512'),
    ('sparse', 256, 'sparse256'),
    ('sparse', 512, 'sparse512'),
    ('block', 0.10, 'block10'),
    ('block', 0.25, 'block25'),
    ('block', 0.40, 'block40'),
]


def load_models(seed):
    models = {}
    for name, cls in [('pointnet', PointNet), ('geotransformer', GeoTransformer)]:
        m = cls()
        cp = EXP / f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
        m.load_state_dict(torch.load(cp, map_location='cpu', weights_only=True))
        m.eval()
        models[name] = m
    return models


def get_test_files(seed):
    manifest = json.loads((EXP / f'split_seed{seed}.json').read_text())
    byname = {p.name: p for p in FEATURE.glob('mesh_*.ply')}
    return [byname[n] for n in manifest['test']]


def run_exp2a_equal_cardinality():
    print('=== Running Exp 2A: Equal-cardinality 768-point & supervised-only 768-slot control ===', flush=True)
    rows = []
    for seed in SEEDS:
        models = load_models(seed)
        files = get_test_files(seed)
        for mode, sev, label in [('view', 256, 'view1_256'), ('sparse', 256, 'sparse256')]:
            ds = MeshSet(files, False, seed, mode, sev)
            loader = DataLoader(ds, batch_size=1, shuffle=False)
            acc = {k: [] for k in ['pn_1024', 'pn_rand768', 'pn_sup768', 'gt_768']}
            rng = np.random.default_rng(seed * 997 + (1 if mode == 'view' else 2))
            with torch.no_grad():
                for x, y in loader:
                    p_pn = models['pointnet'](x)          # (1, 1024, 3) = [256 obs, 512 sup, 256 unsup]
                    p_gt = models['geotransformer'](x)    # (1, 768, 3)
                    idx = rng.choice(1024, 768, replace=False)
                    p_pn_rand = p_pn[:, idx, :]
                    p_pn_sup = p_pn[:, :768, :]           # 256 obs + 512 supervised slots only!
                    for k, pred in [('pn_1024', p_pn), ('pn_rand768', p_pn_rand), ('pn_sup768', p_pn_sup), ('gt_768', p_gt)]:
                        acc[k].append(metrics(pred, y))
            for k, vals in acc.items():
                rows.append({
                    'seed': seed, 'condition': label, 'variant': k,
                    'cd_l1': float(np.mean([v['cd_l1'] for v in vals])),
                    'f02': float(np.mean([v['fscore_0.02'] for v in vals])),
                    'f05': float(np.mean([v['fscore_0.05'] for v in vals])),
                })
    with (OUT_DIR / 'exp2a_equal_cardinality.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for label in ['view1_256', 'sparse256']:
        print(f'  [{label}]', end='')
        for k in ['pn_1024', 'pn_rand768', 'pn_sup768', 'gt_768']:
            vals = [r['cd_l1'] for r in rows if r['condition'] == label and r['variant'] == k]
            print(f'  {k}={statistics.mean(vals):.4f}±{statistics.stdev(vals):.4f}', end='')
        print(flush=True)


def run_exp3_permutation():
    print('\n=== Running Exp 3: Input point-order permutation stability (5 permutations) ===', flush=True)
    rows = []
    N_PERM = 5
    for seed in SEEDS:
        models = load_models(seed)
        files = get_test_files(seed)
        for mode, sev, label in CONDITIONS:
            ds = MeshSet(files, False, seed, mode, sev)
            loader = DataLoader(ds, batch_size=1, shuffle=False)
            orig_gt, orig_pn = [], []
            perm_gt = [[] for _ in range(N_PERM)]
            perm_pn = [[] for _ in range(N_PERM)]
            rng = np.random.default_rng(seed * 131 + hash(label) % 10000)
            with torch.no_grad():
                for x, y in loader:
                    orig_gt.append(metrics(models['geotransformer'](x), y)['cd_l1'])
                    orig_pn.append(metrics(models['pointnet'](x), y)['cd_l1'])
                    n = x.shape[1]
                    for p_idx in range(N_PERM):
                        perm = torch.from_numpy(rng.permutation(n))
                        xp = x[:, perm, :]
                        perm_gt[p_idx].append(metrics(models['geotransformer'](xp), y)['cd_l1'])
                        perm_pn[p_idx].append(metrics(models['pointnet'](xp), y)['cd_l1'])
            gt_means = [float(np.mean(v)) for v in perm_gt]
            pn_means = [float(np.mean(v)) for v in perm_pn]
            rows.append({
                'seed': seed, 'condition': label,
                'gt_orig': float(np.mean(orig_gt)),
                'gt_perm_mean': float(np.mean(gt_means)),
                'gt_perm_sd': float(np.std(gt_means, ddof=1)),
                'gt_max_abs_diff': float(max(abs(m - np.mean(orig_gt)) for m in gt_means)),
                'pn_orig': float(np.mean(orig_pn)),
                'pn_perm_mean': float(np.mean(pn_means)),
                'pn_max_abs_diff': float(max(abs(m - np.mean(orig_pn)) for m in pn_means)),
            })
    with (OUT_DIR / 'exp3_permutation_stability.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for _, _, label in CONDITIONS:
        sub = [r for r in rows if r['condition'] == label]
        print(f"  {label:10s} | GT orig={np.mean([r['gt_orig'] for r in sub]):.4f}, perm={np.mean([r['gt_perm_mean'] for r in sub]):.4f} (perm_sd={np.mean([r['gt_perm_sd'] for r in sub]):.5f}, max_diff={np.max([r['gt_max_abs_diff'] for r in sub]):.5f}) | PN max_diff={np.max([r['pn_max_abs_diff'] for r in sub]):.6f}", flush=True)


def run_exp4_continuous_sweep():
    print('\n=== Running Exp 4: Continuous input-cardinality sweep (128..768) ===', flush=True)
    Ns = [128, 192, 256, 320, 384, 448, 512, 640, 768]
    rows = []
    for seed in SEEDS:
        models = load_models(seed)
        files = get_test_files(seed)
        for mode in ['view', 'sparse']:
            for n in Ns:
                ds = MeshSet(files, False, seed, mode, n)
                loader = DataLoader(ds, batch_size=1, shuffle=False)
                pn_v, gt_v, inp_v = [], [], []
                with torch.no_grad():
                    for x, y in loader:
                        inp_v.append(metrics(x, y)['cd_l1'])
                        pn_v.append(metrics(models['pointnet'](x), y)['cd_l1'])
                        gt_v.append(metrics(models['geotransformer'](x), y)['cd_l1'])
                rows.append({
                    'seed': seed, 'mode': mode, 'n_input': n,
                    'input': float(np.mean(inp_v)),
                    'pointnet': float(np.mean(pn_v)),
                    'geotransformer': float(np.mean(gt_v)),
                })
    with (OUT_DIR / 'exp4_cardinality_sweep_orig.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    for mode in ['view', 'sparse']:
        print(f'  [{mode}]')
        for n in Ns:
            sub = [r for r in rows if r['mode'] == mode and r['n_input'] == n]
            pn_m = np.mean([r['pointnet'] for r in sub])
            gt_m = np.mean([r['geotransformer'] for r in sub])
            win = 'GT' if gt_m < pn_m else 'PN'
            print(f'    n={n:3d}: PN={pn_m:.4f}, GT={gt_m:.4f}, delta(PN-GT)={pn_m-gt_m:+.4f} -> {win}', flush=True)


def run_exp5_efficiency():
    print('\n=== Running Exp 5: Unified-CPU inference latency, params & FLOPs ===', flush=True)
    pn = PointNet().eval()
    gt = GeoTransformer().eval()
    pn_params = sum(p.numel() for p in pn.parameters())
    gt_params = sum(p.numel() for p in gt.parameters())

    def pn_macs(n):
        # Conv1d(3->64->128->256->512) over n points + FC(1024->1024->2048->3072)
        enc = n * (3*64 + 64*128 + 128*256 + 256*512)
        dec = 1024*1024 + 1024*2048 + 2048*3072
        return enc + dec

    def gt_macs(n, k=16, K=128, d=192, ff=384):
        # cdist(128, n) + local MLP(6->96->192 over 128*16) + 3 encoder layers + query_proj + cross-attn + dec(192->192->15 over 128)
        cdist = K * n * 3
        local = K * k * (6*96 + 96*192)
        mha = 4 * K * d * d + 2 * K * K * d
        ffn = 2 * K * d * ff
        enc = 3 * (mha + ffn)
        cross = K * d * d + mha
        dec = K * (d * d + d * 15)
        return cdist + local + enc + cross + dec

    rows = []
    for n in [256, 512]:
        x = torch.randn(1, n, 3)
        for name, model, params, macs in [
            ('PointNet', pn, pn_params, pn_macs(n)),
            ('GeoTransformer', gt, gt_params, gt_macs(n)),
        ]:
            with torch.no_grad():
                for _ in range(15):
                    _ = model(x)
                times = []
                for _ in range(100):
                    t0 = time.perf_counter()
                    _ = model(x)
                    times.append((time.perf_counter() - t0) * 1000.0)
            row = {
                'model': name, 'n_input': n, 'params': params,
                'macs_M': macs / 1e6, 'flops_M': 2 * macs / 1e6,
                'cpu_ms_mean': float(np.mean(times)), 'cpu_ms_sd': float(np.std(times, ddof=1)),
            }
            rows.append(row)
            print(f"  {name:15s} n={n}: params={params/1e6:.2f}M, FLOPs={row['flops_M']:.1f}M, CPU={row['cpu_ms_mean']:.2f}±{row['cpu_ms_sd']:.2f} ms", flush=True)
    with (OUT_DIR / 'exp5_efficiency_cpu.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    run_exp2a_equal_cardinality()
    run_exp3_permutation()
    run_exp4_continuous_sweep()
    run_exp5_efficiency()
    print('\nBatch 1 completed!', flush=True)
