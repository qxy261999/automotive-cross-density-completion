"""Run decisive P0/P1 reviewer audits:
1. Strictly disjoint Q_disj (1024 pts, 0% overlap with S/X) & Q_2048 (2048 pts) sensitivity check (3 seeds, 7 conds).
2. PCN-Lite supervised-slot slicing (sup-only 768) across 3 seeds.
3. Complete Table 4 efficiency: PCN-Lite FLOPs (256/512) + unified CPU latency (mean, median, IQR) including FPS GeoTransformer.
4. Paired vehicle-cluster Bootstrap 95% CIs (B=10,000) for PointNet-Var vs Routed (512), FPS vs Index GeoTransformer, and all 7 conditions of Routed vs Unselected.
"""
import csv, json, sys, time, zlib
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
CONDS = [
    ('view1_256', 'view', 256),
    ('sparse256', 'sparse', 256),
    ('view1_512', 'view', 512),
    ('sparse512', 'sparse', 512),
    ('block10', 'block', 0.10),
    ('block25', 'block', 0.25),
    ('block40', 'block', 0.40),
]

@torch.no_grad()
def cd_l1_batch(p, q):
    d = torch.cdist(p, q)
    return (d.min(2).values.mean(1) + d.min(1).values.mean(1)).cpu().numpy()

def load_ckpt(model, path):
    sd = torch.load(path, map_location='cpu', weights_only=False)
    if isinstance(sd, dict) and 'model' in sd:
        sd = sd['model']
    elif isinstance(sd, dict) and 'state_dict' in sd:
        sd = sd['state_dict']
    model.load_state_dict(sd)
    model.eval()
    return model

def sample_mesh_independent(path, n, seed_offset):
    mesh = trimesh.load(path, process=False, force='mesh')
    seed = (zlib.crc32(path.name.encode()) + seed_offset) % (2**32 - 1)
    state = np.random.get_state(); np.random.seed(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    np.random.set_state(state)
    pts = np.asarray(pts, dtype=np.float32)
    center = (mesh.bounds[0] + mesh.bounds[1]).astype(np.float32) / 2.0
    radius = np.linalg.norm(np.asarray(mesh.vertices) - center, axis=1).max()
    return ((pts - center) / (radius + 1e-8)).astype(np.float32)

# ---------------------------------------------------------------------------
# 1. PCN-Lite FLOPs + Unified CPU Latency (Mean, Median, IQR) including FPS
# ---------------------------------------------------------------------------
print('=== 1. UNIFIED CPU LATENCY & FLOPS ===')
def pcn_flops(n):
    # Encoder Conv1d: 3->64->128->256->512 over n points (2*cin*cout*n MACs->FLOPs)
    enc = 2 * n * (3*64 + 64*128 + 128*256 + 256*512)
    # Coarse MLP: 1024->512->768
    coarse = 2 * (1024*512 + 512*768)
    # Folding MLP: 1029->256->128->3 over 1024 folded points
    fold = 2 * 1024 * (1029*256 + 256*128 + 128*3)
    return (enc + coarse + fold) / 1e6

print(f'PCN-Lite FLOPs (M): n=256 -> {pcn_flops(256):.1f}M | n=512 -> {pcn_flops(512):.1f}M')

torch.set_num_threads(4)
models_bench = {
    'PointNet': bm.PointNet().eval(),
    'PCN-Lite': PCNLite().eval(),
    'GeoTransformer (idx)': bm.GeoTransformer().eval(),
    'GeoTransformer (FPS)': AblatedGeoTransformer(variant='fps_anchors').eval(),
}
eff_rows = []
for name, m in models_bench.items():
    for n in [256, 512]:
        x = torch.randn(1, n, 3)
        with torch.no_grad():
            for _ in range(10): _ = m(x)
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                _ = m(x)
                times.append((time.perf_counter() - t0) * 1000.0)
        arr = np.array(times)
        q25, q50, q75 = np.percentile(arr, [25, 50, 75])
        print(f'  {name:22s} n={n}: mean={arr.mean():.2f}ms, median={q50:.2f}ms, IQR={q75-q25:.2f}ms')
        eff_rows.append({'model': name, 'n': n, 'mean_ms': arr.mean(), 'median_ms': q50, 'iqr_ms': q75-q25})

with (CTRL / 'p1_efficiency_unified_cpu.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=eff_rows[0].keys()); w.writeheader(); w.writerows(eff_rows)

# ---------------------------------------------------------------------------
# 2. PCN-Lite sup-only 768 + Disjoint Q_1024 & Q_2048 + Per-vehicle scores for Bootstrap
# ---------------------------------------------------------------------------
print('\n=== 2. PCN-LITE SUP-ONLY 768 & DISJOINT-Q SENSITIVITY & PER-VEHICLE CI ===')
disj_rows = []
pcn_sup_rows = []
# per_veh[(model, cond)][veh_name] -> list of cd_l1 across seeds
per_veh = {}
def add_pv(m, c, vname, val):
    per_veh.setdefault((m, c), {}).setdefault(vname, []).append(float(val))

for seed in SEEDS:
    sp = get_split_files(seed)
    test_files = [Path(p) for p in (sp['test'] if isinstance(sp, dict) else sp[2])]
    pn512 = load_ckpt(bm.PointNet(), EXP / f'benchmark_v3_zbuf_pointnet_seed{seed}_ep20.pt')
    pnvar = load_ckpt(bm.PointNet(), CTRL / f'pointnet_var_seed{seed}.pt')
    pcn512 = load_ckpt(PCNLite(), CTRL / f'pcnlite_512_seed{seed}.pt')
    gt_idx = load_ckpt(bm.GeoTransformer(), EXP / f'benchmark_v3_zbuf_geotransformer_seed{seed}_ep20.pt')
    gt_fps = load_ckpt(AblatedGeoTransformer(variant='fps_anchors'), CTRL / f'ablation_fps_anchors_seed{seed}.pt')

    # Pre-sample S (4096), independent Q_disj (1024), independent Q_2048 (2048)
    S_list = [bm.sample_mesh(p, 4096, zlib.crc32(p.name.encode())) for p in test_files]
    Q_disj_list = [sample_mesh_independent(p, 1024, 99991) for p in test_files]
    Q_2048_list = [sample_mesh_independent(p, 2048, 199999) for p in test_files]
    Q_disj_t = torch.from_numpy(np.stack(Q_disj_list))
    Q_2048_t = torch.from_numpy(np.stack(Q_2048_list))

    for cname, mode, sev in CONDS:
        xs, qs_std = [], []
        for idx_f, y in enumerate(S_list):
            rng = np.random.default_rng(seed * 1000003 + idx_f)
            n_in = int(sev) if mode in ('sparse', 'view') else 512
            x = bm.make_partial(y, mode, sev, rng, n_in)
            q_std = y[rng.choice(len(y), 1024, replace=False)]
            xs.append(x); qs_std.append(q_std)
        X_t = torch.from_numpy(np.stack(xs))
        Q_std_t = torch.from_numpy(np.stack(qs_std))

        with torch.no_grad():
            p_pn512 = pn512(X_t)
            p_pnvar = pnvar(X_t)
            p_gtidx = gt_idx(X_t)
            p_gtfps = gt_fps(X_t)
            p_routed = p_gtidx if cname in ('view1_256', 'sparse256') else p_pn512

            # Standard Q per-vehicle for Bootstrap
            for mname, pred in [('input', X_t), ('pn512', p_pn512), ('pnvar', p_pnvar),
                                ('gt_idx', p_gtidx), ('gt_fps', p_gtfps), ('routed', p_routed)]:
                cds_std = cd_l1_batch(pred, Q_std_t)
                cds_disj = cd_l1_batch(pred, Q_disj_t)
                cds_2048 = cd_l1_batch(pred, Q_2048_t)
                for fpath, v in zip(test_files, cds_std):
                    add_pv(mname, cname, fpath.name, v)
                disj_rows.append({
                    'seed': seed, 'condition': cname, 'model': mname,
                    'cd_std_1024': float(cds_std.mean()),
                    'cd_disj_1024': float(cds_disj.mean()),
                    'cd_disj_2048': float(cds_2048.mean()),
                })

            # PCN-Lite sup-only 768 at n=256
            if cname in ('view1_256', 'sparse256'):
                p_pcn_full = pcn512(X_t) # [B, 1024, 3]: first 256 are X, next 512 are supervised slots 1..512, last 256 are unsupervised
                p_pcn_sup768 = p_pcn_full[:, :768, :]
                cd_full = float(cd_l1_batch(p_pcn_full, Q_std_t).mean())
                cd_sup = float(cd_l1_batch(p_pcn_sup768, Q_std_t).mean())
                pcn_sup_rows.append({'seed': seed, 'condition': cname, 'pcn_full_1024': cd_full, 'pcn_sup768': cd_sup})

with (CTRL / 'p0_disjoint_q_sensitivity.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=disj_rows[0].keys()); w.writeheader(); w.writerows(disj_rows)
with (CTRL / 'p1_pcnlite_suponly768.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=pcn_sup_rows[0].keys()); w.writeheader(); w.writerows(pcn_sup_rows)

print('--- PCN-Lite sup-only 768 (3-seed mean ± SD) ---')
for c in ['view1_256', 'sparse256']:
    f_vs = [r['pcn_full_1024'] for r in pcn_sup_rows if r['condition']==c]
    s_vs = [r['pcn_sup768'] for r in pcn_sup_rows if r['condition']==c]
    print(f'  {c}: Full 1024 = {np.mean(f_vs):.4f} ± {np.std(f_vs, ddof=1):.4f}  ->  sup-only 768 = {np.mean(s_vs):.4f} ± {np.std(s_vs, ddof=1):.4f}')

print('\n--- Disjoint Q_1024 & Q_2048 7-cond mean (3-seed mean) ---')
for m in ['input', 'pn512', 'gt_idx', 'gt_fps', 'routed', 'pnvar']:
    s_m = np.mean([r['cd_std_1024'] for r in disj_rows if r['model']==m])
    d_m = np.mean([r['cd_disj_1024'] for r in disj_rows if r['model']==m])
    d2_m = np.mean([r['cd_disj_2048'] for r in disj_rows if r['model']==m])
    v256_d = np.mean([r['cd_disj_1024'] for r in disj_rows if r['model']==m and r['condition']=='view1_256'])
    p40_d = np.mean([r['cd_disj_1024'] for r in disj_rows if r['model']==m and r['condition']=='block40'])
    print(f'  {m:8s}: std1024={s_m:.4f} | disj1024={d_m:.4f} (V256={v256_d:.4f}, P40={p40_d:.4f}) | disj2048={d2_m:.4f}')

# ---------------------------------------------------------------------------
# 3. Paired Vehicle-Cluster Bootstrap 95% CIs (B = 10,000)
# ---------------------------------------------------------------------------
print('\n=== 3. PAIRED VEHICLE-CLUSTER BOOTSTRAP 95% CIs (B=10,000) ===')
rng_b = np.random.default_rng(2025)
B_BOOT = 10000
all_vehs = sorted(per_veh[('routed', 'view1_256')].keys())
G = len(all_vehs)
print(f'Unique vehicles G = {G}')
idx_boot = rng_b.integers(0, G, size=(B_BOOT, G))

def boot_pair(m_a, m_b, cname=None):
    if cname is not None:
        a = np.array([np.mean(per_veh[(m_a, cname)][v]) for v in all_vehs])
        b = np.array([np.mean(per_veh[(m_b, cname)][v]) for v in all_vehs])
    else:
        a = np.array([np.mean([np.mean(per_veh[(m_a, c)][v]) for c, _, _ in CONDS]) for v in all_vehs])
        b = np.array([np.mean([np.mean(per_veh[(m_b, c)][v]) for c, _, _ in CONDS]) for v in all_vehs])
    diff = a - b
    draws = diff[idx_boot].mean(axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)

ci_rows = []
for pair_name, ma, mb in [
    ('PN-Var minus Routed(512)', 'pnvar', 'routed'),
    ('GeoT(FPS) minus GeoT(idx)', 'gt_fps', 'gt_idx'),
]:
    mu, lo, hi = boot_pair(ma, mb, None)
    print(f'  {pair_name:26s} [7-cond mean]: {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    ci_rows.append({'comparison': pair_name, 'condition': '7-cond mean', 'mean_diff': mu, 'ci_lo': lo, 'ci_hi': hi, 'G': G})
    for c, _, _ in CONDS:
        mu, lo, hi = boot_pair(ma, mb, c)
        print(f'    {c:10s}: {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]')
        ci_rows.append({'comparison': pair_name, 'condition': c, 'mean_diff': mu, 'ci_lo': lo, 'ci_hi': hi, 'G': G})

print('  --- Routed(512) minus Unselected Branch (all 7 conditions) ---')
for c, _, _ in CONDS:
    unselected = 'pn512' if c in ('view1_256', 'sparse256') else 'gt_idx'
    mu, lo, hi = boot_pair('routed', unselected, c)
    print(f'    {c:10s} (vs {unselected:6s}): {mu:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    ci_rows.append({'comparison': f'Routed minus {unselected}', 'condition': c, 'mean_diff': mu, 'ci_lo': lo, 'ci_hi': hi, 'G': G})

with (CTRL / 'p1_paired_cluster_bootstrap_cis.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=ci_rows[0].keys()); w.writeheader(); w.writerows(ci_rows)
print('Saved all P0/P1 audit CSVs successfully!')
