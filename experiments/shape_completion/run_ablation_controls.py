"""Batch 3 reviewer-control experiments: GeoTransformer component ablations (3 seeds: 17, 23, 41):
- no_self_attn:  remove the 3 TransformerEncoder layers
- no_cross_attn: remove query_proj + MultiheadAttention cross-attention
- no_residual:   predict absolute coordinates directly from token features (no anchor + offset)
- anchors_64:    K = 64 anchors (8 fine points/anchor -> 512 predicted points, matched output size)
- anchors_256:   K = 256 anchors (2 fine points/anchor -> 512 predicted points, matched output size)
- fps_anchors:   replace evenly spaced index selection with Farthest Point Sampling (FPS)
"""
import csv, json, random, time, statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
import sys

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
from benchmark import MeshSet, chamfer, FEATURE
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


def fps_indices(x, k):
    """Deterministic farthest point sampling on batch (B, N, 3) -> (B, k) indices."""
    b, n, _ = x.shape
    device = x.device
    idx = torch.zeros(b, k, dtype=torch.long, device=device)
    dist = torch.full((b, n), 1e10, device=device)
    # Start from point farthest from origin for determinism (permutation-invariant!)
    farthest = x.norm(dim=-1).argmax(dim=1)
    batch_idx = torch.arange(b, device=device)
    for i in range(k):
        idx[:, i] = farthest
        centroid = x[batch_idx, farthest].unsqueeze(1)
        d = ((x - centroid) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        farthest = dist.argmax(dim=1)
    return idx


class AblatedGeoTransformer(nn.Module):
    def __init__(self, variant='full', nout=1024):
        super().__init__()
        self.variant = variant
        self.nout = nout
        if variant == 'anchors_64':
            self.ntok, self.nfine = 64, 8
        elif variant == 'anchors_256':
            self.ntok, self.nfine = 256, 2
        else:
            self.ntok, self.nfine = 128, 4

        self.local = nn.Sequential(nn.Linear(6, 96), nn.GELU(), nn.Linear(96, 192), nn.GELU())
        if variant != 'no_self_attn':
            layer = nn.TransformerEncoderLayer(
                d_model=192, nhead=6, dim_feedforward=384, dropout=0.05, batch_first=True, norm_first=True
            )
            self.enc = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        else:
            self.enc = nn.Identity()

        if variant != 'no_cross_attn':
            self.query_proj = nn.Linear(192, 192)
            self.cross = nn.MultiheadAttention(192, 6, batch_first=True, dropout=0.05)
        else:
            self.query_proj = None
            self.cross = None

        out_pts = self.nfine + 1  # 1 coarse + nfine fine offsets
        self.dec = nn.Sequential(nn.Linear(192, 192), nn.GELU(), nn.Linear(192, out_pts * 3))

    def forward(self, x):
        b, n, _ = x.shape
        if self.variant == 'fps_anchors':
            a_idx = fps_indices(x, min(self.ntok, n))
            if a_idx.shape[1] < self.ntok:
                pad = a_idx[:, :self.ntok - a_idx.shape[1]]
                a_idx = torch.cat([a_idx, pad], dim=1)
            batch_idx = torch.arange(b, device=x.device)[:, None]
            anchors = x[batch_idx, a_idx]
        else:
            anchors = x[:, torch.linspace(0, n - 1, self.ntok, device=x.device).long()]

        near = torch.cdist(anchors, x).topk(16, largest=False).indices
        batch = torch.arange(b, device=x.device)[:, None, None]
        neigh = x[batch, near]
        rel = neigh - anchors[:, :, None, :]
        t = self.local(torch.cat([rel, anchors[:, :, None, :].expand_as(rel)], -1)).max(2).values
        z = self.enc(t)
        if self.cross is not None:
            q = self.query_proj(z)
            q = q + self.cross(q, z, z, need_weights=False)[0]
        else:
            q = z
        p = self.dec(q).view(b, self.ntok, self.nfine + 1, 3)
        if self.variant == 'no_residual':
            # Direct absolute coordinates via tanh (no anchor addition)
            missing = p[:, :, 1:].tanh().reshape(b, -1, 3)[:, :self.nout]
        else:
            coarse = (anchors + p[:, :, 0] * 0.15).clamp(-1, 1)
            fine = coarse[:, :, None, :] + p[:, :, 1:] * 0.06
            missing = fine.reshape(b, -1, 3)[:, :self.nout]
        keep = min(n, self.nout)
        return torch.cat([x[:, :keep], missing[:, :self.nout - keep]], 1)


def run_one(args):
    variant, seed = args
    torch.set_num_threads(2)
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    manifest = json.loads((EXP / f'split_seed{seed}.json').read_text())
    byname = {p.name: p for p in FEATURE.glob('mesh_*.ply')}
    splits = {k: [byname[n] for n in manifest[k]] for k in ['train', 'val', 'test']}
    ds_tr = MeshSet(splits['train'], True, seed)
    ds_val = MeshSet(splits['val'], False, seed, 'view', 512)
    l_tr = DataLoader(ds_tr, batch_size=8, shuffle=True, num_workers=0)
    l_val = DataLoader(ds_val, batch_size=8, shuffle=False, num_workers=0)

    model = AblatedGeoTransformer(variant=variant)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    best = float('inf'); best_state = None
    t0 = time.time()
    for ep in range(1, 21):
        model.train()
        for x, y in l_tr:
            opt.zero_grad()
            loss = chamfer(model(x), y).mean()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(np.mean([chamfer(model(x), y).mean().item() for x, y in l_val]))
        if v < best:
            best = v
            best_state = {k: val.clone() for k, val in model.state_dict().items()}
    sec = time.time() - t0
    torch.save(best_state, OUT_DIR / f'ablation_{variant}_seed{seed}.pt')
    model.load_state_dict(best_state)
    model.eval()

    rows = []
    for mode, sev, label in CONDITIONS:
        ds = MeshSet(splits['test'], False, seed, mode, sev)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        with torch.no_grad():
            vals = [metrics(model(x), y) for x, y in loader]
        rows.append({
            'variant': variant, 'seed': seed, 'condition': label,
            'cd_l1': float(np.mean([v['cd_l1'] for v in vals])),
            'f02': float(np.mean([v['fscore_0.02'] for v in vals])),
            'f05': float(np.mean([v['fscore_0.05'] for v in vals])),
            'train_sec': round(sec, 1),
        })
    print(f'  Done {variant:14s} seed={seed} ({sec:.1f}s) view256={rows[0]["cd_l1"]:.4f} view512={rows[1]["cd_l1"]:.4f} block40={rows[6]["cd_l1"]:.4f}', flush=True)
    return rows


def main():
    variants = ['no_self_attn', 'no_cross_attn', 'no_residual', 'anchors_64', 'anchors_256', 'fps_anchors']
    jobs = [(v, s) for v in variants for s in SEEDS]
    print(f'=== Running Batch 3: {len(variants)} GeoTransformer ablations x 3 seeds ({len(jobs)} jobs, 3 parallel workers) ===', flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(run_one, jobs):
            all_rows.extend(res)
    with (OUT_DIR / 'exp7_geotransformer_ablations.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    print('\n=== Ablation Summary (3-seed mean CD-L1) ===', flush=True)
    for v in variants:
        parts = []
        for _, _, label in CONDITIONS:
            vals = [r['cd_l1'] for r in all_rows if r['variant'] == v and r['condition'] == label]
            parts.append(f'{label}={statistics.mean(vals):.4f}')
        print(f'  {v:14s} | ' + '  '.join(parts), flush=True)


if __name__ == '__main__':
    main()
