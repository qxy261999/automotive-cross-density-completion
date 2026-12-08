"""Batch 2 reviewer-control training experiments on Apple MPS (3 seeds: 17, 23, 41):
- Exp 1: Variable-cardinality (256/512) retrained PointNet ('PointNet-Var')
         + 7-condition test + equal-768 control + Track A + continuous cardinality sweep (128..768)
- Exp 6: External coarse-to-fine folding baseline (PCN-Lite, trained under fixed-512 and variable-256/512)
         + 7-condition test + CPU inference efficiency
"""
import csv, json, random, time, zlib, statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import sys

EXP = Path(__file__).resolve().parent
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP))
from benchmark import sample_mesh, make_partial, MeshSet, PointNet, chamfer, FEATURE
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


class VarCardMeshSet(Dataset):
    """Training dataset that supports variable batch input cardinality (256 or 512)."""
    def __init__(self, files, seed, n_input=512):
        self.files = files
        self.seed = seed
        self.n_input = n_input
        self.full = [sample_mesh(p, 4096, zlib.crc32(p.name.encode())) for p in files]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        y = self.full[i]
        rng = np.random.default_rng(self.seed * 1000003 + i + random.randrange(10**9))
        mode = rng.choice(['view', 'block', 'sparse'])
        severity = rng.choice([0.1, 0.25, 0.4]) if mode == 'block' else int(rng.choice([256, 512, 1024]))
        x = make_partial(y, mode, severity, rng, self.n_input)
        target = y[rng.choice(len(y), 1024, replace=False)]
        return torch.from_numpy(x), torch.from_numpy(target)


class PCNLite(nn.Module):
    """Coarse-to-fine 2D grid folding completion network (PCN-style baseline, preserving observed points)."""
    def __init__(self, nout=1024):
        super().__init__()
        self.nout = nout
        self.coarse = 256
        self.enc = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Conv1d(128, 256, 1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Conv1d(256, 512, 1), nn.ReLU(),
        )
        self.seed_fc = nn.Sequential(
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, self.coarse * 3),
        )
        self.fold = nn.Sequential(
            nn.Conv1d(1024 + 3 + 2, 256, 1), nn.ReLU(),
            nn.Conv1d(256, 128, 1), nn.ReLU(),
            nn.Conv1d(128, 3, 1),
        )
        g = torch.tensor([[-0.05, -0.05], [-0.05, 0.05], [0.05, -0.05], [0.05, 0.05]], dtype=torch.float32)
        self.register_buffer('grid', g)

    def forward(self, x):
        b, n, _ = x.shape
        h = self.enc(x.transpose(1, 2))
        feat = torch.cat([h.max(-1).values, h.mean(-1)], 1)  # (b, 1024)
        coarse = self.seed_fc(feat).view(b, self.coarse, 3).tanh()
        c_exp = coarse[:, :, None, :].expand(-1, -1, 4, -1)
        g_exp = self.grid[None, None].expand(b, self.coarse, -1, -1)
        f_exp = feat[:, None, None, :].expand(-1, self.coarse, 4, -1)
        inp = torch.cat([f_exp, c_exp, g_exp], -1).reshape(b, self.nout, -1).transpose(1, 2)
        delta = self.fold(inp).transpose(1, 2).reshape(b, self.coarse, 4, 3) * 0.25
        missing = (c_exp + delta).reshape(b, self.nout, 3).clamp(-1, 1)
        keep = min(n, self.nout)
        return torch.cat([x[:, :keep], missing[:, :self.nout - keep]], 1)


def get_split_files(seed):
    manifest = json.loads((EXP / f'split_seed{seed}.json').read_text())
    byname = {p.name: p for p in FEATURE.glob('mesh_*.ply')}
    return {k: [byname[n] for n in manifest[k]] for k in ['train', 'val', 'test']}


def train_model(model_cls, tag, seed, variable_card=True, epochs=20):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    splits = get_split_files(seed)
    ds_tr512 = VarCardMeshSet(splits['train'], seed, n_input=512)
    ds_tr256 = VarCardMeshSet(splits['train'], seed + 777, n_input=256) if variable_card else None
    val512 = MeshSet(splits['val'], False, seed, 'view', 512)
    val256 = MeshSet(splits['val'], False, seed, 'view', 256)

    l_tr512 = DataLoader(ds_tr512, batch_size=8, shuffle=True, num_workers=0)
    l_tr256 = DataLoader(ds_tr256, batch_size=8, shuffle=True, num_workers=0) if variable_card else None
    l_val512 = DataLoader(val512, batch_size=8, shuffle=False, num_workers=0)
    l_val256 = DataLoader(val256, batch_size=8, shuffle=False, num_workers=0)

    model = model_cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    best = float('inf'); best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        if variable_card:
            # Interleave 512-point and 256-point batches (50% each per epoch)
            it256 = iter(l_tr256)
            for b_idx, (x5, y5) in enumerate(l_tr512):
                x, y = (x5, y5) if b_idx % 2 == 0 else next(it256)
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = chamfer(model(x), y).mean()
                loss.backward()
                opt.step()
        else:
            for x, y in l_tr512:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = chamfer(model(x), y).mean()
                loss.backward()
                opt.step()

        model.eval()
        with torch.no_grad():
            v512 = float(np.mean([chamfer(model(x.to(device)), y.to(device)).mean().item() for x, y in l_val512]))
            v256 = float(np.mean([chamfer(model(x.to(device)), y.to(device)).mean().item() for x, y in l_val256]))
            score = 0.5 * (v512 + v256) if variable_card else v512
        if score < best:
            best = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    sec = time.time() - t0
    cp = OUT_DIR / f'{tag}_seed{seed}.pt'
    torch.save(best_state, cp)
    model.load_state_dict(best_state)
    model.eval()
    print(f'  Trained {tag} seed={seed} on {device} in {sec:.1f}s (best_val={best:.4f})', flush=True)
    return model, splits['test']


def evaluate_7conds(model, test_files, seed, tag, device='mps'):
    rows = []
    for mode, sev, label in CONDITIONS:
        ds = MeshSet(test_files, False, seed, mode, sev)
        loader = DataLoader(ds, batch_size=1, shuffle=False)
        vals = []
        vals_768 = []
        rng = np.random.default_rng(seed * 997 + (1 if mode == 'view' else 2))
        with torch.no_grad():
            for x, y in loader:
                pred = model(x.to(device)).cpu()
                vals.append(metrics(pred, y))
                if label in ('view1_256', 'sparse256'):
                    idx = rng.choice(pred.shape[1], 768, replace=False)
                    vals_768.append(metrics(pred[:, idx, :], y))
        rows.append({
            'seed': seed, 'model': tag, 'condition': label,
            'cd_l1': float(np.mean([v['cd_l1'] for v in vals])),
            'f02': float(np.mean([v['fscore_0.02'] for v in vals])),
            'f05': float(np.mean([v['fscore_0.05'] for v in vals])),
        })
        if vals_768:
            rows.append({
                'seed': seed, 'model': f'{tag}_rand768', 'condition': label,
                'cd_l1': float(np.mean([v['cd_l1'] for v in vals_768])),
                'f02': float(np.mean([v['fscore_0.02'] for v in vals_768])),
                'f05': float(np.mean([v['fscore_0.05'] for v in vals_768])),
            })
    return rows


def main():
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    all_rows = []
    sweep_rows = []
    Ns = [128, 192, 256, 320, 384, 448, 512, 640, 768]

    print('=== Exp 1: PointNet-Var (mixed 256/512 training) ===', flush=True)
    for seed in SEEDS:
        m, test_files = train_model(PointNet, 'pointnet_var', seed, variable_card=True, epochs=20)
        all_rows.extend(evaluate_7conds(m, test_files, seed, 'pointnet_var', device))
        for mode in ['view', 'sparse']:
            for n in Ns:
                ds = MeshSet(test_files, False, seed, mode, n)
                loader = DataLoader(ds, batch_size=1, shuffle=False)
                with torch.no_grad():
                    cd = float(np.mean([metrics(m(x.to(device)).cpu(), y)['cd_l1'] for x, y in loader]))
                sweep_rows.append({'seed': seed, 'model': 'pointnet_var', 'mode': mode, 'n_input': n, 'cd_l1': cd})

    print('\n=== Exp 6: PCN-Lite (fixed-512 and variable-256/512) ===', flush=True)
    for tag, var in [('pcnlite_512', False), ('pcnlite_var', True)]:
        for seed in SEEDS:
            m, test_files = train_model(PCNLite, tag, seed, variable_card=var, epochs=20)
            all_rows.extend(evaluate_7conds(m, test_files, seed, tag, device))

    with (OUT_DIR / 'exp1_exp6_retrained_metrics.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    with (OUT_DIR / 'exp4_cardinality_sweep_pnvar.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
        w.writeheader(); w.writerows(sweep_rows)

    # Print concise summary table
    print('\n=== Summary (3-seed mean CD-L1) ===', flush=True)
    models = ['pointnet_var', 'pointnet_var_rand768', 'pcnlite_512', 'pcnlite_var']
    for _, _, label in CONDITIONS:
        print(f'  {label:10s}', end='')
        for m in models:
            vs = [r['cd_l1'] for r in all_rows if r['model'] == m and r['condition'] == label]
            if vs:
                print(f' | {m}={statistics.mean(vs):.4f}±{statistics.stdev(vs):.4f}', end='')
        print(flush=True)

    # Also measure PCNLite CPU efficiency
    pcn = PCNLite().eval()
    pcn_params = sum(p.numel() for p in pcn.parameters())
    for n in [256, 512]:
        x = torch.randn(1, n, 3)
        with torch.no_grad():
            for _ in range(15): _ = pcn(x)
            ts = []
            for _ in range(100):
                t0 = time.perf_counter(); _ = pcn(x); ts.append((time.perf_counter() - t0) * 1000.0)
        print(f'  PCNLite n={n}: params={pcn_params/1e6:.2f}M, CPU={np.mean(ts):.2f}±{np.std(ts, ddof=1):.2f} ms', flush=True)


if __name__ == '__main__':
    main()
