"""Cluster-paired bootstrap intervals over held-out mesh IDs."""
import csv, random
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
rows = list(csv.DictReader((ROOT / 'noise_robustness_per_mesh.csv').open()))
by_observation = defaultdict(dict)
for row in rows:
    if float(row['noise_sigma']) == 0.0:
        key = (row['condition'], int(row['seed']), row['mesh'])
        by_observation[key][row['model']] = float(row['cd_l1'])

conditions = sorted({key[0] for key in by_observation})
comparisons = ['input', 'pointnet', 'geotransformer']
rng = random.Random(2061120)
output = []
for condition in conditions:
    cluster_values = {name: defaultdict(list) for name in comparisons}
    for (cond, seed, mesh), scores in by_observation.items():
        if cond != condition:
            continue
        for name in comparisons:
            cluster_values[name][mesh].append(scores['routed'] - scores[name])
    for name in comparisons:
        clusters = {mesh: float(np.mean(diffs)) for mesh, diffs in cluster_values[name].items()}
        ids = list(clusters)
        observed = float(np.mean(list(clusters.values())))
        samples = []
        for _ in range(10000):
            selected = [rng.choice(ids) for _ in ids]
            samples.append(float(np.mean([clusters[i] for i in selected])))
        lo, hi = np.quantile(samples, [.025, .975])
        output.append({'condition': condition, 'comparison': f'routed_minus_{name}',
                       'n_unique_meshes': len(ids), 'mean_difference_cd_l1': observed,
                       'bootstrap95_low': float(lo), 'bootstrap95_high': float(hi),
                       'replicates': 10000, 'cluster': 'mesh_id'})
with (ROOT / 'paired_bootstrap_summary.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=output[0].keys())
    writer.writeheader(); writer.writerows(output)
for row in output:
    print(row)
