"""Create exact-size train/validation/test splits that keep near-duplicate groups intact."""
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from benchmark import FEATURE, OUT

THRESHOLD=.005
TARGET_TEST=50
TARGET_VAL=50

def find(parent,x):
    if parent[x]!=x:parent[x]=find(parent,parent[x])
    return parent[x]

def choose_groups(groups,target,rng):
    ordered=list(groups);rng.shuffle(ordered)
    # Randomized subset-sum provides exact 50-mesh held-out groups when feasible.
    paths={0:[]}
    for i,g in enumerate(ordered):
        weight=len(g)
        for s in sorted(list(paths),reverse=True):
            ns=s+weight
            if ns<=target and ns not in paths:paths[ns]=paths[s]+[i]
        if target in paths:break
    if target in paths:
        selected_ids=set(paths[target]);selected=[ordered[i] for i in selected_ids]
        remaining=[g for i,g in enumerate(ordered) if i not in selected_ids]
        return selected,remaining
    # Defensive fallback: choose the subset closest to target.
    best=max(paths);selected_ids=set(paths[best]);selected=[ordered[i] for i in selected_ids]
    remaining=[g for i,g in enumerate(ordered) if i not in selected_ids]
    return selected,remaining

def main():
    files=sorted(p.name for p in FEATURE.glob('mesh_*.ply'))
    parent={n:n for n in files}
    # Use the exhaustive all-pairs comparison after confirming common vertex indexing.
    pairs=list(csv.DictReader((OUT/'mesh_vertex_correspondence_pairs.csv').open()))
    near=[]
    for r in pairs:
        if float(r['vertex_correspondence_rms'])<THRESHOLD:
            a,b=r['mesh_a'],r['mesh_b'];ra=find(parent,a);rb=find(parent,b)
            if ra!=rb:parent[rb]=ra
            near.append(r)
    buckets=defaultdict(list)
    for n in files:buckets[find(parent,n)].append(n)
    groups=list(buckets.values())
    with (OUT/'near_duplicate_groups_rms005.json').open('w') as f:
        json.dump({'threshold_vertex_correspondence_rms':THRESHOLD,'groups':[g for g in groups if len(g)>1]},f,indent=2)
    summary=[]
    for seed in [17,23,41]:
        rng=np.random.default_rng(seed)
        test_groups,remaining=choose_groups(groups,TARGET_TEST,rng)
        val_groups,train_groups=choose_groups(remaining,TARGET_VAL,rng)
        manifest={'train':sorted(n for g in train_groups for n in g),
                  'val':sorted(n for g in val_groups for n in g),
                  'test':sorted(n for g in test_groups for n in g)}
        out=OUT/f'split_group_rms005_seed{seed}.json';out.write_text(json.dumps(manifest,indent=2))
        assert len(manifest['train'])==400 and len(manifest['val'])==50 and len(manifest['test'])==50
        assignment={n:k for k,ns in manifest.items() for n in ns}
        crossed=[r for r in near if assignment[r['mesh_a']]!=assignment[r['mesh_b']]]
        if crossed:raise RuntimeError(f'near-duplicate group split leakage: {len(crossed)}')
        summary.append({'seed':seed,'n_groups':len(groups),'train':len(manifest['train']),'val':len(manifest['val']),
                        'test':len(manifest['test']),'train_groups':len(train_groups),'val_groups':len(val_groups),
                        'test_groups':len(test_groups),'cross_split_near_duplicate_pairs':0})
    with (OUT/'group_split_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    print('candidate near-duplicate edges',len(near),'group components',len(groups),'multi-mesh groups',sum(len(g)>1 for g in groups))
    print('group-size counts',dict(sorted(__import__('collections').Counter(map(len,groups)).items())))
    for r in summary:print(r)

if __name__=='__main__':main()
