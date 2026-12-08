"""Check whether exhaustive similarity pairs change prior grouped manifests."""
import csv,json
from collections import defaultdict
import numpy as np
from benchmark import OUT

def find(p,x):
    if p[x]!=x:p[x]=find(p,p[x])
    return p[x]

def choose(groups,target,rng):
    ordered=list(groups);rng.shuffle(ordered);paths={0:[]}
    for i,g in enumerate(ordered):
        for s in sorted(list(paths),reverse=True):
            ns=s+len(g)
            if ns<=target and ns not in paths:paths[ns]=paths[s]+[i]
        if target in paths:break
    ids=set(paths[target]);return [ordered[i] for i in ids],[g for i,g in enumerate(ordered) if i not in ids]

def groups_from(path):
    names=sorted({r['mesh_a'] for r in csv.DictReader(open(path))}|{r['mesh_b'] for r in csv.DictReader(open(path))})
    # Read separately because the first iterator is consumed above.
    pairs=list(csv.DictReader(open(path)));parent={n:n for n in names}
    for r in pairs:
        if float(r['vertex_correspondence_rms'])>=.005:continue
        a,b=find(parent,r['mesh_a']),find(parent,r['mesh_b'])
        if a!=b:parent[b]=a
    buckets=defaultdict(list)
    for n in names:buckets[find(parent,n)].append(n)
    return list(buckets.values())

def make(groups,seed):
    rng=np.random.default_rng(seed);test,rem=choose(groups,50,rng);val,train=choose(rem,50,rng)
    return {k:sorted(n for g in gs for n in g) for k,gs in [('train',train),('val',val),('test',test)]}

def main():
    old=groups_from(OUT/'mesh_similarity_candidate_pairs.csv')
    new=groups_from(OUT/'mesh_vertex_correspondence_pairs.csv')
    for seed in [17,23,41]:
        a=make(old,seed);b=json.loads((OUT/f'split_group_rms005_seed{seed}.json').read_text())
        print(seed,'same manifest',a==b,'changed counts',{k:len(set(a[k])^set(b[k])) for k in a},
              'old sizes',{k:len(v) for k,v in a.items()},'new sizes',{k:len(v) for k,v in b.items()})

if __name__=='__main__':main()
