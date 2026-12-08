"""Compare randomized and near-duplicate-grouped split test scores."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from benchmark import OUT

SEEDS=[17,23,41]
CONDITIONS=['view1_256','view1_512','sparse256','sparse512','block10','block25','block40']
ROUTE={'view1_256':'geotransformer','sparse256':'geotransformer'}
MODELS=['input','pointnet','geotransformer','routed']

def load(tag,model,seed):
    p=OUT/f'benchmark_{tag}_{model}_seed{seed}_ep20.json'
    return json.loads(p.read_text())

def value(model,condition,point,geo):
    if model=='input':return point['test_conditions'][condition]['partial_cd']
    if model=='pointnet':return point['test_conditions'][condition]['model_cd']
    if model=='geotransformer':return geo['test_conditions'][condition]['model_cd']
    chosen=ROUTE.get(condition,'pointnet')
    return value(chosen,condition,point,geo)

def main():
    detailed=[]
    for seed in SEEDS:
        randp=load('v3_zbuf','pointnet',seed);randg=load('v3_zbuf','geotransformer',seed)
        groupp=load('group_rms005_allpairs','pointnet',seed);groupg=load('group_rms005_allpairs','geotransformer',seed)
        for condition in CONDITIONS:
            for model in MODELS:
                a=value(model,condition,randp,randg);b=value(model,condition,groupp,groupg)
                detailed.append({'seed':seed,'condition':condition,'model':model,'random_split_cd_l1':a,
                                 'grouped_split_cd_l1':b,'grouped_minus_random':b-a,
                                 'relative_change_pct':(b-a)/a*100})
    with (OUT/'group_split_comparison_per_seed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=detailed[0].keys());w.writeheader();w.writerows(detailed)
    summary=[]
    for condition in CONDITIONS:
        for model in MODELS:
            rows=[r for r in detailed if r['condition']==condition and r['model']==model]
            rand=np.array([r['random_split_cd_l1'] for r in rows]);grp=np.array([r['grouped_split_cd_l1'] for r in rows]);delta=grp-rand
            summary.append({'condition':condition,'model':model,'random_mean':float(rand.mean()),'random_sd_across_seeds':float(rand.std(ddof=1)),
                            'grouped_mean':float(grp.mean()),'grouped_sd_across_seeds':float(grp.std(ddof=1)),
                            'paired_delta_grouped_minus_random':float(delta.mean()),'paired_delta_sd_across_seeds':float(delta.std(ddof=1)),
                            'relative_change_pct_mean':float(np.mean(delta/rand)*100)})
    with (OUT/'group_split_comparison_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    fig,ax=plt.subplots(figsize=(12,5.5));x=np.arange(len(CONDITIONS));width=.105
    for model,shift,color,label in [('pointnet',-.22,'#386cb0','PointNet'),('geotransformer',0,'#e07a2d','Geometry Transformer'),('routed',.22,'#6a9f58','Fixed route')]:
        r=[next(z for z in summary if z['condition']==c and z['model']==model) for c in CONDITIONS]
        ax.bar(x+shift-width*.4,[z['random_mean'] for z in r],width*.72,color=color,alpha=.4,label=label+' random')
        ax.bar(x+shift+width*.4,[z['grouped_mean'] for z in r],width*.72,color=color,alpha=.95,label=label+' grouped')
    ax.set_xticks(x,CONDITIONS,rotation=20,ha='right');ax.set_ylabel('Chamfer-L1 (normalized)')
    ax.set_title('Test performance: random split vs near-duplicate-grouped split')
    ax.grid(axis='y',alpha=.2);ax.legend(frameon=False,ncol=3,fontsize=8)
    fig.tight_layout();fig.savefig(OUT/'group_split_comparison.png',dpi=220,bbox_inches='tight')
    print('condition, model, random mean, grouped mean, delta (grouped-random), relative change')
    for r in summary:
        if r['model'] in ['pointnet','geotransformer','routed']:
            print(r['condition'],r['model'],*[round(r[k],5) for k in ['random_mean','grouped_mean','paired_delta_grouped_minus_random','relative_change_pct_mean']])

if __name__=='__main__':main()
