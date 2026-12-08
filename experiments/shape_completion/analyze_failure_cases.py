"""Align per-mesh test errors, rank failure cases, and plot distributions."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
condition_map={'view256':'view1_256','view512':'view1_512','sparse256':'sparse256','sparse512':'sparse512',
               'block10':'block10','block25':'block25','block40':'block40'}
rows=list(csv.DictReader((OUT/'noise_robustness_per_mesh.csv').open()))
abl=list(csv.DictReader((OUT/'geometry_ablation_per_mesh.csv').open()))
records=defaultdict(dict)
for r in rows:
    if float(r['noise_sigma'])!=0: continue
    cond=condition_map[r['condition']]
    records[(int(r['seed']),r['mesh'],cond)][r['model']]=float(r['cd_l1'])
for r in abl:
    if r['condition'] in condition_map.values():
        records[(int(r['seed']),r['mesh'],r['condition'])]['transformer_no_relative']=float(r['cd_l1'])

conditions=list(condition_map.values())
models=['input','pointnet','geotransformer','routed','transformer_no_relative']
per_mesh=[]
by_mesh_cond=defaultdict(lambda:defaultdict(list))
for (seed,mesh,cond),scores in records.items():
    for model,value in scores.items(): by_mesh_cond[(mesh,cond)][model].append(value)
for (mesh,cond),scores in by_mesh_cond.items():
    row={'mesh':mesh,'condition':cond}
    for m in models:
        row[m+'_cd_l1']=float(np.mean(scores[m])) if m in scores else float('nan')
    per_mesh.append(row)
with (OUT/'per_mesh_error_analysis.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=per_mesh[0].keys());w.writeheader();w.writerows(per_mesh)

failure=[]
for mesh in sorted({r['mesh'] for r in per_mesh}):
    subset=[r for r in per_mesh if r['mesh']==mesh]
    route_values=[r['routed_cd_l1'] for r in subset]
    worst=max(subset,key=lambda r: r['routed_cd_l1'])
    failure.append({'mesh':mesh,'n_conditions':len(subset),'route_mean_cd_l1':float(np.mean(route_values)),
                    'route_worst_condition':worst['condition'],'route_worst_cd_l1':max(route_values),
                    'mean_full_transformer_cd_l1':float(np.mean([r['geotransformer_cd_l1'] for r in subset])),
                    'mean_no_relative_cd_l1':float(np.mean([r['transformer_no_relative_cd_l1'] for r in subset]))})
failure.sort(key=lambda r:r['route_mean_cd_l1'],reverse=True)
with (OUT/'ranked_failure_cases.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=failure[0].keys());w.writeheader();w.writerows(failure)

fig,ax=plt.subplots(figsize=(15,6))
colors=['#9aa0a6','#386cb0','#e07a2d','#7b5aa6','#6a9f58']
positions=[];data=[];labels=[]
for ci,cond in enumerate(conditions):
    for mi,model in enumerate(models):
        data.append([r[model+'_cd_l1'] for r in per_mesh if r['condition']==cond and np.isfinite(r[model+'_cd_l1'])])
        positions.append(ci*5+mi+1);labels.append(model)
bp=ax.boxplot(data,positions=positions,widths=.72,showfliers=False,patch_artist=True,manage_ticks=False)
for i,box in enumerate(bp['boxes']): box.set_facecolor(colors[i%len(models)]);box.set_alpha(.8)
for ci,cond in enumerate(conditions):
    ax.text(ci*5+2.5,-.018,cond,ha='center',va='top',fontsize=10,rotation=0)
ax.set_ylabel('Chamfer-L1 (normalized coordinates)')
ax.set_title('Per-vehicle completion error across held-out meshes')
ax.set_xlim(0,5*len(conditions));ax.set_ylim(bottom=-.005);ax.grid(axis='y',alpha=.25)
handles=[plt.Line2D([0],[0],color=c,lw=8,label=m) for c,m in zip(colors,models)]
ax.legend(handles=handles,loc='upper left',ncol=2,frameon=False)
ax.set_xticks([])
fig.tight_layout();fig.savefig(OUT/'per_mesh_error_distributions.png',dpi=220,bbox_inches='tight')
print('unique meshes',len(failure),'conditions',len(conditions),'worst 5:')
for r in failure[:5]: print(r)
