"""Explore associations between mesh descriptors and held-out routed error."""
import csv
from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from benchmark import FEATURE, OUT

def main():
    ranked=list(csv.DictReader((OUT/'ranked_failure_cases.csv').open()))
    detail=list(csv.DictReader((OUT/'noise_robustness_per_mesh.csv').open()))
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    rows=[]
    for r in ranked:
        mesh=trimesh.load(byname[r['mesh']],process=False,force='mesh')
        extent=np.asarray(mesh.extents,dtype=float)
        radius=np.linalg.norm(np.asarray(mesh.vertices)-((mesh.bounds[0]+mesh.bounds[1])/2),axis=1).max()
        bbox_area=2*(extent[0]*extent[1]+extent[1]*extent[2]+extent[2]*extent[0])
        rows.append({'mesh':r['mesh'],'route_mean_cd_l1':float(r['route_mean_cd_l1']),
                     'log10_face_count':float(np.log10(max(len(mesh.faces),1))),
                     'aspect_ratio':float(extent.max()/max(extent.min(),1e-12)),
                     'normalized_surface_area':float(mesh.area/(radius*radius+1e-12)),
                     'surface_to_bbox_ratio':float(mesh.area/max(bbox_area,1e-12))})
    with (OUT/'failure_geometry_descriptors.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    # The mesh set uses the same tessellation density, so face count is constant
    # and is retained in the descriptor CSV but excluded from correlations.
    features=['aspect_ratio','normalized_surface_area','surface_to_bbox_ratio']
    stats=[]
    for feature in features:
        x=[r[feature] for r in rows]; y=[r['route_mean_cd_l1'] for r in rows]
        if np.ptp(x)==0: rho,p=float('nan'),float('nan')
        else: rho,p=spearmanr(x,y)
        stats.append({'descriptor':feature,'spearman_rho':float(rho),'p_value_uncorrected':float(p),'n_meshes':len(rows)})
    with (OUT/'failure_geometry_correlations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=stats[0].keys());w.writeheader();w.writerows(stats)
    # Correlate within each held-out split as well, avoiding a pooled association
    # driven only by differences between independently trained seed models.
    feature_by_mesh={r['mesh']:r for r in rows}
    split_rows=[]
    for seed in [17,23,41]:
        subset=[r for r in detail if int(r['seed'])==seed and float(r['noise_sigma'])==0 and r['model']=='routed']
        mesh_scores={}
        for r in subset: mesh_scores.setdefault(r['mesh'],[]).append(float(r['cd_l1']))
        for feature in features:
            common=[m for m in mesh_scores if m in feature_by_mesh]
            x=[feature_by_mesh[m][feature] for m in common]; y=[np.mean(mesh_scores[m]) for m in common]
            if np.ptp(x)==0: rho,p=float('nan'),float('nan')
            else: rho,p=spearmanr(x,y)
            split_rows.append({'seed':seed,'descriptor':feature,'spearman_rho':float(rho),
                               'p_value_uncorrected':float(p),'n_meshes':len(common)})
    with (OUT/'failure_geometry_correlations_by_seed.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=split_rows[0].keys());w.writeheader();w.writerows(split_rows)
    fig,axs=plt.subplots(1,3,figsize=(12,3.8))
    for ax,feature in zip(axs,features):
        xx=np.array([r[feature] for r in rows]); yy=np.array([r['route_mean_cd_l1'] for r in rows])
        rho=next(s['spearman_rho'] for s in stats if s['descriptor']==feature)
        ax.scatter(xx,yy,s=19,alpha=.65,color='#386cb0',edgecolor='white',linewidth=.25)
        ax.set_xlabel(feature.replace('_',' '));ax.set_ylabel('Mean routed CD-L1')
        ax.set_title(f'Spearman ρ = {rho:.2f}',fontsize=10);ax.grid(alpha=.2)
    fig.suptitle('Exploratory relation between mesh descriptors and completion error',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'failure_geometry_correlations.png',dpi=220,bbox_inches='tight')
    print('Correlation diagnostics:')
    for s in stats: print(s)
    print('By split:')
    for s in split_rows: print(s)

if __name__=='__main__': main()
