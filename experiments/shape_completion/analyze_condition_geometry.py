"""Test whether geometry-error correlations depend on input simulation or normalization."""
import csv
from pathlib import Path
import numpy as np
import trimesh
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, rankdata
from benchmark import FEATURE, OUT

CONDITION_MAP={'view256':'view1_256','view512':'view1_512','sparse256':'sparse256','sparse512':'sparse512',
               'block10':'block10','block25':'block25','block40':'block40'}
CONDITIONS=list(CONDITION_MAP)
MODELS=['input','pointnet','geotransformer','routed']

def spearman(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan,np.nan
    r,p=spearmanr(x,y);return float(r),float(p)

def partial_spearman(x,y,z):
    """Rank-based partial correlation controlling a single continuous covariate."""
    x=np.asarray(x,float);y=np.asarray(y,float);z=np.asarray(z,float)
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0 or np.ptp(z)==0:return np.nan
    a,b,c=rankdata(x),rankdata(y),rankdata(z)
    design=np.column_stack([np.ones(len(c)),c])
    rx=a-design@np.linalg.lstsq(design,a,rcond=None)[0]
    ry=b-design@np.linalg.lstsq(design,b,rcond=None)[0]
    return float(np.corrcoef(rx,ry)[0,1])

def main():
    raw=list(csv.DictReader((OUT/'noise_robustness_per_mesh.csv').open()))
    names=sorted({r['mesh'] for r in raw if r['noise_sigma']=='0.0'})
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    geo={}
    for name in names:
        mesh=trimesh.load(byname[name],process=False,force='mesh')
        ext=np.asarray(mesh.extents,dtype=float)
        center=(mesh.bounds[0]+mesh.bounds[1])/2
        radius=float(np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max())
        bbox_area=float(2*(ext[0]*ext[1]+ext[1]*ext[2]+ext[2]*ext[0]))
        geo[name]={'radius':radius,'aspect_ratio':float(ext.max()/max(ext.min(),1e-12)),
                   'surface_area_normalized':float(mesh.area/(radius**2+1e-12)),
                   'surface_area_raw':float(mesh.area),'surface_to_bbox_ratio':float(mesh.area/max(bbox_area,1e-12))}

    # Average only repeated held-out appearances of the same mesh inside each seed.
    obs={}
    for r in raw:
        if float(r['noise_sigma'])!=0:continue
        key=(int(r['seed']),r['mesh'],r['condition'])
        obs.setdefault(key,{})[r['model']]=float(r['cd_l1'])
    detail=[]
    for (seed,name,cond),vals in obs.items():
        if cond not in CONDITION_MAP:continue
        for model in MODELS:
            if model not in vals:continue
            radius=geo[name]['radius']; cd=vals[model]
            detail.append({'seed':seed,'mesh':name,'condition':cond,'model':model,
                           'cd_normalized':cd,'cd_native':cd*radius,**geo[name]})
        if 'input' in vals:
            for model in ['pointnet','geotransformer','routed']:
                if model not in vals:continue
                radius=geo[name]['radius']; gain=vals['input']-vals[model]
                detail.append({'seed':seed,'mesh':name,'condition':cond,'model':'gain_'+model,
                               'cd_normalized':gain,'cd_native':gain*radius,**geo[name]})
    with (OUT/'condition_geometry_observations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=detail[0].keys());w.writeheader();w.writerows(detail)

    features=['aspect_ratio','surface_area_normalized','surface_area_raw','radius','surface_to_bbox_ratio']
    results=[]
    for seed in [17,23,41]:
      for condition in CONDITIONS:
       for model in MODELS+['gain_pointnet','gain_geotransformer','gain_routed']:
        part=[r for r in detail if r['seed']==seed and r['condition']==condition and r['model']==model]
        if not part:continue
        for feature in features:
         for metric in ['cd_normalized','cd_native']:
          rho,p=spearman([r[feature] for r in part],[r[metric] for r in part])
          results.append({'seed':seed,'condition':condition,'model':model,'feature':feature,'error_scale':metric,
                          'spearman_rho':rho,'p_uncorrected':p,'n':len(part)})
    with (OUT/'condition_geometry_correlations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)

    # Primary normalization check: partial rank correlations control global radius.
    partial=[]
    for seed in [17,23,41]:
      for condition in CONDITIONS:
       part=[r for r in detail if r['seed']==seed and r['condition']==condition and r['model'] in ['routed','gain_routed']]
       for feature in ['aspect_ratio','surface_area_normalized']:
        for metric in ['cd_normalized','cd_native']:
         for model in ['routed','gain_routed']:
          sub=[r for r in part if r['model']==model]
          rho=partial_spearman([r[feature] for r in sub],[r[metric] for r in sub],[r['radius'] for r in sub])
          partial.append({'seed':seed,'condition':condition,'model':model,'feature':feature,'error_scale':metric,
                          'partial_spearman_controlling_radius':rho,'n':len(sub)})
    with (OUT/'condition_geometry_partial_correlations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=partial[0].keys());w.writeheader();w.writerows(partial)

    # Aggregate rho over the three split seeds and show condition dependence for routed scores.
    fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True)
    selections=[('aspect_ratio','cd_normalized'),('surface_area_normalized','cd_normalized'),
                ('aspect_ratio','cd_native'),('surface_area_normalized','cd_native')]
    for ax,(feature,metric) in zip(axs.flat,selections):
        vals=[]
        for c in CONDITIONS:
            rr=[r['spearman_rho'] for r in results if r['condition']==c and r['model']=='routed' and r['feature']==feature and r['error_scale']==metric]
            vals.append(np.nanmean(rr))
        ax.bar(range(len(CONDITIONS)),vals,color=['#386cb0','#6b8fc4','#e07a2d','#eea66b','#6a9f58','#9bb879','#bfd19f'])
        ax.axhline(0,color='#444',lw=.8)
        ax.set_ylim((-1,1) if metric=='cd_normalized' else (-.6,.6));ax.grid(axis='y',alpha=.2)
        metric_label='radius-rescaled CD-L1' if metric=='cd_native' else 'normalized CD-L1'
        ax.set_title(f'{feature.replace("_"," ")} vs {metric_label}',fontsize=10)
        ax.set_ylabel('Mean Spearman ρ across 3 splits')
    for ax in axs[-1,:]:ax.set_xticks(range(len(CONDITIONS)),CONDITIONS,rotation=30,ha='right')
    fig.suptitle('Geometry–error association by synthetic input condition',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'condition_geometry_correlations.png',dpi=220,bbox_inches='tight')

    print('Mean Spearman rho across seeds; routed model:')
    for feature in features:
      for metric in ['cd_normalized','cd_native']:
       line=[]
       for c in CONDITIONS:
        rr=[r['spearman_rho'] for r in results if r['condition']==c and r['model']=='routed' and r['feature']==feature and r['error_scale']==metric]
        line.append(f'{c}={np.nanmean(rr):.3f}')
       print(feature,metric,' | '.join(line))
    print('Mean Spearman rho for routed error and error reduction vs input:')
    for model in ['routed','gain_routed']:
      for feature in ['aspect_ratio','surface_area_normalized']:
       for metric in ['cd_normalized','cd_native']:
        vals=[float(r['spearman_rho']) for r in results if r['model']==model and r['feature']==feature and r['error_scale']==metric and r['spearman_rho']!='nan']
        print(model,feature,metric,round(float(np.mean(vals)),3))
    print('Partial rank correlations controlling radius (routed and route gain, mean over seeds):')
    for feature in ['aspect_ratio','surface_area_normalized']:
      for metric in ['cd_normalized','cd_native']:
       for model in ['routed','gain_routed']:
        line=[]
        for c in CONDITIONS:
         rr=[r['partial_spearman_controlling_radius'] for r in partial if r['condition']==c and r['feature']==feature and r['error_scale']==metric and r['model']==model]
         line.append(f'{c}={np.nanmean(rr):.3f}')
        print(model,feature,metric,' | '.join(line))

if __name__=='__main__':main()
