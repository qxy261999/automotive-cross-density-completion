"""Repeat synthetic test observations to assess random-view/sample stability."""
import csv, json, zlib
from pathlib import Path
import numpy as np
import torch
from benchmark import FEATURE, OUT, PointNet, GeoTransformer, sample_mesh, make_partial
from evaluate_fscore import metrics
from scipy.stats import spearmanr

SEEDS=[17,23,41]
REPEATS=5
CONDITIONS=[('view',256,'view256'),('view',512,'view512'),('sparse',256,'sparse256'),
            ('sparse',512,'sparse512'),('block',.10,'block10'),('block',.25,'block25'),('block',.40,'block40')]

def main():
    torch.set_grad_enabled(False)
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    geom={r['mesh']:r for r in csv.DictReader((OUT/'failure_geometry_descriptors.csv').open())}
    testnames={}
    rows=[]
    for seed in SEEDS:
        manifest=json.loads((OUT/f'split_seed{seed}.json').read_text())
        testnames[seed]=manifest['test']
        files=[byname[n] for n in manifest['test']]
        nets={}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            net=cls(); cp=OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True));net.eval()
            device='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu'
            nets[name]=(net.to(device),device)
        for mesh_i,path in enumerate(files):
            full=sample_mesh(path,4096,zlib.crc32(path.name.encode()))
            # Reuse one fixed reference target so only the synthetic input changes.
            target_rng=np.random.default_rng(seed*1000003+zlib.crc32((path.name+'|fixed_target').encode()))
            target=torch.from_numpy(full[target_rng.choice(len(full),1024,replace=False)])
            for mode,severity,label in CONDITIONS:
                n_input=int(severity) if mode in ('view','sparse') else 512
                for rep in range(REPEATS):
                    key=f'{seed}|{path.name}|{label}|{rep}'
                    rng=np.random.default_rng(seed*1000003+zlib.crc32(key.encode()))
                    x=torch.from_numpy(make_partial(full,mode,severity,rng,n_input=n_input))[None]
                    preds={}
                    for name,(net,device) in nets.items(): preds[name]=net(x.to(device)).cpu()
                    route='geotransformer' if n_input<=256 else 'pointnet'
                    preds['routed']=preds[route];preds['input']=x
                    for model,pred in preds.items():
                        score=metrics(pred,target[None])
                        rows.append({'seed':seed,'replicate':rep,'mesh':path.name,'condition':label,'model':model,
                                     'cd_l1':float(score['cd_l1'])})
        print(f'completed repeated evaluation for seed {seed}',flush=True)
    with (OUT/'repeated_condition_per_mesh.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)

    descriptor_map={m:{k:float(v) for k,v in d.items() if k in ['aspect_ratio','normalized_surface_area','surface_to_bbox_ratio']}
                    for m,d in geom.items()}
    corr=[]
    for seed in SEEDS:
      for condition in [c[2] for c in CONDITIONS]:
       for rep in range(REPEATS):
        subset=[r for r in rows if r['seed']==seed and r['condition']==condition and r['replicate']==rep]
        scoremap={(r['mesh'],r['model']):r['cd_l1'] for r in subset}
        for model in ['input','pointnet','geotransformer','routed']:
          ms=[m for m in testnames[seed] if (m,model) in scoremap and m in descriptor_map]
          for feature in ['aspect_ratio','normalized_surface_area','surface_to_bbox_ratio']:
            x=[descriptor_map[m][feature] for m in ms];y=[scoremap[(m,model)] for m in ms]
            rho=float(spearmanr(x,y).statistic) if len(ms)>4 and np.ptp(x)>0 and np.ptp(y)>0 else float('nan')
            corr.append({'seed':seed,'replicate':rep,'condition':condition,'model':model,
                         'feature':feature,'rho_error':rho,'n_meshes':len(ms)})
        for model in ['pointnet','geotransformer','routed']:
          ms=[m for m in testnames[seed] if (m,'input') in scoremap and (m,model) in scoremap and m in descriptor_map]
          for feature in ['aspect_ratio','normalized_surface_area','surface_to_bbox_ratio']:
            x=[descriptor_map[m][feature] for m in ms]
            y=[scoremap[(m,'input')]-scoremap[(m,model)] for m in ms]
            rho=float(spearmanr(x,y).statistic) if len(ms)>4 and np.ptp(x)>0 and np.ptp(y)>0 else float('nan')
            corr.append({'seed':seed,'replicate':rep,'condition':condition,'model':'gain_'+model,
                         'feature':feature,'rho_error':rho,'n_meshes':len(ms)})
    with (OUT/'repeated_condition_correlations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=corr[0].keys());w.writeheader();w.writerows(corr)
    summary=[]
    keys=sorted({(r['condition'],r['model'],r['feature']) for r in corr})
    for condition,model,feature in keys:
        vals=np.array([r['rho_error'] for r in corr if (r['condition'],r['model'],r['feature'])==(condition,model,feature)],float)
        vals=vals[np.isfinite(vals)]
        summary.append({'condition':condition,'model':model,'feature':feature,'mean_rho':float(vals.mean()),
                        'sd_rho_across_seed_repeats':float(vals.std(ddof=1)) if len(vals)>1 else 0.0,
                        'min_rho':float(vals.min()),'max_rho':float(vals.max()),
                        'positive_fraction':float(np.mean(vals>0)),'n_seed_repeats':len(vals)})
    with (OUT/'repeated_condition_correlation_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
    for feature in ['aspect_ratio','normalized_surface_area']:
        for model in ['input','pointnet','geotransformer','routed','gain_routed']:
            vals=[r for r in summary if r['feature']==feature and r['model']==model]
            print(feature,model,' | '.join(f"{r['condition']}:{r['mean_rho']:.2f}±{r['sd_rho_across_seed_repeats']:.2f} ({r['min_rho']:.2f},{r['max_rho']:.2f})" for r in vals),flush=True)

if __name__=='__main__':main()
