"""Evaluate existing checkpoints under fixed orthographic sensor directions."""
import csv, json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE, OUT
from evaluate_fscore import metrics

SEEDS=[17,23,41]
VIEWS={
    'front':[0,0,1], 'rear':[0,0,-1], 'left':[1,0,0], 'right':[-1,0,0],
    'top':[0,1,0], 'oblique':[1,0.3,1],
}

def main():
    rows=[]
    for seed in SEEDS:
        manifest=json.loads((OUT/f'split_seed{seed}.json').read_text())
        byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
        files=[byname[n] for n in manifest['test']]
        nets,devices={},{}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            net=cls();net.load_state_dict(torch.load(OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt',map_location='cpu',weights_only=True));net.eval()
            devices[name]='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu';nets[name]=net.to(devices[name])
        for view,direction in VIEWS.items():
            ds=MeshSet(files,False,seed,'view',256,view_direction=direction)
            with torch.no_grad():
                for mesh,(x,y) in zip(files,DataLoader(ds,batch_size=1,shuffle=False)):
                    preds={'input':x}
                    for name,net in nets.items(): preds[name]=net(x.to(devices[name])).cpu()
                    preds['routed']=preds['geotransformer']
                    for name,pred in preds.items():
                        score=metrics(pred,y)
                        rows.append({'seed':seed,'mesh':mesh.name,'view':view,'model':name,**score})
            print(f'completed seed={seed} view={view}',flush=True)
    with (OUT/'fixed_view_per_mesh.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary=[]
    for view in VIEWS:
        for name in ['input','pointnet','geotransformer','routed']:
            part=[r for r in rows if r['view']==view and r['model']==name]
            summary.append({'view':view,'model':name,**{m+'_mean':float(np.mean([r[m] for r in part])) for m in ['cd_l1','fscore_0.02','fscore_0.05']},
                            **{m+'_sd':float(np.std([r[m] for r in part],ddof=1)) for m in ['cd_l1','fscore_0.02','fscore_0.05']}})
    with (OUT/'fixed_view_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

if __name__=='__main__':main()
