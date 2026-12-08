import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet,PointNet,GeoTransformer,OUT,ROOT
from evaluate_fscore import metrics,conditions

def main():
    files=sorted((ROOT/'Dataset/Testset_track_A/Inference').glob('mesh_*.ply'))
    assert len(files)==50, f'Expected 50 Track A geometries, got {len(files)}'
    rows=[]
    for seed in [17,23,41]:
        models={}; devices={}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            model=cls(); cp=OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)); model.eval()
            devices[name]='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu'; models[name]=model.to(devices[name])
        for mode,sev,label in conditions:
            ds=MeshSet(files,False,seed,mode,sev); loader=DataLoader(ds,batch_size=1,shuffle=False)
            accum={n:[] for n in ['pointnet','geotransformer','routed','input']}
            with torch.no_grad():
                for x,y in loader:
                    accum['input'].append(metrics(x,y)); preds={}
                    for name,model in models.items():
                        preds[name]=model(x.to(devices[name])).cpu(); accum[name].append(metrics(preds[name],y))
                    chosen='geotransformer' if x.shape[1]<=256 else 'pointnet'
                    accum['routed'].append(metrics(preds[chosen],y))
            for model,vals in accum.items():
                rows.append({'seed':seed,'condition':label,'model':model,**{k:float(np.mean([v[k] for v in vals])) for k in vals[0]}})
            print(seed,label,{m:round(float(np.mean([v['cd_l1'] for v in accum[m]])),5) for m in accum},flush=True)
    with open(OUT/'track_a_metrics.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
