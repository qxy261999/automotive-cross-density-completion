import json, csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet, PointNet, GeoTransformer, chamfer, FEATURE, OUT

conditions=[('view',256,'view1_256'),('view',512,'view1_512'),('view',1024,'view1_1024'),('block',.1,'block10'),('block',.25,'block25'),('block',.4,'block40'),('sparse',256,'sparse256'),('sparse',512,'sparse512'),('sparse',1024,'sparse1024')]

def metrics(a,b):
    d=torch.cdist(a,b)
    ab=d.min(2).values; ba=d.min(1).values
    cd=(ab.mean()+ba.mean()).item()
    out={'cd_l1':cd}
    for thr in [.02,.05]:
        p=(ab<thr).float().mean().item(); r=(ba<thr).float().mean().item()
        out[f'fscore_{thr:.2f}']=2*p*r/(p+r+1e-12)
    return out

def main():
    rows=[]; seeds=[17,23,41]
    for seed in seeds:
        split=json.loads((OUT/f'split_seed{seed}.json').read_text())
        files={p.name:p for p in sorted(FEATURE.glob('mesh_*.ply'))}
        testfiles=[files[n] for n in split['test']]
        nets={}; devices={}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            model=cls()
            cp=OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True)); model.eval()
            devices[name]='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu'
            nets[name]=model.to(devices[name])
        for mode,sev,label in conditions:
            ds=MeshSet(testfiles,False,seed,mode,sev); loader=DataLoader(ds,batch_size=1,shuffle=False)
            metrics_by={k:[] for k in ['pointnet','geotransformer','routed','input']}
            with torch.no_grad():
                for x,y in loader:
                    metrics_by['input'].append(metrics(x,y))
                    vals={}
                    for name,model in nets.items():
                        vals[name]=model(x.to(devices[name])).cpu()
                        metrics_by[name].append(metrics(vals[name],y))
                    gate='geotransformer' if x.shape[1]<=256 else 'pointnet'
                    metrics_by['routed'].append(metrics(vals[gate],y))
            for name,vals in metrics_by.items():
                row={'seed':seed,'condition':label,'model':name}
                row.update({k:float(np.mean([x[k] for x in vals])) for k in vals[0]})
                rows.append(row); print(row,flush=True)
    with open(OUT/'multiseed_metrics.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    agg=[]
    for cond in [c[2] for c in conditions]:
        for model in ['input','pointnet','geotransformer','routed']:
            sub=[r for r in rows if r['condition']==cond and r['model']==model]
            agg.append({'condition':cond,'model':model,**{m+'_mean':float(np.mean([r[m] for r in sub])) for m in ['cd_l1','fscore_0.02','fscore_0.05']},**{m+'_sd':float(np.std([r[m] for r in sub],ddof=1)) for m in ['cd_l1','fscore_0.02','fscore_0.05']}})
    with open(OUT/'multiseed_metrics_summary.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=agg[0].keys());w.writeheader();w.writerows(agg)
if __name__=='__main__': main()
