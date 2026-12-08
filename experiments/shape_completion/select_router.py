"""Select the point-count routing rule using validation meshes only."""
import csv,json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet,PointNet,GeoTransformer,OUT,ROOT,FEATURE
from evaluate_fscore import metrics,conditions

def main():
    rows=[]
    for seed in [17,23,41]:
        manifest=json.loads((OUT/f'split_seed{seed}.json').read_text())
        byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
        files=[byname[n] for n in manifest['val']]
        models={};devices={}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            net=cls(); cp=OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True));net.eval()
            devices[name]='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu';models[name]=net.to(devices[name])
        for mode,sev,label in conditions:
            ds=MeshSet(files,False,seed,mode,sev); loader=DataLoader(ds,batch_size=1,shuffle=False)
            acc={n:[] for n in ['pointnet','geotransformer']}
            with torch.no_grad():
                for x,y in loader:
                    for name,net in models.items(): acc[name].append(metrics(net(x.to(devices[name])).cpu(),y)['cd_l1'])
            for name in acc: rows.append({'seed':seed,'condition':label,'n_input':sev if mode in ('view','sparse') else 512,'model':name,'cd_l1':float(np.mean(acc[name]))})
    with open(OUT/'validation_router_selection.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    # Rule selected only from validation: choose best architecture per observed point-count band.
    groups={n:{} for n in [256,512,1024]}
    for n in groups:
        for model in ['pointnet','geotransformer']:
            vals=[r['cd_l1'] for r in rows if r['n_input']==n and r['model']==model]
            groups[n][model]=float(np.mean(vals))
    rule={str(n):min(v,key=v.get) for n,v in groups.items()}
    result={'validation_mean_cd_by_input_count':groups,'selected_rule':rule}
    (OUT/'router_validation_selection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
