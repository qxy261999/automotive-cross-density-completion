"""Cross-source sanity test on dense point-only vehicle geometries (no retraining)."""
import csv,zipfile,zlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset
from benchmark import make_partial,PointNet,GeoTransformer,OUT,ROOT
from evaluate_fscore import metrics

class CloudSet(Dataset):
    def __init__(self,files,seed,mode,n_input): self.files=files; self.seed=seed; self.mode=mode; self.n_input=n_input
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        p=self.files[i]
        with zipfile.ZipFile(p) as z:
            key=next(n for n in z.namelist() if '/data/0' in n)
            a=np.frombuffer(z.read(key),dtype='<f4').reshape(-1,3)
        # Source axes are (length,width,height); mesh model frame is (width,height,length).
        a=a[:,[1,2,0]].copy()
        center=(a.max(0)+a.min(0))*.5; radius=np.linalg.norm(a-center,axis=1).max()
        rng=np.random.default_rng(self.seed*100003+i+zlib.crc32(p.name.encode()))
        y=(a-center)/(radius+1e-8)
        y=y[rng.choice(len(y),4096,replace=False)]
        x=make_partial(y,self.mode,self.n_input if self.mode in ('view','sparse') else .25,rng,self.n_input)
        gt=y[rng.choice(len(y),1024,replace=False)]
        return torch.from_numpy(x.astype('float32')),torch.from_numpy(gt.astype('float32'))

def main():
    root=ROOT/'data/pt_clouds'; files=sorted(root.glob('*.pt'))
    # Balanced sample over the eight named geometry configurations.
    groups={}
    for p in files:
        prefix='_'.join(p.stem.split('_')[:-1]); groups.setdefault(prefix,[]).append(p)
    rng=np.random.default_rng(2025); chosen=[]
    for prefix,items in sorted(groups.items()): chosen.extend(rng.choice(items,size=min(20,len(items)),replace=False).tolist())
    rows=[]
    for seed in [17,23,41]:
        models={};devices={}
        for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
            model=cls(); cp=OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt'
            model.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True));model.eval()
            devices[name]='mps' if name=='pointnet' and torch.backends.mps.is_available() else 'cpu';models[name]=model.to(devices[name])
        for mode,n,label in [('view',256,'view1_256'),('view',512,'view1_512'),('sparse',256,'sparse256'),('sparse',512,'sparse512')]:
            ds=CloudSet(chosen,seed,mode,n); loader=DataLoader(ds,batch_size=1,shuffle=False)
            vals={m:[] for m in ['pointnet','geotransformer','routed']}
            with torch.no_grad():
                for x,y in loader:
                    pred={name:net(x.to(devices[name])).cpu() for name,net in models.items()}
                    for name in ['pointnet','geotransformer']: vals[name].append(metrics(pred[name],y)['cd_l1'])
                    gate='geotransformer' if n==256 else 'pointnet'; vals['routed'].append(metrics(pred[gate],y)['cd_l1'])
            for model,scores in vals.items(): rows.append({'seed':seed,'condition':label,'model':model,'n_clouds':len(chosen),'cd_l1':float(np.mean(scores))})
            print(seed,label,{m:round(float(np.mean(v)),5) for m,v in vals.items()},flush=True)
    with open(OUT/'pt_source_transfer.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    print('configurations', {k:len(v) for k,v in groups.items()},'selected',len(chosen))
if __name__=='__main__':main()
