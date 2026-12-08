"""Train/test a matched geometry-transformer ablation without relative coordinates."""
import json, random, time, csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from benchmark import MeshSet, GeoTransformer, FEATURE, OUT, chamfer
from evaluate_fscore import conditions, metrics

SEEDS=[17,23,41]

def main():
    all_rows=[]
    for seed in SEEDS:
        torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
        files=sorted(FEATURE.glob('mesh_*.ply'))
        manifest=json.loads((OUT/f'split_seed{seed}.json').read_text())
        lookup={p.name:p for p in files}
        sets={k:MeshSet([lookup[n] for n in manifest[k]],k=='train',seed) for k in ['train','val','test']}
        loaders={k:DataLoader(v,batch_size=8 if k!='test' else 1,shuffle=k=='train',num_workers=0) for k,v in sets.items()}
        model=GeoTransformer(use_relative=False).cpu()
        opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-5)
        best=float('inf');best_state=None;history=[];t0=time.time()
        for epoch in range(1,21):
            model.train(); train_losses=[]
            for x,y in loaders['train']:
                loss=chamfer(model(x),y).mean();opt.zero_grad();loss.backward();opt.step();train_losses.append(float(loss.item()))
            model.eval();val_losses=[]
            with torch.no_grad():
                for x,y in loaders['val']:val_losses.extend(chamfer(model(x),y).tolist())
            val=float(np.mean(val_losses));history.append({'epoch':epoch,'train_cd':float(np.mean(train_losses)),'val_cd':val})
            print({'seed':seed,**history[-1]},flush=True)
            if val<best:
                best=val;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state);model.eval()
        tag=f'geometry_norel_seed{seed}_ep20'
        torch.save(best_state,OUT/f'{tag}.pt')
        (OUT/f'{tag}.json').write_text(json.dumps({'seed':seed,'best_val_cd':best,'best_epoch':int(np.argmin([h['val_cd'] for h in history])+1),'seconds':round(time.time()-t0,1),'history':history},indent=2))
        with torch.no_grad():
            for mode,sev,label in conditions:
                ds=MeshSet([lookup[n] for n in manifest['test']],False,seed,mode,sev)
                loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0)
                per_mesh=[]
                for (x,y),meshname in zip(loader,manifest['test']):
                    pred=model(x);m=metrics(pred,y)
                    all_rows.append({'seed':seed,'mesh':meshname,'condition':label,'model':'transformer_no_relative',**m})
                    per_mesh.append(m['cd_l1'])
                print({'seed':seed,'condition':label,'cd_l1':float(np.mean(per_mesh))},flush=True)
    with (OUT/'geometry_ablation_per_mesh.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0].keys());w.writeheader();w.writerows(all_rows)
    summary=[]
    for condition in [x[2] for x in conditions]:
        part=[r for r in all_rows if r['condition']==condition]
        summary.append({'condition':condition,'model':'transformer_no_relative',**{k+'_mean':float(np.mean([r[k] for r in part])) for k in ['cd_l1','fscore_0.02','fscore_0.05']},
                        **{k+'_sd':float(np.std([np.mean([r[k] for r in part if r['seed']==s]) for s in SEEDS],ddof=1)) for k in ['cd_l1','fscore_0.02','fscore_0.05']}})
    with (OUT/'geometry_ablation_summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)

if __name__=='__main__':main()
