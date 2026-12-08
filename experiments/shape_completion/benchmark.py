"""Repeatable completion benchmark for vehicle meshes.

Models: PointNet baseline and a compact locally implemented geometry-aware Transformer.
"""
import argparse, json, random, time, zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import trimesh

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'experiments/shape_completion'
FEATURE=ROOT/'Dataset/Training_data/Feature'

def sample_mesh(path, n=4096, seed=0):
    mesh=trimesh.load(path,process=False,force='mesh')
    state=np.random.get_state(); np.random.seed(seed)
    pts,_=trimesh.sample.sample_surface(mesh,n)
    np.random.set_state(state)
    pts=np.asarray(pts,dtype=np.float32)
    center=(mesh.bounds[0]+mesh.bounds[1]).astype(np.float32)/2
    radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
    return ((pts-center)/(radius+1e-8)).astype(np.float32)

def make_partial(y, mode, severity, rng, n_input=512, view_direction=None):
    if mode=='view':
        d=(rng.normal(size=3).astype(np.float32) if view_direction is None else np.asarray(view_direction,dtype=np.float32))
        d/=np.linalg.norm(d)+1e-9
        up=np.array([0.,1.,0.],dtype=np.float32)
        if abs(float(d@up))>.95: up=np.array([1.,0.,0.],dtype=np.float32)
        u=np.cross(d,up); u/=np.linalg.norm(u)+1e-9; v=np.cross(d,u)
        pu=y@u; pv=y@v; depth=y@d; res=64
        col=np.clip(((pu-pu.min())/(np.ptp(pu)+1e-9)*res).astype(np.int32),0,res-1)
        row=np.clip(((pv-pv.min())/(np.ptp(pv)+1e-9)*res).astype(np.int32),0,res-1)
        key=row*res+col; order=np.argsort(-depth,kind='stable')
        _,first=np.unique(key[order],return_index=True)
        visible=y[order[np.sort(first)]]
    elif mode=='block':
        c=y[rng.integers(len(y))]; dist=np.linalg.norm(y-c,axis=1)
        visible=y[dist>=np.quantile(dist,severity)]
    elif mode=='sparse':
        visible=y[rng.choice(len(y),min(int(severity),len(y)),replace=False)]
    else: raise ValueError(mode)
    if len(visible)<16: visible=y
    replace=len(visible)<n_input
    return visible[rng.choice(len(visible),n_input,replace=replace)]

class MeshSet(Dataset):
    def __init__(self, files, train, seed, eval_mode='view', severity=512, view_direction=None):
        self.files=files; self.train=train; self.seed=seed; self.eval_mode=eval_mode; self.severity=severity; self.view_direction=view_direction
        self.full=[sample_mesh(p,4096,zlib.crc32(p.name.encode())) for p in files]
    def __len__(self): return len(self.files)
    def __getitem__(self,i):
        y=self.full[i]; rng=np.random.default_rng(self.seed*1000003+i+(random.randrange(10**9) if self.train else 0))
        if self.train:
            mode=rng.choice(['view','block','sparse']); severity=rng.choice([.1,.25,.4]) if mode=='block' else int(rng.choice([256,512,1024]))
            x=make_partial(y,mode,severity,rng,512)
        else:
            mode=self.eval_mode; severity=self.severity
            n_input=int(severity) if mode in ('sparse','view') else 512
            x=make_partial(y,mode,severity,rng,n_input,view_direction=self.view_direction)
        target=y[rng.choice(len(y),1024,replace=False)]
        return torch.from_numpy(x),torch.from_numpy(target)

class PointNet(nn.Module):
    def __init__(self,nout=1024):
        super().__init__(); self.nout=nout
        self.enc=nn.Sequential(nn.Conv1d(3,64,1),nn.BatchNorm1d(64),nn.ReLU(),nn.Conv1d(64,128,1),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,256,1),nn.BatchNorm1d(256),nn.ReLU(),nn.Conv1d(256,512,1),nn.ReLU())
        self.dec=nn.Sequential(nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,2048),nn.ReLU(),nn.Linear(2048,nout*3))
    def forward(self,x):
        h=self.enc(x.transpose(1,2)); g=torch.cat([h.max(-1).values,h.mean(-1)],1)
        missing=self.dec(g).view(-1,self.nout,3).tanh()
        keep=min(x.shape[1],self.nout)
        return torch.cat([x[:,:keep],missing[:,:self.nout-keep]],1)

class GeoTransformer(nn.Module):
    def __init__(self,nout=1024,use_relative=True):
        super().__init__(); self.nout=nout; self.ntok=128; self.use_relative=use_relative
        self.local=nn.Sequential(nn.Linear(6,96),nn.GELU(),nn.Linear(96,192),nn.GELU())
        layer=nn.TransformerEncoderLayer(d_model=192,nhead=6,dim_feedforward=384,dropout=.05,batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,3,enable_nested_tensor=False)
        self.query_proj=nn.Linear(192,192); self.cross=nn.MultiheadAttention(192,6,batch_first=True,dropout=.05)
        self.dec=nn.Sequential(nn.Linear(192,192),nn.GELU(),nn.Linear(192,15))
    def forward(self,x):
        # Farthest point sampling gives spatially distributed local geometry tokens.
        b,n,_=x.shape; anchors=x[:,torch.linspace(0,n-1,self.ntok,device=x.device).long()]
        near=torch.cdist(anchors,x).topk(16,largest=False).indices
        batch=torch.arange(b,device=x.device)[:,None,None]; neigh=x[batch,near]
        rel=neigh-anchors[:,:,None,:] if self.use_relative else torch.zeros_like(neigh)
        t=self.local(torch.cat([rel,anchors[:,:,None,:].expand_as(rel)],-1)).max(2).values
        z=self.enc(t); q=self.query_proj(z); q=q+self.cross(q,z,z,need_weights=False)[0]
        p=self.dec(q).view(b,self.ntok,5,3)
        coarse=(anchors+p[:,:,0]*.15).clamp(-1,1)
        fine=coarse[:,:,None,:]+p[:,:,1:]*.06
        missing=fine.reshape(b,-1,3)[:,:self.nout]
        keep=min(x.shape[1],self.nout)
        return torch.cat([x[:,:keep],missing[:,:self.nout-keep]],1)

def chamfer(a,b):
    d=torch.cdist(a,b); return d.min(2).values.mean(1)+d.min(1).values.mean(1)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',choices=['pointnet','geotransformer'],required=True); ap.add_argument('--seed',type=int,default=17); ap.add_argument('--epochs',type=int,default=20); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--split-manifest',default=''); ap.add_argument('--tag',default='v3_zbuf'); args=ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    files=sorted(FEATURE.glob('mesh_*.ply'))
    if args.limit: files=files[:args.limit]
    if args.split_manifest:
        manifest=json.loads(Path(args.split_manifest).read_text())
        index={p.name:i for i,p in enumerate(files)}
        ids={k:np.asarray([index[n] for n in manifest[k]],dtype=int) for k in ['train','val','test']}
    else:
        order=np.random.default_rng(args.seed).permutation(len(files)); nt=round(.1*len(files)); nv=nt
        ids={'test':order[:nt],'val':order[nt:nt+nv],'train':order[nt+nv:]}
    sets={k:MeshSet([files[i] for i in v], k=='train', args.seed) for k,v in ids.items()}
    loaders={k:DataLoader(v,batch_size=args.batch if k!='test' else 1,shuffle=k=='train',num_workers=0) for k,v in sets.items()}
    device='cpu' if args.model=='geotransformer' else ('mps' if torch.backends.mps.is_available() else 'cpu')
    model=(PointNet if args.model=='pointnet' else GeoTransformer)().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-5); history=[]; t0=time.time(); best=float('inf'); best_state=None
    for ep in range(1,args.epochs+1):
        model.train(); losses=[]
        for x,y in loaders['train']:
            x,y=x.to(device),y.to(device); loss=chamfer(model(x),y).mean(); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        model.eval(); vals=[]
        with torch.no_grad():
            for x,y in loaders['val']: vals.extend(chamfer(model(x.to(device)),y.to(device)).cpu().tolist())
        val=float(np.mean(vals)); history.append({'epoch':ep,'train_cd':float(np.mean(losses)),'val_cd':val}); print(json.dumps(history[-1]),flush=True)
        if val<best: best=val; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval(); test_scores={}
    with torch.no_grad():
        for mode,severity,label in [('view',256,'view1_256'),('view',512,'view1_512'),('view',1024,'view1_1024'),('block',.1,'block10'),('block',.25,'block25'),('block',.4,'block40'),('sparse',256,'sparse256'),('sparse',512,'sparse512'),('sparse',1024,'sparse1024')]:
            ds=MeshSet([files[i] for i in ids['test']],False,args.seed,mode,severity)
            loader=DataLoader(ds,batch_size=1,shuffle=False,num_workers=0); vals=[]; baselines=[]
            for x,y in loader:
                x,y=x.to(device),y.to(device); vals.extend(chamfer(model(x),y).cpu().tolist()); baselines.extend(chamfer(x,y).cpu().tolist())
            test_scores[label]={'model_cd':float(np.mean(vals)),'partial_cd':float(np.mean(baselines))}
            print('TEST',label,json.dumps(test_scores[label]),flush=True)
    result={'model':args.model,'seed':args.seed,'device':device,'epochs':args.epochs,'split_tag':args.tag,'split_manifest':args.split_manifest or 'random mesh split','best_epoch':int(np.argmin([r['val_cd'] for r in history])+1),'best_val_cd':best,'test_conditions':test_scores,'n_train':len(sets['train']),'n_val':len(sets['val']),'n_test':len(sets['test']),'history':history,'seconds':round(time.time()-t0,1)}
    OUT.mkdir(exist_ok=True,parents=True); tag=f"{args.tag}_{args.model}_seed{args.seed}_ep{args.epochs}"
    path=OUT/f"benchmark_{tag}.json"; path.write_text(json.dumps(result,indent=2)); torch.save(best_state,OUT/f"benchmark_{tag}.pt")
    if not args.split_manifest:
        (OUT/f"split_seed{args.seed}.json").write_text(json.dumps({k:[files[i].name for i in v] for k,v in ids.items()},indent=2))
    print('RESULT',json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
if __name__=='__main__': main()
