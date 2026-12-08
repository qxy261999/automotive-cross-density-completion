import argparse, json, random, re, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import trimesh

ROOT = Path(__file__).resolve().parents[2]
FEATURE = ROOT / 'Dataset' / 'Training_data' / 'Feature'
OUT = ROOT / 'experiments' / 'shape_completion'

def load_surface(path, n=1536, seed=0):
    mesh = trimesh.load(path, process=False, force='mesh')
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f'No triangle mesh: {path}')
    # Trimesh 3.x uses NumPy's global RNG for surface sampling.
    np.random.seed(seed)
    pts, _ = trimesh.sample.sample_surface(mesh, n)
    pts = np.asarray(pts, dtype=np.float32)
    # Normalize each vehicle without changing aspect ratio.
    center = (pts.max(0) + pts.min(0)) * 0.5
    scale = np.linalg.norm(pts - center, axis=1).max()
    return (pts-center)/(scale+1e-8)

class Cars(Dataset):
    def __init__(self, files, train):
        self.files, self.train = files, train
        self.targets = [load_surface(p, seed=i) for i,p in enumerate(files)]
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        y = self.targets[i]
        rng = np.random.default_rng(None if self.train else i+991)
        direction = rng.normal(size=3).astype(np.float32); direction /= np.linalg.norm(direction)
        # Simulate a partial scan by retaining one side, then randomly subsample.
        mode = rng.choice(['view','block','sparse']) if self.train else 'view'
        if mode == 'view':
            score = y @ direction
            threshold = np.quantile(score, rng.uniform(0.35,0.65))
            visible = y[score >= threshold]
        elif mode == 'block':
            center=y[rng.integers(len(y))]
            visible=y[np.linalg.norm(y-center,axis=1)>rng.uniform(.25,.45)]
        else:
            visible=y
        if len(visible) < 64: visible = y
        ix = rng.choice(len(visible), 512, replace=len(visible)<512)
        iy = rng.choice(len(y), 1024, replace=False)
        return torch.from_numpy(visible[ix]), torch.from_numpy(y[iy])

class Net(nn.Module):
    def __init__(self, nout=1024):
        super().__init__()
        self.enc=nn.Sequential(nn.Conv1d(3,64,1),nn.BatchNorm1d(64),nn.ReLU(),nn.Conv1d(64,128,1),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,256,1),nn.BatchNorm1d(256),nn.ReLU(),nn.Conv1d(256,512,1),nn.ReLU())
        self.dec=nn.Sequential(nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,2048),nn.ReLU(),nn.Linear(2048,nout*3))
        self.nout=nout
    def forward(self,x):
        h=self.enc(x.transpose(1,2)); g=torch.cat([h.max(-1).values,h.mean(-1)],1)
        return self.dec(g).view(-1,self.nout,3).tanh()

class PCNLite(nn.Module):
    """Coarse-to-fine point completion decoder with learned local folding offsets."""
    def __init__(self,nout=1024):
        super().__init__(); self.nout=nout; self.coarse=256
        self.enc=nn.Sequential(nn.Conv1d(3,64,1),nn.BatchNorm1d(64),nn.ReLU(),nn.Conv1d(64,128,1),nn.BatchNorm1d(128),nn.ReLU(),nn.Conv1d(128,256,1),nn.ReLU())
        self.global_fc=nn.Sequential(nn.Linear(512,512),nn.ReLU(),nn.Linear(512,512),nn.ReLU())
        self.seed=nn.Linear(512,self.coarse*3)
        self.fold=nn.Sequential(nn.Linear(512+3+2,256),nn.ReLU(),nn.Linear(256,128),nn.ReLU(),nn.Linear(128,3))
        t=torch.linspace(-.04,.04,2); grid=torch.stack(torch.meshgrid(t,t,indexing='ij'),-1).reshape(-1,2)
        self.register_buffer('grid',grid)
    def forward(self,x):
        h=self.enc(x.transpose(1,2)); feat=self.global_fc(torch.cat([h.max(-1).values,h.mean(-1)],1))
        coarse=self.seed(feat).view(-1,self.coarse,3).tanh()
        b=coarse.shape[0]; c=coarse[:,:,None,:].expand(-1,-1,4,-1); g=self.grid[None,None].expand(b,self.coarse,-1,-1)
        f=feat[:,None,None,:].expand(-1,self.coarse,4,-1)
        fine=(c+self.fold(torch.cat([f,c,g],-1))*.15).reshape(b,-1,3)
        return fine[:,:self.nout]

class GeometryTransformer(nn.Module):
    """Compact geometry-aware Transformer: local kNN tokens + proxy decoding."""
    def __init__(self,nout=1024):
        super().__init__(); self.nout=nout; self.ntok=256; self.nproxy=256
        self.local=nn.Sequential(nn.Linear(6,96),nn.GELU(),nn.Linear(96,192),nn.GELU())
        layer=nn.TransformerEncoderLayer(d_model=192,nhead=6,dim_feedforward=384,dropout=.05,batch_first=True,norm_first=True)
        self.enc=nn.TransformerEncoder(layer,num_layers=3,enable_nested_tensor=False)
        self.query_proj=nn.Linear(192,192)
        self.cross=nn.MultiheadAttention(192,6,batch_first=True,dropout=.05)
        self.dec=nn.Sequential(nn.Linear(192,192),nn.GELU(),nn.Linear(192,4*3+3))
    def forward(self,x):
        # Deterministic evenly-spaced anchors; local relative coordinates preserve neighborhood shape.
        ids=torch.linspace(0,x.shape[1]-1,self.ntok,device=x.device).long()
        anchors=x[:,ids,:]
        d=torch.cdist(anchors,x); nnids=d.topk(k=16,largest=False).indices
        batch=torch.arange(x.shape[0],device=x.device)[:,None,None]
        neigh=x[batch,nnids]
        rel=neigh-anchors[:,:,None,:]
        token=self.local(torch.cat([rel,anchors[:,:,None,:].expand_as(rel)],-1)).max(2).values
        z=self.enc(token)
        q=self.query_proj(z)
        q=q+self.cross(q,z,z,need_weights=False)[0]
        pred=self.dec(q); coarse=(anchors+pred[...,:3]*.15).clamp(-1,1)
        offsets=pred[...,3:].view(x.shape[0],self.nproxy,4,3)*.06
        fine=(coarse[:,:,None,:]+offsets).reshape(x.shape[0],-1,3)
        return fine[:,:self.nout]

def cd(a,b):
    d=torch.cdist(a,b)
    return d.min(2).values.mean(1).add(d.min(1).values.mean(1))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=25); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--batch',type=int,default=8); ap.add_argument('--model',choices=['pointnet','pcnlite','geomtransformer'],default='pointnet'); args=ap.parse_args()
    torch.manual_seed(17); np.random.seed(17); random.seed(17)
    files=sorted(FEATURE.glob('mesh_*.ply'))
    if args.limit: files=files[:args.limit]
    # Deterministic vehicle-level split.
    n=len(files); ntest=max(10,round(n*.1)); nval=max(10,round(n*.1))
    order=np.random.default_rng(17).permutation(n); teidx=order[:ntest]; validx=order[ntest:ntest+nval]; tridx=order[ntest+nval:]
    tr,va,te=([files[i] for i in idx] for idx in (tridx,validx,teidx))
    train=DataLoader(Cars(tr,True),batch_size=args.batch,shuffle=True,num_workers=0)
    valid=DataLoader(Cars(va,False),batch_size=args.batch,shuffle=False,num_workers=0)
    test=DataLoader(Cars(te,False),batch_size=args.batch,shuffle=False,num_workers=0)
    # Current MPS backend aborts inside Transformer attention on this machine.
    device='cpu' if args.model=='geomtransformer' else ('mps' if torch.backends.mps.is_available() else 'cpu')
    net={'pointnet':Net,'pcnlite':PCNLite,'geomtransformer':GeometryTransformer}[args.model]().to(device); opt=torch.optim.AdamW(net.parameters(),lr=8e-4,weight_decay=1e-5)
    history=[]; started=time.time()
    for epoch in range(1,args.epochs+1):
        net.train(); losses=[]
        for x,y in train:
            x,y=x.to(device),y.to(device); pred=net(x); loss=cd(pred,y).mean()
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        net.eval(); vals=[]
        with torch.no_grad():
            for x,y in valid: vals.extend(cd(net(x.to(device)),y.to(device)).cpu().tolist())
        row={'epoch':epoch,'train_cd':float(np.mean(losses)),'val_cd':float(np.mean(vals))}
        history.append(row)
        print(json.dumps(row),flush=True)
    net.eval(); scores=[]; base=[]
    with torch.no_grad():
        for x,y in test:
            x,y=x.to(device),y.to(device); scores.extend(cd(net(x),y).cpu().tolist()); base.extend(cd(x,y).cpu().tolist())
    result={'device':device,'model':args.model,'split_seed':17,'split':'random-by-mesh-id','n_total':n,'n_train':len(tr),'n_val':len(va),'n_test':len(te),'epochs':args.epochs,'input_corruptions_train':['view','block','sparse'],'history':history,'test_cd':float(np.mean(scores)),'partial_input_cd':float(np.mean(base)),'seconds':round(time.time()-started,1)}
    OUT.mkdir(parents=True,exist_ok=True); (OUT/f'results_{args.model}.json').write_text(json.dumps(result,indent=2))
    torch.save(net.cpu().state_dict(),OUT/f'model_{args.model}.pt')
    print('RESULT',json.dumps({k:v for k,v in result.items() if k!='history'}),flush=True)
if __name__=='__main__': main()
