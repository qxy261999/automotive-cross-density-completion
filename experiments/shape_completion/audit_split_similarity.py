"""Screen the mesh corpus for duplicate and highly similar train/test designs."""
import csv, hashlib, json, zlib
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from benchmark import FEATURE, OUT

N_SAMPLE=2048
K_CANDIDATE=15

def descriptor(mesh, pts):
    center=(mesh.bounds[0]+mesh.bounds[1])/2
    radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
    p=(pts-center)/(radius+1e-12)
    ext=np.asarray(mesh.extents)/(radius+1e-12)
    cov=np.cov(p.T); eig=np.sort(np.linalg.eigvalsh(cov))[::-1]
    quant=np.quantile(p,[.05,.1,.25,.5,.75,.9,.95],axis=0).ravel()
    return np.r_[ext,eig,float(mesh.area)/(radius**2+1e-12),
                 float(mesh.volume)/(radius**3+1e-12),quant].astype(float),p.astype(np.float32)

def main():
    files=sorted(FEATURE.glob('mesh_*.ply'))
    names=[]; desc=[]; points=[]; hashes=[]; normalized_vertices=[]
    for path in files:
        mesh=trimesh.load(path,process=False,force='mesh')
        state=np.random.get_state();np.random.seed(zlib.crc32(path.name.encode()))
        pts,_=trimesh.sample.sample_surface(mesh,N_SAMPLE)
        np.random.set_state(state)
        d,p=descriptor(mesh,np.asarray(pts))
        names.append(path.name);desc.append(d);points.append(p)
        # Scale/translation-invariant vertex-cloud fingerprint; rounding only screens exact copies.
        v=np.asarray(mesh.vertices); center=(mesh.bounds[0]+mesh.bounds[1])/2
        radius=np.linalg.norm(v-center,axis=1).max();vn=np.round((v-center)/(radius+1e-12),5)
        order=np.lexsort((vn[:,2],vn[:,1],vn[:,0]))
        vh=hashlib.sha256(np.ascontiguousarray(vn[order]).tobytes()).hexdigest()
        hashes.append(vh);normalized_vertices.append(vn.astype(np.float32))
    desc=np.asarray(desc);points=np.asarray(points)
    z=(desc-desc.mean(0))/(desc.std(0)+1e-8)
    dd=cdist(z,z);np.fill_diagonal(dd,np.inf)
    pairs=set()
    for i in range(len(names)):
        for j in np.argsort(dd[i])[:K_CANDIDATE]:pairs.add((min(i,int(j)),max(i,int(j))))
    trees=[cKDTree(p) for p in points]
    scored=[]
    for i,j in sorted(pairs):
        d1=trees[j].query(points[i],k=1,workers=-1)[0].mean()
        d2=trees[i].query(points[j],k=1,workers=-1)[0].mean()
        vd=np.linalg.norm(normalized_vertices[i]-normalized_vertices[j],axis=1)
        scored.append({'mesh_a':names[i],'mesh_b':names[j],
                       'descriptor_distance':float(dd[i,j]),
                       'symmetric_chamfer_l1_normalized':float(d1+d2),
                       'symmetric_mean_nn_normalized':float((d1+d2)/2),
                       'vertex_correspondence_rms':float(np.sqrt(np.mean(vd**2))),
                       'vertex_correspondence_p95':float(np.quantile(vd,.95)),
                       'vertex_correspondence_max':float(vd.max())})
    with (OUT/'mesh_similarity_candidate_pairs.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=scored[0].keys());w.writeheader();w.writerows(sorted(scored,key=lambda r:r['symmetric_chamfer_l1_normalized']))
    hash_groups={}
    for n,h in zip(names,hashes):hash_groups.setdefault(h,[]).append(n)
    exact=[g for g in hash_groups.values() if len(g)>1]

    cross=[]; within=[]
    for seed in [17,23,41]:
        sp=json.loads((OUT/f'split_seed{seed}.json').read_text())
        train=set(sp['train']);test=set(sp['test'])
        ranks=[]
        for r in scored:
            a,b=r['mesh_a'],r['mesh_b']
            if (a in train and b in test) or (b in train and a in test):cross.append((seed,r))
            if a in train and b in train:within.append((seed,r))
        # For every test design, get the nearest training candidate among screened pairs.
        for m in test:
            candidates=[r for r in scored if (r['mesh_a']==m and r['mesh_b'] in train) or (r['mesh_b']==m and r['mesh_a'] in train)]
            if candidates:
                best=min(candidates,key=lambda r:r['symmetric_chamfer_l1_normalized'])
                ranks.append(best['symmetric_chamfer_l1_normalized'])
        np.save(OUT/f'nearest_train_similarity_seed{seed}.npy',np.asarray(ranks,dtype=np.float32))
    thresholds=[.001,.005,.01,.02]
    leakage={}
    for seed in [17,23,41]:
        sp=json.loads((OUT/f'split_seed{seed}.json').read_text());train=set(sp['train']);test=set(sp['test'])
        leakage[str(seed)]={}
        for t in thresholds:
            hit=[]
            for r in scored:
                a,b=r['mesh_a'],r['mesh_b']
                if r['vertex_correspondence_rms']<t and ((a in train and b in test) or (b in train and a in test)):
                    hit.append(r)
            leakage[str(seed)][str(t)]={'cross_split_pair_count':len(hit),
                'test_vehicles_involved':len({r['mesh_b'] if r['mesh_b'] in test else r['mesh_a'] for r in hit}),
                'examples':hit[:10]}
    summary={'n_meshes':len(names),'n_descriptor_candidate_pairs':len(scored),'n_normalized_vertex_cloud_duplicate_groups':len(exact),
             'duplicate_groups':exact,
             'candidate_symmetric_chamfer_quantiles':{str(q):float(np.quantile([r['symmetric_chamfer_l1_normalized'] for r in scored],q)) for q in [.01,.05,.1,.5]},
             'candidate_correspondence_rms_threshold_counts':{str(t):sum(r['vertex_correspondence_rms']<t for r in scored) for t in thresholds},
             'cross_split_near_duplicate_counts_by_seed':leakage,
             'top_20_candidate_pairs':sorted(scored,key=lambda r:r['symmetric_chamfer_l1_normalized'])[:20],
             'candidate_threshold_counts':{str(t):sum(r['symmetric_chamfer_l1_normalized']<t for r in scored) for t in [.005,.01,.02,.05]}}
    (OUT/'mesh_similarity_audit_summary.json').write_text(json.dumps(summary,indent=2))
    print('meshes',len(names),'candidate pairs',len(scored),'near-exact vertex-cloud groups',len(exact))
    print('candidate Chamfer-L1 quantiles',summary['candidate_symmetric_chamfer_quantiles'])
    print('candidate threshold counts',summary['candidate_threshold_counts'])
    print('vertex-correspondence RMS threshold counts',summary['candidate_correspondence_rms_threshold_counts'])
    print('cross-split possible near duplicates:')
    for seed,values in leakage.items():print(seed,{t:{k:v for k,v in d.items() if k!='examples'} for t,d in values.items()})
    print('closest candidate pairs:')
    for r in sorted(scored,key=lambda r:r['symmetric_chamfer_l1_normalized'])[:10]: print(r)
    for seed in [17,23,41]:
        a=np.load(OUT/f'nearest_train_similarity_seed{seed}.npy')
        print('seed',seed,'test meshes with screened train neighbor',len(a),'nearest-distance q',np.quantile(a,[0,.1,.5,.9,1]).tolist())

if __name__=='__main__':main()
