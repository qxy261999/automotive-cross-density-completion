"""Check candidate-pair surface distances against same-mesh sampling noise."""
import csv, zlib
from pathlib import Path
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from benchmark import FEATURE, OUT

N=65536

def sample_normalized(name):
    path=FEATURE/name;mesh=trimesh.load(path,process=False,force='mesh')
    state=np.random.get_state();np.random.seed(zlib.crc32((name+'|verify').encode()))
    pts,_=trimesh.sample.sample_surface(mesh,N);np.random.set_state(state)
    center=(mesh.bounds[0]+mesh.bounds[1])/2
    radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
    return ((pts-center)/(radius+1e-12)).astype(np.float32)

def symmetric_mean_nn(a,b):
    return .5*(cKDTree(a).query(b,workers=-1)[0].mean()+cKDTree(b).query(a,workers=-1)[0].mean())

def main():
    pairs=list(csv.DictReader((OUT/'mesh_similarity_candidate_pairs.csv').open()))[:30]
    pair_names=sorted({r[k] for r in pairs for k in ['mesh_a','mesh_b']})
    clouds={n:sample_normalized(n) for n in pair_names}
    results=[]
    for r in pairs:
        d=symmetric_mean_nn(clouds[r['mesh_a']],clouds[r['mesh_b']])
        results.append({'mesh_a':r['mesh_a'],'mesh_b':r['mesh_b'],'mean_nn_65536':float(d)})
    # Independent samples from the same surfaces estimate the point-sampling floor.
    self_results=[]
    for name in pair_names[:20]:
        path=FEATURE/name;mesh=trimesh.load(path,process=False,force='mesh')
        center=(mesh.bounds[0]+mesh.bounds[1])/2;radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
        samples=[]
        for rep in [0,1]:
            state=np.random.get_state();np.random.seed(zlib.crc32((name+f'|floor{rep}').encode()))
            p,_=trimesh.sample.sample_surface(mesh,N);np.random.set_state(state)
            samples.append(((p-center)/(radius+1e-12)).astype(np.float32))
        self_results.append(symmetric_mean_nn(*samples))
    with (OUT/'mesh_similarity_resolution_check.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    print(f'top 30 candidate-pair {N}-point mean NN quantiles',np.quantile([r['mean_nn_65536'] for r in results],[0,.1,.5,.9,1]).tolist())
    print('same-mesh independent-sample floor quantiles',np.quantile(self_results,[0,.1,.5,.9,1]).tolist())
    print('nearest candidate pairs:')
    for r in sorted(results,key=lambda x:x['mean_nn_65536'])[:10]:print(r)

if __name__=='__main__':main()
