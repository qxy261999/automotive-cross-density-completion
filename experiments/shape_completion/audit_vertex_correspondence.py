"""Exhaustively compare all mesh pairs using the shared vertex indexing."""
import csv,json
from pathlib import Path
import numpy as np
import trimesh
from benchmark import FEATURE,OUT

THRESHOLDS=[.001,.005,.01,.02]

def main():
    files=sorted(FEATURE.glob('mesh_*.ply')); names=[]; vv=[]
    for p in files:
        m=trimesh.load(p,process=False,force='mesh');v=np.asarray(m.vertices,dtype=np.float64)
        center=(m.bounds[0]+m.bounds[1])/2;radius=np.linalg.norm(v-center,axis=1).max()
        vv.append(((v-center)/(radius+1e-12)).reshape(-1));names.append(p.name)
    shapes={len(v) for v in vv}
    if len(shapes)!=1:raise ValueError('The vehicle meshes do not share a common vertex count.')
    matrix=np.asarray(vv);norm=(matrix*matrix).sum(1)
    d2=(norm[:,None]+norm[None,:]-2*(matrix@matrix.T))/ (len(matrix[0])//3)
    d=np.sqrt(np.maximum(d2,0));np.fill_diagonal(d,np.inf)
    ii,jj=np.triu_indices(len(names),1);flat=d[ii,jj]
    order=np.argsort(flat)
    summary={'n_meshes':len(names),'n_all_pairs':len(flat),'threshold_counts':{},'nearest_pairs':[],'cross_split':{}}
    for t in THRESHOLDS:
        ix=np.where(flat<t)[0];summary['threshold_counts'][str(t)]=len(ix)
        pairs=[]
        for k in ix:
            i,j=int(ii[k]),int(jj[k]);pairs.append({'mesh_a':names[i],'mesh_b':names[j],'vertex_correspondence_rms':float(flat[k])})
        pairs.sort(key=lambda r:r['vertex_correspondence_rms'])
        if t==.02:
            with (OUT/'mesh_vertex_correspondence_pairs.csv').open('w') as f:
                w=csv.DictWriter(f,fieldnames=['mesh_a','mesh_b','vertex_correspondence_rms']);w.writeheader();w.writerows(pairs)
        for seed in [17,23,41]:
            sp=json.loads((OUT/f'split_seed{seed}.json').read_text());tr=set(sp['train']);te=set(sp['test'])
            cross=[r for r in pairs if (r['mesh_a'] in tr and r['mesh_b'] in te) or (r['mesh_b'] in tr and r['mesh_a'] in te)]
            summary['cross_split'].setdefault(str(seed),{})[str(t)]={'pair_count':len(cross),
                'test_mesh_count':len({r['mesh_b'] if r['mesh_b'] in te else r['mesh_a'] for r in cross}),
                'pairs':cross[:20]}
    for k in order[:30]:
        i,j=int(ii[k]),int(jj[k]);summary['nearest_pairs'].append({'mesh_a':names[i],'mesh_b':names[j],'vertex_correspondence_rms':float(flat[k])})
    (OUT/'mesh_vertex_correspondence_summary.json').write_text(json.dumps(summary,indent=2))
    print('all unique mesh pairs',len(flat),'threshold counts',summary['threshold_counts'])
    for seed,dct in summary['cross_split'].items():print('seed',seed,{t:{k:v for k,v in x.items() if k!='pairs'} for t,x in dct.items()})
    print('30 closest aligned-vertex pairs:')
    for r in summary['nearest_pairs'][:15]:print(r)

if __name__=='__main__':main()
