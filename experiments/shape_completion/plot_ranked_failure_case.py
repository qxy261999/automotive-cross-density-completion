"""Visualize the highest-ranked held-out failure case."""
import csv, json
from pathlib import Path
import numpy as np
import torch
import trimesh
import matplotlib.pyplot as plt
from plot_style import ERROR_CMAP, set_publication_style
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE, OUT

MESH='mesh_552.ply'
CONDITION='view1_256'

def main():
    set_publication_style()
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    SEED=next(seed for seed in [17,23,41] if MESH in json.loads((OUT/f'split_seed{seed}.json').read_text())['test'])
    split=json.loads((OUT/f'split_seed{SEED}.json').read_text())
    files=[byname[n] for n in split['test']]
    idx=[p.name for p in files].index(MESH)
    ds=MeshSet(files,False,SEED,'view',256,view_direction=[0,0,1])
    x,y=ds[idx]
    models=[]
    for name,cls,ckpt in [
        ('PointNet',PointNet,OUT/f'benchmark_v3_zbuf_pointnet_seed{SEED}_ep20.pt'),
        ('Geometry Transformer',GeoTransformer,OUT/f'benchmark_v3_zbuf_geotransformer_seed{SEED}_ep20.pt'),
        ('Transformer without relative geometry',lambda:GeoTransformer(use_relative=False),OUT/f'geometry_norel_seed{SEED}_ep20.pt')]:
        net=cls();net.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True));net.eval();models.append((name,net))
    mesh=trimesh.load(byname[MESH],process=False,force='mesh')
    center=((mesh.bounds[0]+mesh.bounds[1])/2).astype(np.float32)
    radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
    panels=[('Observed input',x.numpy(),False)]
    with torch.no_grad():
        for name,net in models:
            panels.append((name,net(x[None]).squeeze(0).numpy(),False))
    panels.append(('Reference surface',y.numpy(),True))
    fig,axes=plt.subplots(1,len(panels),figsize=(17,3.7),squeeze=False)
    vmax=.08
    for ax,(name,pts,is_reference) in zip(axes[0],panels):
        if is_reference:
            ax.scatter(pts[:,2],pts[:,1],c='#9299a1',s=7,alpha=.85,linewidths=0)
        else:
            raw=pts*radius+center
            _,dist,_=trimesh.proximity.closest_point(mesh,raw)
            ax.scatter(pts[:,2],pts[:,1],c=dist,s=7,cmap=ERROR_CMAP,vmin=0,vmax=vmax,linewidths=0)
        ax.set_xlim(-1.02,1.02);ax.set_ylim(-.34,.34);ax.set_aspect('equal',adjustable='box')
        ax.set_xticks([]);ax.set_yticks([])
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(name,fontsize=10,pad=8,weight='bold')
    fig.suptitle(f'Ranked failure case: {MESH} | single-view input (256 points)',fontsize=14,y=1.02)
    cax=fig.add_axes([.31,.05,.38,.045])
    sm=ScalarMappable(norm=Normalize(0,vmax),cmap=ERROR_CMAP)
    cb=fig.colorbar(sm,cax=cax,orientation='horizontal',ticks=[0,.02,.04,.06,.08],extend='max')
    cb.set_label('3D distance to reference mesh (native PLY units)')
    cb.ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    fig.text(.5,.145,'Longitudinal coordinate (normalized)',ha='center',fontsize=9)
    fig.subplots_adjust(left=.025,right=.995,top=.78,bottom=.24,wspace=.035)
    out=OUT/'figures_final'/'ranked_failure_case_visual.png';fig.savefig(out,dpi=260,bbox_inches='tight');print(out)
    rec=next(r for r in csv.DictReader((OUT/'per_mesh_error_analysis.csv').open()) if r['mesh']==MESH and r['condition']==CONDITION)
    print('aligned per-mesh CD-L1:',{k:rec[k+'_cd_l1'] for k in ['input','pointnet','geotransformer','routed','transformer_no_relative']})

if __name__=='__main__':main()
