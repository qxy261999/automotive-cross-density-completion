"""Render point-to-mesh error maps for representative held-out cases."""
import json, zlib
from pathlib import Path
import numpy as np
import torch
import trimesh
import matplotlib.pyplot as plt
from plot_style import ERROR_CMAP, set_publication_style
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from benchmark import MeshSet, PointNet, GeoTransformer, FEATURE, OUT

def main():
    set_publication_style()
    seed=17
    split=json.loads((OUT/f'split_seed{seed}.json').read_text())
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    files=[byname[n] for n in split['test']]
    cases=[('view',256,'Front view, 256 points',[0,0,1]),
           ('view',256,'Side view, 256 points',[1,0,0]),
           ('block',.40,'Local patch removed, 40%',None)]
    nets={}
    for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
        net=cls();net.load_state_dict(torch.load(OUT/f'benchmark_v3_zbuf_{name}_seed{seed}_ep20.pt',map_location='cpu',weights_only=True));net.eval();nets[name]=net
    cols=['Observed input','PointNet','Geometry Transformer','Reference surface']
    # A side projection matches the vehicle's long, low profile to the panel shape and removes
    # the empty 3D bounding-box margins while keeping the point-to-mesh errors in 3D.
    fig,axes=plt.subplots(3,4,figsize=(18,5.2),squeeze=False)
    # Fixed scale across all panels; values above the upper limit are shown with an extension.
    vmax=.08
    sc=None
    for row,(mode,severity,title,direction) in enumerate(cases):
        ds=MeshSet(files,False,seed,mode,severity,view_direction=direction)
        x,y=ds[9]
        path=files[9]
        mesh=trimesh.load(path,process=False,force='mesh')
        center=((mesh.bounds[0]+mesh.bounds[1])/2).astype(np.float32)
        radius=np.linalg.norm(np.asarray(mesh.vertices)-center,axis=1).max()
        values={'Observed input':x.numpy()}
        with torch.no_grad():
            values['PointNet']=nets['pointnet'](x[None]).squeeze(0).numpy()
            values['Geometry Transformer']=nets['geotransformer'](x[None]).squeeze(0).numpy()
        values['Reference surface']=y.numpy()
        for col,name in enumerate(cols):
            ax=axes[row,col]
            pts=values[name]
            if name=='Reference surface':
                ax.scatter(pts[:,2],pts[:,1],c='#9299a1',s=6,alpha=.8,linewidths=0)
            else:
                pts_raw=pts*radius+center
                _,dist,_=trimesh.proximity.closest_point(mesh,pts_raw)
                sc=ax.scatter(pts[:,2],pts[:,1],c=dist,s=7,cmap=ERROR_CMAP,vmin=0,vmax=vmax,linewidths=0)
            ax.set_xlim(-1.02,1.02);ax.set_ylim(-.34,.34);ax.set_aspect('equal',adjustable='box')
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row==0: ax.set_title(name,fontsize=11,pad=7,weight='bold')
            if col==0: pass
    fig.suptitle('Side projection of 3D point-to-mesh error on held-out vehicle geometry',fontsize=15,y=.975)
    # A separate colorbar axis keeps Matplotlib from shrinking all point-cloud panels.
    cax=fig.add_axes([.30,.055,.40,.035])
    sm=ScalarMappable(norm=Normalize(0,vmax),cmap=ERROR_CMAP)
    cbar=fig.colorbar(sm,cax=cax,orientation='horizontal',ticks=[0,.02,.04,.06,.08],extend='max')
    cbar.set_label('Distance to reference mesh (native PLY units)',labelpad=5)
    cbar.ax.xaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    fig.subplots_adjust(left=.12,right=.995,top=.82,bottom=.17,wspace=.015,hspace=.02)
    for ypos,(_,_,title,_) in zip([.71,.495,.28],cases):
        fig.text(.012,ypos,title,ha='left',va='center',fontsize=9)
    out=OUT/'figures_final'/'mesh_error_examples.png';fig.savefig(out,dpi=240,bbox_inches='tight');print(out)

if __name__=='__main__':main()
