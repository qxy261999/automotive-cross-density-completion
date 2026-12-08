import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from plot_style import SHAPE_CMAP, set_publication_style
from benchmark import MeshSet, PointNet, GeoTransformer, OUT, FEATURE


def main():
    set_publication_style()
    split=json.loads((OUT/'split_seed17.json').read_text())
    byname={p.name:p for p in FEATURE.glob('mesh_*.ply')}
    files=[byname[n] for n in split['test']]
    nets={}
    for name,cls in [('pointnet',PointNet),('geotransformer',GeoTransformer)]:
        m=cls();m.load_state_dict(torch.load(OUT/f'benchmark_v3_zbuf_{name}_seed17_ep20.pt',map_location='cpu',weights_only=True));m.eval();nets[name]=m
    conditions=[('view',256,'Single-view scan, 256 points'),('sparse',256,'Sparse sample, 256 points'),('block',.4,'Local patch removed, 40%')]
    fig,axes=plt.subplots(3,4,figsize=(13.2,4.5),squeeze=False)
    colnames=['Observed input','PointNet','Geometry Transformer','Reference surface']
    for row,(mode,sev,title) in enumerate(conditions):
        ds=MeshSet(files,False,17,mode,sev); x,y=ds[9]; x=x[None]; y=y[None]
        with torch.no_grad(): pred={n:m(x).squeeze(0).numpy() for n,m in nets.items()}
        vals=[x.squeeze(0).numpy(),pred['pointnet'],pred['geotransformer'],y.squeeze(0).numpy()]
        for col,a in enumerate(vals):
            ax=axes[row,col]
            ax.scatter(a[:,2],a[:,1],s=5,c=a[:,1],cmap=SHAPE_CMAP,vmin=-1,vmax=1,linewidths=0,alpha=.88)
            ax.set_xlim(-1.02,1.02);ax.set_ylim(-.34,.34);ax.set_aspect('equal',adjustable='box')
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
            if row==0: ax.set_title(colnames[col],fontsize=9,pad=7,weight='medium')
            if col==0: ax.set_ylabel(title,rotation=0,ha='right',va='center',labelpad=14,fontsize=8.5)
    fig.suptitle('Automotive point-cloud completion examples (held-out mesh)',y=.98,fontsize=12)
    fig.text(.5,.025,'Longitudinal coordinate (normalized)',ha='center',fontsize=8.5)
    fig.subplots_adjust(left=.15,right=.99,top=.88,bottom=.06,wspace=.025,hspace=.12)
    out=OUT/'figures_final'/'completion_examples.png';fig.savefig(out,dpi=300,bbox_inches='tight');print(out)
if __name__=='__main__':main()
