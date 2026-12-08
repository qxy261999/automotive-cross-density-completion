"""Build the final, consistently styled scientific result-figure set from saved outputs."""
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from plot_style import PALETTE, LABELS, set_publication_style
from benchmark import OUT

FIG=OUT/'figures_final'
FIG.mkdir(exist_ok=True)
COND=['view1_256','view1_512','sparse256','sparse512','block10','block25','block40']
SHORT=['View 256','View 512','Sparse 256','Sparse 512','Patch 10%','Patch 25%','Patch 40%']
MODELS=['input','pointnet','geotransformer']

def read(name):
    with (OUT/name).open() as f:return list(csv.DictReader(f))

def group_index(rows,keys):
    out=defaultdict(list)
    for r in rows:out[tuple(r[k] for k in keys)].append(r)
    return out

def save(fig,name):
    fig.savefig(FIG/name,dpi=300,bbox_inches='tight')
    plt.close(fig)

def main_performance():
    rows=read('multiseed_metrics_summary.csv'); data={(r['condition'],r['model']):r for r in rows}
    fig,axs=plt.subplots(1,2,figsize=(12.2,4.4))
    specs=[('cd_l1_mean','cd_l1_sd','Chamfer-L1 (normalized coordinates)'),
           ('fscore_0.02_mean','fscore_0.02_sd','F-score at distance threshold 0.02')]
    x=np.arange(len(COND))
    for ax,(mean_k,sd_k,ylabel) in zip(axs,specs):
        for model in MODELS:
            vals=[float(data[(c,model)][mean_k]) for c in COND]
            errs=[float(data[(c,model)][sd_k]) for c in COND]
            ax.errorbar(x,vals,yerr=errs,marker='o',markersize=4,capsize=2.5,lw=1.7,
                        color=PALETTE[model],label=LABELS[model])
        # Mark the model selected by the validation-set routing rule.
        for i,c in enumerate(COND):
            branch='geotransformer' if c in ['view1_256','sparse256'] else 'pointnet'
            y=float(data[(c,branch)][mean_k]);ax.scatter(i,y,marker='*',s=95,color=PALETTE['routed'],
                      edgecolor='white',linewidth=.55,zorder=5)
        ax.set_xticks(x,SHORT,rotation=25,ha='right');ax.set_ylabel(ylabel);ax.grid(axis='y',alpha=.45)
    handles,labels=axs[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    handles.append(Line2D([],[],marker='*',linestyle='none',color=PALETTE['routed'],markersize=10))
    labels.append(LABELS['routed'])
    axs[0].legend(handles=handles,labels=labels,frameon=False,loc='upper left')
    fig.suptitle('Held-out vehicle completion performance (mean ± SD across three splits)',fontsize=12)
    fig.tight_layout();save(fig,'01_main_performance.png')

def noise_robustness():
    rows=read('noise_robustness_summary.csv');index={(r['condition'],float(r['noise_sigma']),r['model']):r for r in rows}
    noise=sorted({float(r['noise_sigma']) for r in rows});conditions=['view256','view512','sparse256','sparse512','block10','block25','block40']
    short=['View 256','View 512','Sparse 256','Sparse 512','Patch 10%','Patch 25%','Patch 40%']
    fig,axs=plt.subplots(2,4,figsize=(13,6.1),sharex=True)
    for ax,c,title in zip(axs.flat,conditions+[''] ,short+['']):
        if not c:ax.axis('off');continue
        for model in MODELS:
            vals=[float(index[(c,s,model)]['cd_l1_mean']) for s in noise]
            sd=[float(index[(c,s,model)]['cd_l1_sd']) for s in noise]
            ax.errorbar(noise,vals,yerr=sd,marker='o',markersize=3.5,capsize=2,lw=1.35,
                        color=PALETTE[model],label=LABELS[model])
        ax.set_title(title);ax.grid(alpha=.3);ax.set_xticks(noise,['0','.002','.005','.010'])
        ax.set_xlabel('Gaussian noise σ');ax.set_ylabel('Chamfer-L1')
    h,l=axs[0,0].get_legend_handles_labels();fig.legend(h,l,frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,1.02))
    fig.suptitle('Noise sensitivity by synthetic input condition',y=1.08,fontsize=12)
    fig.tight_layout();save(fig,'02_noise_robustness.png')

def fixed_views():
    rows=read('fixed_view_summary.csv');index={(r['view'],r['model']):r for r in rows}
    views=['front','rear','left','right','top','oblique'];x=np.arange(len(views))
    fig,axs=plt.subplots(1,2,figsize=(11.5,4.3))
    for ax,mk,sk,label in [(axs[0],'cd_l1_mean','cd_l1_sd','Chamfer-L1'),(axs[1],'fscore_0.02_mean','fscore_0.02_sd','F-score @ 0.02')]:
        for model in MODELS:
            y=[float(index[(v,model)][mk]) for v in views];e=[float(index[(v,model)][sk]) for v in views]
            ax.errorbar(x,y,yerr=e,marker='o',capsize=2.5,lw=1.6,color=PALETTE[model],label=LABELS[model])
        for i,v in enumerate(views):
            y=float(index[(v,'geotransformer')][mk])
            ax.scatter(i,y,marker='*',s=88,color=PALETTE['routed'],edgecolor='white',linewidth=.5,zorder=5)
        ax.set_xticks(x,[v.title() for v in views]);ax.set_ylabel(label);ax.grid(axis='y',alpha=.35)
        if label=='Chamfer-L1': ax.set_ylim(top=0.162)
    from matplotlib.lines import Line2D
    h,l=axs[0].get_legend_handles_labels();h.append(Line2D([],[],marker='*',linestyle='none',color=PALETTE['routed'],markersize=9))
    l.append(LABELS['routed'])
    axs[0].legend(h,l,frameon=False,loc='upper left',fontsize=9)
    fig.suptitle('Sensitivity to fixed scan direction (mean ± SD)',fontsize=12)
    fig.tight_layout();save(fig,'03_fixed_view_directions.png')

def external_track_a():
    rows=read('track_a_metrics.csv');group=group_index(rows,['condition','model'])
    conds=COND;x=np.arange(len(conds));short=SHORT
    fig,axs=plt.subplots(1,2,figsize=(12.2,4.4))
    for ax,key,label in [(axs[0],'cd_l1','Chamfer-L1'),(axs[1],'fscore_0.02','F-score @ 0.02')]:
        for model in MODELS:
            means=[];sds=[]
            for c in conds:
                vals=np.array([float(r[key]) for r in group[(c,model)]])
                means.append(vals.mean());sds.append(vals.std(ddof=1))
            ax.errorbar(x,means,yerr=sds,marker='o',markersize=4,capsize=2.5,lw=1.6,color=PALETTE[model],label=LABELS[model])
        for i,c in enumerate(conds):
            model='geotransformer' if c in ['view1_256','sparse256'] else 'pointnet'
            vals=[float(r[key]) for r in group[(c,model)]]
            ax.scatter(i,np.mean(vals),marker='*',s=90,color=PALETTE['routed'],edgecolor='white',linewidth=.5,zorder=5)
        ax.set_xticks(x,short,rotation=25,ha='right');ax.set_ylabel(label);ax.grid(axis='y',alpha=.35)
    from matplotlib.lines import Line2D
    h,l=axs[0].get_legend_handles_labels();h.append(Line2D([],[],marker='*',linestyle='none',color=PALETTE['routed'],markersize=9))
    l.append(LABELS['routed'])
    axs[0].legend(h,l,frameon=False,loc='upper left')
    fig.suptitle('Independent mesh-set check (Track A; mean ± SD across three model seeds)',fontsize=12)
    fig.tight_layout();save(fig,'04_external_mesh_check.png')

def geometry_ablation():
    full=read('noise_robustness_per_mesh.csv');abl=read('geometry_ablation_per_mesh.csv')
    cmap={'view256':'view1_256','view512':'view1_512','sparse256':'sparse256','sparse512':'sparse512','block10':'block10','block25':'block25','block40':'block40'}
    a={(int(r['seed']),r['mesh'],r['condition']):float(r['cd_l1']) for r in abl}
    b={(int(r['seed']),r['mesh'],cmap[r['condition']]):float(r['cd_l1']) for r in full if float(r['noise_sigma'])==0 and r['model']=='geotransformer'}
    by=defaultdict(lambda:defaultdict(list))
    for (seed,mesh,cond),v in a.items():
        key=(seed,mesh,cond)
        if key in b and cond in COND:by[cond][mesh].append(v-b[key])
    rng=np.random.default_rng(1741);fig,ax=plt.subplots(figsize=(9,4.8));ys=[];los=[];his=[]
    for c in COND:
        vals=np.array([np.mean(by[c][m]) for m in by[c]])
        boot=np.array([rng.choice(vals,len(vals),replace=True).mean() for _ in range(5000)])
        ys.append(vals.mean());los.append(np.quantile(boot,.025));his.append(np.quantile(boot,.975))
    y=np.arange(len(COND));ax.errorbar(ys,y,xerr=[np.array(ys)-los,np.array(his)-ys],fmt='o',capsize=3,color=PALETTE['no_relative'],markersize=5)
    ax.axvline(0,color=PALETTE['ink'],lw=.9);ax.set_yticks(y,SHORT);ax.invert_yaxis();ax.grid(axis='x',alpha=.35)
    ax.set_xlabel('CD-L1 difference: no-relative − full geometry (95% vehicle bootstrap CI)')
    ax.set_title('Ablation of local relative-coordinate features')
    fig.tight_layout();save(fig,'05_geometry_ablation.png')

def split_robustness():
    rows=read('group_split_comparison_summary.csv');models=['pointnet','geotransformer','routed']
    fig,axs=plt.subplots(3,1,figsize=(11.5,8),sharex=True)
    x=np.arange(len(COND));w=.34
    for ax,model in zip(axs,models):
        sub=[next(r for r in rows if r['condition']==c and r['model']==model) for c in COND]
        for shift,split,col,sdcol in [(-w/2,'Random split','random_mean','random_sd_across_seeds'),(w/2,'Grouped split','grouped_mean','grouped_sd_across_seeds')]:
            vals=[float(r[col]) for r in sub];err=[float(r[sdcol]) for r in sub]
            color=PALETTE[model]
            ax.bar(x+shift,vals,w*.9,yerr=err,capsize=2,color=color,alpha=.42 if shift<0 else .9,label=split,
                   edgecolor=color,linewidth=.7)
        ax.set_ylabel('Chamfer-L1');ax.set_title(LABELS[model],loc='left');ax.grid(axis='y',alpha=.3)
    axs[0].legend(frameon=False,ncol=2,loc='upper right');axs[-1].set_xticks(x,SHORT,rotation=25,ha='right')
    fig.suptitle('Random versus near-duplicate-grouped test splits (mean ± SD across seeds)',fontsize=12)
    fig.tight_layout();save(fig,'06_split_robustness.png')

def vehicle_distributions():
    rows=read('per_mesh_error_analysis.csv');models=['input','pointnet','geotransformer','routed','transformer_no_relative']
    model_cols=['input_cd_l1','pointnet_cd_l1','geotransformer_cd_l1','routed_cd_l1','transformer_no_relative_cd_l1']
    colors=[PALETTE['input'],PALETTE['pointnet'],PALETTE['geotransformer'],PALETTE['routed'],PALETTE['no_relative']]
    fig,axs=plt.subplots(2,4,figsize=(13.5,6.8),sharey=False)
    for ax,c,title in zip(axs.flat,COND+[''] ,SHORT+['']):
        if not c:ax.axis('off');continue
        dat=[[float(r[col]) for r in rows if r['condition']==c] for col in model_cols]
        bp=ax.boxplot(dat,positions=np.arange(1,6),widths=.64,showfliers=False,patch_artist=True,medianprops={'color':'white','linewidth':1.4})
        for patch,color in zip(bp['boxes'],colors):patch.set_facecolor(color);patch.set_alpha(.82);patch.set_edgecolor('#FFFFFF')
        ax.set_title(title);ax.set_xticks(range(1,6),['Input','PointNet','GeoT','Route','No-rel'],rotation=35,ha='right')
        ax.grid(axis='y',alpha=.28);ax.set_ylabel('Chamfer-L1')
    fig.suptitle('Per-vehicle error distributions across held-out meshes',fontsize=12)
    fig.tight_layout();save(fig,'07_vehicle_error_distributions.png')

def geometry_uncertainty():
    rows=read('vehicle_cluster_bootstrap_correlations.csv')
    conds=['view256','view512','sparse256','sparse512','block10','block25','block40']; short=['View 256','View 512','Sparse 256','Sparse 512','Patch 10%','Patch 25%','Patch 40%']; fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for ax,feature,title in zip(axs,['aspect_ratio','normalized_surface_area'],['Aspect ratio','Normalized surface area']):
        sub=[next(r for r in rows if r['condition']==c and r['feature']==feature) for c in conds]
        y=np.arange(len(conds))
        for key,label,color,marker in [('abs_norm','Absolute routed error',PALETTE['pointnet'],'o'),('gain_norm','Improvement over input',PALETTE['geotransformer'],'s')]:
            m=np.array([float(r[key+'_rho']) for r in sub]);lo=np.array([float(r[key+'_ci95_low']) for r in sub]);hi=np.array([float(r[key+'_ci95_high']) for r in sub])
            ax.errorbar(m,y,xerr=[m-lo,hi-m],fmt=marker,capsize=2.5,color=color,label=label)
        ax.axvline(0,color=PALETTE['ink'],lw=.8);ax.set_xlim(-1,1);ax.set_yticks(y,short);ax.invert_yaxis();ax.grid(axis='x',alpha=.3);ax.set_title(title)
        ax.set_xlabel('Spearman ρ (95% vehicle-cluster CI)')
    axs[0].legend(frameon=False,loc='lower right');fig.suptitle('Geometry–error association and its uncertainty',fontsize=12)
    fig.tight_layout();save(fig,'08_geometry_correlation_ci.png')

def main():
    set_publication_style()
    main_performance();noise_robustness();fixed_views();external_track_a();geometry_ablation();split_robustness();vehicle_distributions();geometry_uncertainty()
    print('Wrote final figures to',FIG)

if __name__=='__main__':main()
