"""Regenerate the clustered bootstrap figure from saved CSV summaries."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from benchmark import OUT

def main():
    rho_rows=list(csv.DictReader((OUT/'vehicle_cluster_bootstrap_correlations.csv').open()))
    gain_rows=list(csv.DictReader((OUT/'vehicle_cluster_bootstrap_gains.csv').open()))
    conditions=['view256','view512','sparse256','sparse512','block10','block25','block40']; y=np.arange(7)
    fig,axs=plt.subplots(1,3,figsize=(15,4.3))
    for ax,feature,title in zip(axs[:2],['aspect_ratio','normalized_surface_area'],['Shape aspect ratio','Normalized surface area']):
        sub=[next(r for r in rho_rows if r['condition']==c and r['feature']==feature) for c in conditions]
        for label,key,color,marker in [('Absolute routed error','abs_norm','#386cb0','o'),('Improvement over input','gain_norm','#e07a2d','s')]:
            means=np.array([float(r[key+'_rho']) for r in sub]); lo=np.array([float(r[key+'_ci95_low']) for r in sub]); hi=np.array([float(r[key+'_ci95_high']) for r in sub])
            ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt=marker,capsize=3,color=color,label=label)
        ax.axvline(0,color='#555',lw=.8);ax.set_xlim(-1,1);ax.grid(axis='x',alpha=.2)
        ax.set_yticks(y,conditions);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Spearman ρ (95% vehicle-cluster CI)')
        if feature=='aspect_ratio':ax.legend(frameon=False,loc='upper right')
    means=np.array([float(r['mean_gain_normalized_cd_l1']) for r in gain_rows]);lo=np.array([float(r['gain_ci95_low']) for r in gain_rows]);hi=np.array([float(r['gain_ci95_high']) for r in gain_rows])
    axs[2].errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',capsize=3,color='#6a9f58')
    axs[2].axvline(0,color='#555',lw=.8);axs[2].grid(axis='x',alpha=.2);axs[2].set_yticks(y,conditions);axs[2].invert_yaxis()
    axs[2].set_title('Route gain vs input');axs[2].set_xlabel('Input CD-L1 − routed CD-L1\n(positive = improvement)')
    fig.suptitle('Nested bootstrap by vehicle (3,000 resamples)',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'vehicle_cluster_bootstrap.png',dpi=220,bbox_inches='tight')

if __name__=='__main__':main()
