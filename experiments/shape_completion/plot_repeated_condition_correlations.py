"""Plot repeated-input correlation stability summaries."""
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from benchmark import OUT

def main():
    rows=list(csv.DictReader((OUT/'repeated_condition_correlation_summary.csv').open()))
    conditions=['view256','view512','sparse256','sparse512','block10','block25','block40']
    features=['aspect_ratio','normalized_surface_area']
    fig,axs=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for row,feature in enumerate(features):
        for col,model in enumerate(['routed','gain_routed']):
            ax=axs[row,col]
            part=[next(r for r in rows if r['condition']==cond and r['model']==model and r['feature']==feature) for cond in conditions]
            means=np.array([float(r['mean_rho']) for r in part]); sd=np.array([float(r['sd_rho_across_seed_repeats']) for r in part])
            ax.errorbar(range(len(conditions)),means,yerr=sd,marker='o',capsize=3,color='#386cb0',lw=1.8)
            ax.axhline(0,color='#444',lw=.8);ax.grid(axis='y',alpha=.22)
            ax.set_ylim(-1,1)
            label='Routed absolute error' if model=='routed' else 'Routed improvement over input'
            ax.set_title(f'{feature.replace("_"," ")} | {label}',fontsize=10)
            ax.set_ylabel('Spearman ρ (mean ± SD)')
    for ax in axs[-1,:]:ax.set_xticks(range(len(conditions)),conditions,rotation=30,ha='right')
    fig.suptitle('Correlation stability across 5 input resamplings and 3 test splits',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'repeated_condition_correlations.png',dpi=220,bbox_inches='tight')

if __name__=='__main__':main()
