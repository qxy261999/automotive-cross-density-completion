"""Vehicle-clustered nested bootstrap CIs for geometry correlations and gains."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from benchmark import OUT

B=3000
SEED=20261121
CONDITIONS=['view256','view512','sparse256','sparse512','block10','block25','block40']
FEATURES=['aspect_ratio','normalized_surface_area']

def rho(x,y):
    if len(x)<5 or np.ptp(x)==0 or np.ptp(y)==0:return np.nan
    return float(spearmanr(x,y).statistic)

def pct_ci(values):
    a=np.asarray(values,float);a=a[np.isfinite(a)]
    if not len(a):return float('nan'),float('nan')
    return float(np.quantile(a,.025)),float(np.quantile(a,.975))

def main():
    obs=defaultdict(dict)
    with (OUT/'repeated_condition_per_mesh.csv').open() as f:
        for r in csv.DictReader(f):
            key=(int(r['seed']),int(r['replicate']),r['mesh'],r['condition'])
            obs[key][r['model']]=float(r['cd_l1'])
    descriptors={r['mesh']:r for r in csv.DictReader((OUT/'failure_geometry_descriptors.csv').open())}
    radius={r['mesh']:float(r['radius']) for r in csv.DictReader((OUT/'condition_geometry_observations.csv').open())}
    meshes=sorted({key[2] for key in obs})
    rng=np.random.default_rng(SEED)
    rho_rows=[];gain_rows=[]

    for condition in CONDITIONS:
        by_mesh=defaultdict(lambda:defaultdict(list))
        for (seed,rep,mesh,cond),scores in obs.items():
            if cond==condition and 'input' in scores and 'routed' in scores:
                by_mesh[mesh][seed].append((scores['input'],scores['routed']))
        names=sorted(by_mesh)
        xfeat={f:np.array([float(descriptors[m][f]) for m in names]) for f in FEATURES}
        rad=np.array([radius[m] for m in names])
        rep_pairs=[by_mesh[m] for m in names]

        def vehicle_values(sampled_indices, bootstrap_inner):
            inputs=[];routes=[]
            for ix in sampled_indices:
                seed_pairs=rep_pairs[ix]
                pair_means=[]
                for seed, pairs in seed_pairs.items():
                    if bootstrap_inner:
                        take=rng.integers(len(pairs),size=len(pairs))
                        chosen=np.asarray(pairs)[take]
                        pair_means.append(chosen.mean(axis=0))
                    else:
                        pair_means.append(np.asarray(pairs).mean(axis=0))
                mean=np.mean(pair_means,axis=0)
                inputs.append(mean[0]);routes.append(mean[1])
            return np.asarray(inputs),np.asarray(routes)

        base_idx=np.arange(len(names))
        inp0,route0=vehicle_values(base_idx,False)
        gain0=inp0-route0
        point_gain=float(gain0.mean())
        point_pct=float(np.mean(gain0/np.maximum(inp0,1e-12))*100)
        gain_boot=[];pct_boot=[];win_boot=[]
        rho_boot={(f,m):[] for f in FEATURES for m in ['abs_norm','abs_rescaled','gain_norm','gain_rescaled']}

        for _ in range(B):
            idx=rng.integers(len(names),size=len(names))
            inp,route=vehicle_values(idx,True)
            gain=inp-route
            gain_boot.append(float(gain.mean()))
            pct_boot.append(float(np.mean(gain/np.maximum(inp,1e-12))*100))
            win_boot.append(float(np.mean(gain>0)))
            for f in FEATURES:
                x=xfeat[f][idx];r=rad[idx]
                rho_boot[(f,'abs_norm')].append(rho(x,route))
                rho_boot[(f,'abs_rescaled')].append(rho(x,route*r))
                rho_boot[(f,'gain_norm')].append(rho(x,gain))
                rho_boot[(f,'gain_rescaled')].append(rho(x,gain*r))

        gain_lo,gain_hi=pct_ci(gain_boot);pct_lo,pct_hi=pct_ci(pct_boot);win_lo,win_hi=pct_ci(win_boot)
        gain_rows.append({'condition':condition,'n_vehicles':len(names),'mean_gain_normalized_cd_l1':point_gain,
                          'gain_ci95_low':gain_lo,'gain_ci95_high':gain_hi,
                          'mean_relative_improvement_pct':point_pct,'relative_ci95_low_pct':pct_lo,
                          'relative_ci95_high_pct':pct_hi,'fraction_vehicles_improved':float(np.mean(gain0>0)),
                          'improved_fraction_ci95_low':win_lo,'improved_fraction_ci95_high':win_hi,
                          'bootstrap_replicates':B})
        for f in FEATURES:
            row={'condition':condition,'feature':f,'n_vehicles':len(names),'bootstrap_replicates':B}
            for label, y0 in [('abs_norm',route0),('abs_rescaled',route0*rad),('gain_norm',gain0),('gain_rescaled',gain0*rad)]:
                point=rho(xfeat[f],y0); lo,hi=pct_ci(rho_boot[(f,label)])
                row[label+'_rho']=point;row[label+'_ci95_low']=lo;row[label+'_ci95_high']=hi
            rho_rows.append(row)
        print(f'bootstrapped {condition}: n={len(names)}',flush=True)

    with (OUT/'vehicle_cluster_bootstrap_correlations.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rho_rows[0].keys());w.writeheader();w.writerows(rho_rows)
    with (OUT/'vehicle_cluster_bootstrap_gains.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=gain_rows[0].keys());w.writeheader();w.writerows(gain_rows)

    fig,axs=plt.subplots(1,3,figsize=(15,4.3))
    y=np.arange(len(CONDITIONS))
    for ax,feature,title in zip(axs[:2],FEATURES,['Shape aspect ratio','Normalized surface area']):
        sub=[next(r for r in rho_rows if r['condition']==c and r['feature']==feature) for c in CONDITIONS]
        means=np.array([r['abs_norm_rho'] for r in sub]);lo=np.array([r['abs_norm_ci95_low'] for r in sub]);hi=np.array([r['abs_norm_ci95_high'] for r in sub])
        ax.errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',capsize=3,color='#386cb0')
        gmeans=np.array([r['gain_norm_rho'] for r in sub]);glo=np.array([r['gain_norm_ci95_low'] for r in sub]);ghi=np.array([r['gain_norm_ci95_high'] for r in sub])
        ax.errorbar(gmeans,y,xerr=[gmeans-glo,ghi-gmeans],fmt='s',capsize=3,color='#e07a2d')
        ax.axvline(0,color='#555',lw=.8);ax.set_xlim(-1,1);ax.grid(axis='x',alpha=.2)
        ax.set_yticks(y,CONDITIONS);ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('Spearman ρ (95% vehicle-cluster CI)')
        if ax is axs[0]:ax.legend(['Absolute routed error','Improvement over input'],frameon=False,loc='upper right')
    means=np.array([r['mean_gain_normalized_cd_l1'] for r in gain_rows]);lo=np.array([r['gain_ci95_low'] for r in gain_rows]);hi=np.array([r['gain_ci95_high'] for r in gain_rows])
    axs[2].errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',capsize=3,color='#6a9f58')
    axs[2].axvline(0,color='#555',lw=.8);axs[2].grid(axis='x',alpha=.2);axs[2].set_yticks(y,CONDITIONS);axs[2].invert_yaxis()
    axs[2].set_title('Route gain vs input');axs[2].set_xlabel('Input CD-L1 − routed CD-L1\n(positive = improvement)')
    fig.suptitle(f'Nested bootstrap by vehicle (B={B}; repeated observations resampled within vehicle)',fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'vehicle_cluster_bootstrap.png',dpi=220,bbox_inches='tight')
    print('Gain CI summary:')
    for r in gain_rows:print(r)

if __name__=='__main__':main()
