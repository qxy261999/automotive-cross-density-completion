"""Train the six grouped-split controls with the canonical benchmark settings."""
import subprocess, sys, time
from pathlib import Path
from benchmark import OUT

def main():
    for seed in [17,23,41]:
        manifest=OUT/f'split_group_rms005_seed{seed}.json'
        for model in ['pointnet','geotransformer']:
            tag=f'group_rms005_allpairs'
            name=f'{tag}_{model}_seed{seed}_ep20'
            log=OUT/f'{name}.log'
            start=time.time()
            cmd=[sys.executable,'benchmark.py','--model',model,'--seed',str(seed),'--epochs','20',
                 '--batch','8','--split-manifest',str(manifest),'--tag',tag]
            print('starting',name,flush=True)
            with log.open('w') as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,cwd=OUT)
            print('completed',name,'seconds',round(time.time()-start,1),flush=True)

if __name__=='__main__':main()
