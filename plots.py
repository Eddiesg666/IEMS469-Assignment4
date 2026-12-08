"""Required figures and nonstandard diagnostics, based on recorded real runs."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import ACTS


def rows(p):
    p=Path(p)
    if not p.exists(): return []
    with p.open() as f:return list(csv.DictReader(f))

def save(fig,path):
    fig.tight_layout();fig.savefig(path,dpi=175,bbox_inches='tight');plt.close(fig)

def figures(root='runs',data='private_data'):
    root=Path(root);out=root/'figures';out.mkdir(exist_ok=True,parents=True)
    meta=json.loads((Path(data)/'metadata.json').read_text())
    x=np.arange(10);w=.37
    fig,ax=plt.subplots(figsize=(7.0,2.6));ax.bar(x-w/2,meta['train_distribution'],w,label='80% train');ax.bar(x+w/2,meta['val_distribution'],w,label='20% validation')
    ax.set(title='Digit counts in stratified train/validation split',xlabel='Digit class',ylabel='Samples',xticks=x);ax.legend();save(fig,out/'digit_distribution.png')
    ga=rows(root/'ga'/'progress.csv')
    if ga:
        g=np.array([int(r['generation']) for r in ga]);avg=np.array([float(r['avg_fitness']) for r in ga]);maximum=np.array([float(r['max_fitness']) for r in ga]);
        fig,ax=plt.subplots(figsize=(7,2.7));ax.plot(g,avg,'o-',label='Population average');ax.plot(g,maximum,'s-',label='Highest fitness in generation')
        ax.set(title='Genetic algorithm: validation macro-F1 by generation',xlabel='Generation',ylabel='Validation macro-F1',ylim=(0,1.02));ax.legend();save(fig,out/'ga_fitness.png')
        fig,axes=plt.subplots(1,2,figsize=(7.0,2.6))
        axes[0].plot(g,[float(r['unique_fraction']) for r in ga],'o-');axes[0].set(title='Unique phenotypes',xlabel='Generation',ylabel='Fraction of population',ylim=(0,1.05))
        axes[1].plot(g,[float(r['mean_age']) for r in ga],'s-');axes[1].set(title='Population age',xlabel='Generation',ylabel='Average age')
        save(fig,out/'ga_age_diversity_NONSTANDARD.png')
    bo=rows(root/'bo'/'progress.csv')
    if bo:
        trials=np.array([int(r['trial']) for r in bo]);scores=np.array([float(r['val_macro_f1']) for r in bo])
        fig,ax=plt.subplots(figsize=(7,2.6));ax.plot(trials,scores,'o',alpha=.65,label='Individual BO probe');ax.plot(trials,np.maximum.accumulate(scores),'-',lw=2,label='Best observed so far')
        ax.set(title='Bayesian optimization: black-box validation F1 progress',xlabel='BO evaluation',ylabel='Validation macro-F1',ylim=(0,1.02));ax.legend();save(fig,out/'bo_progress.png')
        fig,ax=plt.subplots(figsize=(7,2.6));cmap={'relu':'tab:blue','sigmoid':'tab:orange','tanh':'tab:green'}
        for a in ACTS:
            r=[q for q in bo if q['activation']==a]
            if r:ax.scatter([int(q['B']) for q in r],[float(q['val_macro_f1']) for q in r],alpha=.75,label=a,c=cmap[a])
        ax.set(title='Nonstandard: decoded discrete BO candidate quality',xlabel='Batch size B (log scale)',ylabel='Validation macro-F1',xscale='log',xlim=(14,1100),ylim=(0,1.02));ax.legend();save(fig,out/'bo_decoded_landscape_NONSTANDARD.png')
    for method in ('ga','bo'):
        p=root/method/'training_epochs.csv'
        if p.exists():
            r=rows(p);ep=[int(i['epoch']) for i in r];score=[float(i['train_macro_f1']) for i in r]
            fig,ax=plt.subplots(figsize=(7,2.6));ax.plot(ep,score,'o-',markersize=3)
            ax.set(title=f'{method.upper()} selected model: retrain on train + validation',xlabel='SGD training epoch',ylabel='Training macro-F1',ylim=(0,1.02));save(fig,out/f'{method}_final_train_f1.png')
    if ga and bo:
        # Compare best-found F1 as a function of black-box evaluations (not generations).
        gtr=rows(root/'ga'/'population.csv');gval=np.array([float(q['fitness']) for q in gtr]);bval=np.array([float(q['val_macro_f1']) for q in bo]);
        fig,ax=plt.subplots(figsize=(7,2.7));ax.step(np.arange(1,len(gval)+1),np.maximum.accumulate(gval),where='post',label='GA')
        ax.step(np.arange(1,len(bval)+1),np.maximum.accumulate(bval),where='post',label='BO')
        ax.set(title='Observed validation quality versus candidate evaluations',xlabel='Black-box calls (including cached duplicates)',ylabel='Best observed macro-F1',ylim=(0,1.02));ax.legend();save(fig,out/'search_comparison.png')
    print('Figures created:',', '.join(p.name for p in sorted(out.glob('*.png'))))

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--runs',default='runs');ap.add_argument('--data',default='private_data');a=ap.parse_args()
    figures(a.runs,a.data)
