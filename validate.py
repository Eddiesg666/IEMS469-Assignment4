"""Controlled, quantitative validation well beyond basic shape/unit checks."""
from __future__ import annotations
import json,math,os,time
from pathlib import Path
import numpy as np
from core import macro_f1,train_one
from data import load_split,stratified_split
from search_ga import roulette_index,crossover,run_ga
from search_bo import decode_bo


def validate(data_dir='private_data',out='runs/validation.json'):
    X,y,Xv,yv=load_split(data_dir)
    checks={}
    # Real stratification and leakage: no shared source indices; all ten in both splits.
    with np.load(Path(data_dir)/'train.npz') as t, np.load(Path(data_dir)/'val.npz') as v:
        ta=set(t['source_index'].tolist());va=set(v['source_index'].tolist())
    checks['split_disjoint']=len(ta & va)==0
    checks['split_coverage']=len(ta|va)==len(y)+len(yv)
    checks['train_n']=len(y);checks['val_n']=len(yv)
    checks['train_per_class']=np.bincount(y,minlength=10).tolist()
    checks['val_per_class']=np.bincount(yv,minlength=10).tolist()
    # Validate F1 using independent standard implementation, including imbalance.
    from sklearn.metrics import f1_score
    rng=np.random.default_rng(55)
    yy=rng.choice(np.arange(10),size=500,p=[.7]+[.3/9]*9)
    pp=rng.choice(np.arange(10),size=500)
    a=macro_f1(yy,pp)
    b=float(f1_score(yy,pp,average='macro',labels=list(range(10)),zero_division=0))
    checks['sklearn_macro_f1']=b
    checks['custom_macro_f1']=a
    checks['f1_abs_error']=abs(a-b)
    # Accuracy misleading on class-imbalanced data: 90% majority, F1 ~0.1.
    yi=np.concatenate([np.zeros(900,dtype=np.int64),np.tile(np.arange(1,10),10)])
    pi=np.zeros_like(yi)
    checks['majority_accuracy']=float(np.mean(yi==pi))
    checks['majority_macro_f1']=macro_f1(yi,pi)
    # Roulette frequencies obey the predicted selection distribution.
    rr=np.random.default_rng(12)
    weights=np.array([.1,.2,.3,.4]);draws=50000
    counts=np.bincount([roulette_index(weights,rr) for _ in range(draws)],minlength=4)
    empirical=counts/draws
    checks['roulette_expected']=weights.tolist()
    checks['roulette_observed']=empirical.tolist()
    checks['roulette_max_abs_probability_error']=float(np.max(np.abs(empirical-weights)))
    # Every crossover position obeys true one-cut inheritance.
    pa=np.zeros(12,dtype=np.int8);pb=np.ones(12,dtype=np.int8)
    checks['crossover_inheritance_pass']=all(
         np.array_equal(crossover(pa,pb,rr,p)[0],np.array([0]*p+[1]*(12-p)))
         for p in range(1,12))
    # Synthetic known-optimum smooth response on genetic problem; no images.
    def objective(B,act):
        fitness=(.5+.3*np.exp(-((np.log2(B)-7.0)/1.2)**2)+(.2 if act=='relu' else 0))
        return {'fitness':float(fitness),'best_epoch':6}
    result=run_ga(objective,out='runs/validation_ga',seed=2026,population=12,generations=12,
                  max_age=3,mutation=.09,verbose=False)
    checks['synthetic_ga_best_last_f1']=result['fitness']
    checks['synthetic_ga_distance_log2B']=float(abs(np.log2(result['B'])-7))
    checks['synthetic_ga_best_activation']=result['activation']
    checks['synthetic_ga_improvement']=result['fitness']-result['history'][0]['max_fitness']
    checks['synthetic_ga_age_cap']=all(x['age']<3 for x in result['last_generation_candidates'])
    # Train on REAL digit images, and deliberately destroy label-state association.
    n=1200;nv=300
    xa=X[:n]; ya=y[:n]; xv=Xv[:nv];yv2=yv[:nv]
    _,correct=train_one(128,'relu',xa,ya,xv,yv2,seed=515,lr=.12,momentum=.8,
                        max_epochs=8,min_epochs=4,patience=4)
    shuffled=np.random.default_rng(88).permutation(ya)
    _,broken=train_one(128,'relu',xa,shuffled,xv,yv2,seed=515,lr=.12,momentum=.8,
                      max_epochs=8,min_epochs=4,patience=4)
    _,repeated=train_one(128,'relu',xa,ya,xv,yv2,seed=515,lr=.12,momentum=.8,
                        max_epochs=8,min_epochs=4,patience=4)
    checks['real_label_signal_val_f1']=correct['fitness']
    checks['shuffled_label_control_val_f1']=broken['fitness']
    checks['label_signal_effect_f1']=correct['fitness']-broken['fitness']
    checks['repeated_seed_exact_fitness']=bool(correct['fitness']==repeated['fitness'])
    checks['repeated_seed_max_history_difference']=max(abs(u['val_macro_f1']-v['val_macro_f1'])
                                for u,v in zip(correct['history'],repeated['history']))
    checks['validation_best_epoch_consistency']=bool(correct['fitness']==
                                max(x['val_macro_f1'] for x in correct['history']))
    # Analytically expected minibatch counts with short final minibatch included.
    checks['steps_per_epoch_B16']=int(math.ceil(len(y)/16))
    checks['steps_per_epoch_B1024']=int(math.ceil(len(y)/1024))
    checks['batch_size_compute_ratio']=checks['steps_per_epoch_B16']/checks['steps_per_epoch_B1024']
    checks['all_pass']=(checks['split_disjoint'] and checks['split_coverage']
                       and checks['f1_abs_error']<1e-12
                       and checks['roulette_max_abs_probability_error']<.015
                       and checks['crossover_inheritance_pass']
                       and checks['synthetic_ga_age_cap']
                       and checks['synthetic_ga_best_last_f1']>.99
                       and checks['synthetic_ga_best_activation']=='relu'
                       and checks['synthetic_ga_improvement']>0
                       and checks['real_label_signal_val_f1']>checks['shuffled_label_control_val_f1']+.2
                       and checks['repeated_seed_exact_fitness']
                       and checks['validation_best_epoch_consistency'])
    dest=Path(out);dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
    if not checks['all_pass']:raise RuntimeError('Quantitative validation failed')
    return checks

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',default='private_data');p.add_argument('--out',default='runs/validation.json')
    a=p.parse_args();validate(a.data,a.out)
