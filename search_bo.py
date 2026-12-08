"""Actual `bayesian-optimization` library (v2.0.4) for mixed discrete search.
Rounded/decoded parameters are cached to prevent duplicate neural-net training.
"""
from __future__ import annotations
import argparse,csv,json,math
from pathlib import Path
import numpy as np
from core import ACTS,FitnessEvaluator


def decode_bo(log2_batch,activation_code):
    b=int(np.clip(round(2**float(log2_batch)),16,1024))
    i=int(np.clip(round(float(activation_code)),0,2))
    return b,ACTS[i]


def run_bo(evaluate,out='runs/bo',seed=2026,init_points=5,n_iter=12,verbose=True):
    # No fallback optimizer: if dependency is unavailable, do NOT misrepresent as BO.
    try: from bayes_opt import BayesianOptimization
    except ImportError as exc:
        raise RuntimeError('Required package missing. Run: pip install bayesian-optimization==2.0.4') from exc
    if init_points<0 or n_iter<0:raise ValueError('Negative BO budget')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    trace=[];independent={};num=[0]
    def black_box(log2_batch,activation_code):
        num[0]+=1
        B,act=decode_bo(log2_batch,activation_code)
        result=evaluate(B,act)
        score=float(result['fitness'])
        independent[(B,act)]=result
        rec={'trial':num[0],'log2_batch':float(log2_batch),'activation_code':float(activation_code),
             'B':int(B),'activation':act,'val_macro_f1':score,
             'best_epoch':int(result.get('best_epoch',10)),
             'decoded_already_seen':sum(t['B']==B and t['activation']==act for t in trace)>0}
        trace.append(rec)
        (out/'progress.json').write_text(json.dumps(trace,indent=2))
        if verbose:print(f'BO trial {num[0]} B={B}, {act} val macro-F1={score:.5f}',flush=True)
        return score
    opt=BayesianOptimization(f=black_box,pbounds={'log2_batch':(4.0,10.0),
                           'activation_code':(0.0,2.0)},random_state=seed,verbose=0,
                           allow_duplicate_points=True)
    # Ensure each of 3 categorical activations is seen at least once; this is
    # a stratified initializer, then the *library* GP/acquisition selects probes.
    for a in (0,1,2):
        opt.probe(params={'log2_batch':7.0,'activation_code':float(a)},lazy=False)
    opt.maximize(init_points=init_points,n_iter=n_iter)
    # Use observed decoded candidates, not rounded continuous optimizer.max.
    selected_row=sorted(trace,key=lambda x:(-x['val_macro_f1'],x['B'],x['activation']))[0]
    B=selected_row['B'];act=selected_row['activation']
    out_data={'method':'BO','B':B,'activation':act,'fitness':selected_row['val_macro_f1'],
              'best_epoch':selected_row['best_epoch'],'seed':seed,
              'init_points':init_points+3,'n_iter':n_iter,
              'total_probes':len(trace),'unique_configs':len(independent),
              'package':'bayesian-optimization==2.0.4','results':trace,
              'fitness_cache_signature':getattr(evaluate,'key_prefix',None)}
    (out/'selection.json').write_text(json.dumps(out_data,indent=2))
    with (out/'progress.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(trace[0]));w.writeheader();w.writerows(trace)
    print(f'BO SELECTED: B={B}, {act}, validation F1={out_data["fitness"]:.5f}',flush=True)
    return out_data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='private_data');p.add_argument('--cache',default='runs/fitness_cache.json')
    p.add_argument('--out',default='runs/bo');p.add_argument('--init-points',type=int,default=5)
    p.add_argument('--n-iter',type=int,default=12);p.add_argument('--max-epochs',type=int,default=28)
    p.add_argument('--min-epochs',type=int,default=8);p.add_argument('--patience',type=int,default=5)
    p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    e=FitnessEvaluator(args.data,args.cache,seed=args.seed,max_epochs=args.max_epochs,
                       min_epochs=args.min_epochs,patience=args.patience)
    run_bo(e,args.out,args.seed,args.init_points,args.n_iter)
