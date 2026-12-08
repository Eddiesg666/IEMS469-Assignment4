"""Quantitative sanity check for the actual bayesian-optimization package on a KNOWN landscape.
NO image dataset and no test data are accessed here.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
from search_bo import run_bo

def validate(out='runs/validation_bo.json'):
    def known(B,activation):
        # Analytic optimum exactly (B=256, tanh) with smooth log-batch dependence.
        value=(.55+.32*math.exp(-((math.log2(B)-8.0)/1.6)**2)
               +(.13 if activation=='tanh' else 0))
        return {'fitness':float(value),'best_epoch':10}
    outp=Path(out);outp.parent.mkdir(parents=True,exist_ok=True)
    result=run_bo(known,out=str(outp.parent/'validation_bo_search'),seed=2026,
                  init_points=5,n_iter=12,verbose=False)
    best=float(result['fitness'])
    records=result['results']
    sample=[float(r['val_macro_f1']) for r in records]
    checks={'known_global_optimum':{'B':256,'activation':'tanh','fitness':1.0},
            'selected':{'B':result['B'],'activation':result['activation']},
            'best_fitness':best,'n_trials':len(records),'n_unique':result['unique_configs'],
            'initial_anchor_activations':[r['activation'] for r in records[:3]],
            'gaussian_process_improved_over_initial':best>=max(sample[:3]),
            'distance_log2_to_optimum':abs(math.log2(result['B'])-8.0),
            'all_pass':len(records)==20 and set(r['activation'] for r in records[:3])=={'relu','sigmoid','tanh'}
                        and best>.96 and result['activation']=='tanh'}
    outp.write_text(json.dumps(checks,indent=2))
    print(json.dumps(checks,indent=2))
    if not checks['all_pass']:raise RuntimeError('Bayesian optimization synthetic diagnostic failed')
    return checks

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/validation_bo.json')
    a=p.parse_args();validate(a.out)
