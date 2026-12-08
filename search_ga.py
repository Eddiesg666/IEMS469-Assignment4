"""From-scratch GA: fitness-proportionate roulette, one-point bit crossover,
age-based overlapping survivor selection. NO GA-specialized packages.
"""
from __future__ import annotations
import argparse,csv,json
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from core import ACTS,FitnessEvaluator

N_BITS=12;B_BITS=10


def decode(bits):
    bits=np.asarray(bits,dtype=np.int8)
    if bits.shape!=(N_BITS,) or not np.all((bits==0)|(bits==1)):
        raise ValueError('Expected 12 binary bits')
    code=int(sum(int(x)*(1<<(B_BITS-i-1)) for i,x in enumerate(bits[:B_BITS])))
    B=16+round(code*1008/1023)
    act_code=int(bits[10]*2+bits[11])
    # 2-bit activation gene; 11 aliases tanh (documented; genotype redundancy).
    return int(B),ACTS[min(act_code,2)]


def encode(B,activation):
    if not 16<=int(B)<=1024 or int(B)!=B or activation not in ACTS:raise ValueError('Invalid config')
    code=int(round((int(B)-16)*1023/1008))
    out=[(code>>(9-i))&1 for i in range(10)]
    out.extend(((ACTS.index(activation)>>1)&1,ACTS.index(activation)&1))
    return np.array(out,dtype=np.int8)


def roulette_index(fitness,rng):
    a=np.asarray(fitness,dtype=np.float64)
    if len(a)==0 or not np.isfinite(a).all() or (a<0).any():raise ValueError('Fitness must be nonnegative finite')
    p=a+1e-6 # uniform when all are zero
    return int(rng.choice(len(a),p=p/p.sum()))


def crossover(a,b,rng,point=None):
    a=np.asarray(a,dtype=np.int8);b=np.asarray(b,dtype=np.int8)
    if a.shape!=(12,) or b.shape!=(12,):raise ValueError('Chromosome length')
    if point is None: point=int(rng.integers(1,12))
    if not 1<=point<=11:raise ValueError('One-point crossover must be interior')
    return np.concatenate([a[:point],b[point:]]), int(point)


def mutate(a,rng,rate=.04):
    if not 0<=rate<=1:raise ValueError('Mutation rate')
    a=np.array(a,copy=True)
    a ^= (rng.random(len(a))<rate).astype(np.int8)
    return a

@dataclass
class Individual:
    bits:np.ndarray
    age:int=0
    fitness:float=0.0
    birth:int=0
    best_epoch:int=1
    def config(self):return decode(self.bits)


def run_ga(evaluate, out='runs/ga', seed=2026, population=8,generations=6,max_age=3,
           mutation=.055,verbose=True):
    if population<4 or generations<1 or max_age<1:raise ValueError('Bad population or generations')
    rng=np.random.default_rng(seed)
    members=[Individual(rng.integers(0,2,size=12,dtype=np.int8)) for _ in range(population)]
    records=[];history=[];trace=[];best_seen=-1;stale=0
    for g in range(generations):
        scores=[]
        for i,ind in enumerate(members):
            B,act=ind.config();result=evaluate(B,act)
            ind.fitness=float(result['fitness']);ind.best_epoch=int(result.get('best_epoch',10))
            scores.append(ind.fitness)
            records.append({'generation':g,'position':i,'B':B,'activation':act,
                            'fitness':ind.fitness,'age':ind.age,'born':ind.birth,
                            'chromosome':''.join(map(str,ind.bits.tolist())),
                            'best_epoch':ind.best_epoch})
        mean=float(np.mean(scores));best=float(max(scores))
        best_seen=max(best_seen,best)
        unique=len(set(m.config() for m in members))
        history.append({'generation':g,'avg_fitness':mean,'max_fitness':best,
                        'best_so_far':best_seen,'unique_fraction':unique/population,
                        'mean_age':float(np.mean([m.age for m in members])),
                        'max_age':max(m.age for m in members)})
        if verbose:print(f'GA gen {g}/{generations-1}: meanF1={mean:.4f} maxF1={best:.4f} unique={unique}/{population}',flush=True)
        if g==generations-1:break
        # Keep the fittest eligible half (ties favor younger), applying a strict
        # age limit: any incumbent at max_age-1 expires before survivor choice.
        allowed=[m for m in members if m.age+1<max_age]
        allowed.sort(key=lambda m:(-m.fitness,m.age))
        survivors=allowed[:population//2]
        for m in survivors:m.age+=1
        next_gen=list(survivors)
        while len(next_gen)<population:
            low=min(m.fitness for m in members)
            fi=[max(0,m.fitness-low)+.01 for m in members]
            a=members[roulette_index(fi,rng)]
            b=members[roulette_index(fi,rng)]
            child,point=crossover(a.bits,b.bits,rng)
            child=mutate(child,rng,mutation)
            next_gen.append(Individual(child,age=0,birth=g+1))
            trace.append({'from_generation':g,'child_generation':g+1,
                          'parent_a':a.config(),'parent_b':b.config(),
                          'crossover_point':point,'child_config':decode(child)})
        members=next_gen
    # Assignment explicitly says BEST IN LAST GENERATION, not historical global best.
    selected=sorted(members,key=lambda m:(-m.fitness,m.config()[0],m.config()[1]))[0]
    B,act=selected.config()
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    selection={'method':'GA','B':B,'activation':act,'fitness':selected.fitness,
               'best_epoch':selected.best_epoch,'selected_generation':generations-1,
               'population':population,'generations':generations,'max_age':max_age,
               'mutation':mutation,'seed':seed,'max_historical_fitness':best_seen,
               'history':history,'last_generation_candidates':records[-population:],
               'fitness_cache_signature':getattr(evaluate,'key_prefix',None)}
    (out/'selection.json').write_text(json.dumps(selection,indent=2))
    (out/'offspring_trace.json').write_text(json.dumps(trace,indent=2))
    with (out/'population.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    with (out/'progress.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(history[0]));w.writeheader();w.writerows(history)
    print(f'GA SELECTED from last generation: B={B}, {act}, validation F1={selected.fitness:.5f}',flush=True)
    return selection

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='private_data');p.add_argument('--cache',default='runs/fitness_cache.json')
    p.add_argument('--out',default='runs/ga');p.add_argument('--population',type=int,default=8)
    p.add_argument('--generations',type=int,default=6);p.add_argument('--max-age',type=int,default=3)
    p.add_argument('--max-epochs',type=int,default=28);p.add_argument('--min-epochs',type=int,default=8)
    p.add_argument('--patience',type=int,default=5);p.add_argument('--seed',type=int,default=2026)
    args=p.parse_args()
    e=FitnessEvaluator(args.data,args.cache,seed=args.seed,max_epochs=args.max_epochs,min_epochs=args.min_epochs,patience=args.patience)
    run_ga(e,args.out,args.seed,args.population,args.generations,args.max_age)
