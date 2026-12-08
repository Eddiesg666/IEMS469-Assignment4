import json
from pathlib import Path
import numpy as np
import pytest
import torch
from core import ACTS, Model,macro_f1,train_one
from data import labels, image_array,stratified_split
from search_ga import decode,encode,roulette_index,crossover,mutate,run_ga
from search_bo import decode_bo


def test_decode_every_B_in_range():
    for code in range(1024):
        bits=np.array([(code>>(9-i))&1 for i in range(10)]+[0,0],dtype=np.int8)
        B,act=decode(bits)
        assert 16<=B<=1024 and act=='relu'

def test_ga_activations():
    assert decode(np.array([0]*10+[0,0]))[1]=='relu'
    assert decode(np.array([0]*10+[0,1]))[1]=='sigmoid'
    assert decode(np.array([0]*10+[1,0]))[1]=='tanh'
    assert decode(np.array([0]*10+[1,1]))[1]=='tanh'

def test_round_trip_endpoints():
    for B in [16,64,128,256,512,1024]:
        for act in ACTS:
            b,a=decode(encode(B,act));assert abs(B-b)<=1 and a==act

def test_one_point_exact_genes():
    rng=np.random.default_rng(7)
    a=np.zeros(12,dtype=np.int8);b=np.ones(12,dtype=np.int8)
    for pos in range(1,12):
        c,p=crossover(a,b,rng,pos)
        assert p==pos and (c[:pos]==0).all() and (c[pos:]==1).all()

def test_crossover_endpoint_rejected():
    with pytest.raises(ValueError):crossover(np.zeros(12),np.ones(12),np.random.default_rng(1),0)

def test_mutation_bounds():
    x=np.zeros(12,dtype=np.int8)
    assert mutate(x,np.random.default_rng(1),0).sum()==0
    assert mutate(x,np.random.default_rng(1),1).sum()==12

def test_roulette_zero_is_uniform():
    rng=np.random.default_rng(99)
    vals=np.bincount([roulette_index([0,0,0,0],rng) for _ in range(2000)],minlength=4)
    assert vals.min()>400 and vals.max()<600

def test_roulette_weight_proportion():
    rng=np.random.default_rng(22)
    draws=np.bincount([roulette_index([1,3,6],rng) for _ in range(9000)],minlength=3)
    assert np.max(np.abs(draws/9000-np.array([.1,.3,.6])))<.018

def test_roulette_invalid():
    with pytest.raises(ValueError):roulette_index([1,-1],np.random.default_rng(1))

def test_bo_boundary_quantization():
    assert decode_bo(4,0)==(16,'relu')
    assert decode_bo(10,2)==(1024,'tanh')
    assert decode_bo(8,1)==(256,'sigmoid')

def test_macro_f1_exact():
    true=np.array([0,0,0,1,1,1]);pred=np.array([0,0,1,1,1,0])
    # Per-class F1=2/3; other 8 absent classes receive zero by definition.
    assert macro_f1(true,pred)==pytest.approx((2/3+2/3)/10)

def test_macro_f1_all_correct():
    y=np.tile(np.arange(10),3)
    assert macro_f1(y,y)==pytest.approx(1.0)

def test_macro_f1_imbalanced_majority():
    y=np.array([0]*90+list(range(1,10)) )
    yp=np.zeros_like(y)
    assert float(np.mean(y==yp))>.90
    assert macro_f1(y,yp)<.11

def test_macro_f1_out_of_range():
    with pytest.raises(ValueError):macro_f1([0,1],[0,11])

def test_split_no_leakage():
    y=np.repeat(np.arange(10),11)
    a,b=stratified_split(y,seed=1)
    assert set(a).isdisjoint(b) and len(a)+len(b)==110
    assert (np.bincount(y[a],minlength=10)==9).all()

def test_shapes_and_activation():
    x=torch.ones(2,784)
    for a in ACTS:assert Model(a)(x).shape==(2,10)

def test_invalid_architecture_config():
    with pytest.raises(ValueError):Model('swish')
    with pytest.raises(ValueError):encode(15,'relu')

def test_train_larger_B_and_small_final_batch():
    x=np.random.default_rng(1).random((73,784),dtype=np.float32)
    y=np.arange(73)%10
    _,res=train_one(1024,'relu',x,y,seed=1,max_epochs=1,min_epochs=1,final_epochs=1)
    assert len(res['history'])==1 and 0<=res['history'][0]['train_macro_f1']<=1

def test_valid_tiny_training_converges():
    rng=np.random.default_rng(1)
    X=np.zeros((200,784),dtype=np.float32);y=np.tile(np.array([0,1]),100)
    X[np.arange(200),y]=1.0
    m,rec=train_one(16,'relu',X,y,X,y,seed=1,lr=.2,max_epochs=8,min_epochs=2,patience=3)
    assert rec['fitness']>.15 # two classes => 0.2 max under 10-class macro-F1

def test_search_age_cap_and_selection_last_generation(tmp_path):
    def obj(b,a):return {'fitness': 1.0/(1+abs(b-256)) + (a=='tanh')*.1,'best_epoch':3}
    sel=run_ga(obj,out=str(tmp_path/'ga'),seed=5,population=6,generations=5,max_age=2,verbose=False)
    data=json.loads((tmp_path/'ga'/'population.csv').read_text().splitlines()[0].replace('generation','"generation"')) if False else None
    assert sel['selected_generation']==4
    assert all(x['age']<=1 for x in sel['last_generation_candidates'])
    assert sel['fitness']==max(x['fitness'] for x in sel['last_generation_candidates'])

def test_image_validation():
    assert image_array(np.zeros((4,28,28),dtype=np.uint8)).shape==(4,784)
    with pytest.raises(ValueError):image_array(np.zeros((4,25,25)))
    with pytest.raises(ValueError):labels([0,1,62])
