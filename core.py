"""SGD image classifier, strictly validation-only search objective, final held-out test only."""
from __future__ import annotations
import csv, json, copy, os, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from data import load_split,load_test

ACTS=('relu','sigmoid','tanh')

def macro_f1(y_true, y_pred, n_classes=10):
    """Exact unweighted mean of the class-wise F1 values, missing denominators -> 0."""
    true=np.asarray(y_true).reshape(-1); pred=np.asarray(y_pred).reshape(-1)
    if len(true)!=len(pred) or len(true)==0: raise ValueError('F1 requires nonempty equal-length labels')
    if np.any(true<0) or np.any(true>=n_classes) or np.any(pred<0) or np.any(pred>=n_classes):
        raise ValueError('Predictions/labels out of range')
    scores=[]
    for c in range(n_classes):
        tp=np.count_nonzero((true==c)&(pred==c))
        fp=np.count_nonzero((true!=c)&(pred==c))
        fn=np.count_nonzero((true==c)&(pred!=c))
        scores.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0)
    return float(np.mean(scores))

class Model(nn.Module):
    def __init__(self, activation='relu'):
        super().__init__()
        if activation not in ACTS: raise ValueError(activation)
        cls={'relu':nn.ReLU,'sigmoid':nn.Sigmoid,'tanh':nn.Tanh}[activation]
        self.net=nn.Sequential(nn.Linear(784,128),cls(),nn.Linear(128,10))
    def forward(self,x):return self.net(x)


def set_seed(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)


def full_metrics(model,X,y, batch=2048):
    model.eval();out=[]
    with torch.no_grad():
        for lo in range(0,len(y),batch):
            pred=model(torch.from_numpy(X[lo:lo+batch])).argmax(dim=1).numpy()
            out.append(pred)
    pred=np.concatenate(out)
    return {'macro_f1':macro_f1(y,pred),'accuracy':float(np.mean(pred==y)),'n':int(len(y)),
            'class_counts': np.bincount(y, minlength=10).tolist()}


def train_one(B,activation,X,y,Xval=None,yval=None, seed=2026,lr=.12,momentum=.8,
              min_epochs=8,max_epochs=28,patience=5,tol=.0015,final_epochs=None):
    if not 16<=B<=1024 or int(B)!=B:raise ValueError('B out of range or not integer')
    if activation not in ACTS:raise ValueError(activation)
    if min_epochs<1 or max_epochs<min_epochs or patience<1:raise ValueError('Invalid budget')
    if len(X)!=len(y) or len(X)==0:raise ValueError('Invalid data')
    if (Xval is None)!=(yval is None):raise ValueError('Validation X and y must be paired')
    set_seed(seed)
    torch.set_num_threads(min(2,os.cpu_count() or 1))
    model=Model(activation)
    optim=torch.optim.SGD(model.parameters(),lr=lr,momentum=momentum)
    objective=nn.CrossEntropyLoss()
    X_t=torch.from_numpy(np.asarray(X,dtype=np.float32))
    y_t=torch.from_numpy(np.asarray(y,dtype=np.int64))
    rng=np.random.default_rng(seed+71)
    has_val=Xval is not None
    history=[];best=-1;best_ep=0;best_weights=None;since=0
    epochs = int(final_epochs) if final_epochs is not None else int(max_epochs)
    for epoch in range(1,epochs+1):
        model.train();perm=rng.permutation(len(y))
        total_loss=0.0
        for i in range(0,len(perm),B):
            ids=torch.as_tensor(perm[i:i+B],dtype=torch.long)
            optim.zero_grad(set_to_none=True)
            yhat=model(X_t[ids]);loss=objective(yhat,y_t[ids]);loss.backward();optim.step()
            total_loss+=float(loss.item())*len(ids)
        train_m=full_metrics(model,X,y)
        rec={'epoch':epoch,'train_macro_f1':train_m['macro_f1'],
             'train_accuracy':train_m['accuracy'],'train_loss':total_loss/len(y)}
        if has_val:
            vm=full_metrics(model,Xval,yval)
            rec['val_macro_f1']=vm['macro_f1']; rec['val_accuracy']=vm['accuracy']
            if vm['macro_f1']>best+tol:
                best=vm['macro_f1'];best_ep=epoch
                best_weights=copy.deepcopy(model.state_dict());since=0
            else:since+=1
        history.append(rec)
        if has_val and epoch>=min_epochs and since>=patience:break
    if has_val:
        # Validation-based choice does not read held-out test data.
        model.load_state_dict(best_weights)
        return model, {'B':int(B),'activation':activation,'fitness':float(best),
                       'best_epoch':best_ep,'epochs_ran':len(history),
                       'stopped_by_plateau':bool(len(history)<max_epochs),
                       'history':history, 'seed':seed,'train_n':len(y),'val_n':len(yval)}
    return model,{'B':int(B),'activation':activation,'epochs_ran':epochs,
                  'history':history,'seed':seed,'train_n':len(y)}

class FitnessEvaluator:
    """Loads ONLY train and validation; impossible to read held-out test from this class."""
    def __init__(self,data_dir='private_data',cache_file='runs/fitness_cache.json',seed=2026,
                 max_epochs=28,min_epochs=8,patience=5):
        self.X,self.y,self.Xv,self.yv=load_split(data_dir)
        self.path=Path(cache_file);self.path.parent.mkdir(parents=True,exist_ok=True)
        self.cache=json.loads(self.path.read_text()) if self.path.exists() else {}
        self.seed=seed;self.kw=dict(max_epochs=max_epochs,min_epochs=min_epochs,patience=patience)
        metadata=json.loads((Path(data_dir)/'metadata.json').read_text())
        self.key_prefix=f"{metadata['train_source_sha256'][:12]}-s{seed}-max{max_epochs}-min{min_epochs}-p{patience}"
        self.actual_trains=0
    def __call__(self,B,act):
        B=int(B);key=f'{self.key_prefix}-{B}_{act}'
        if key not in self.cache:
            start=time.perf_counter()
            print(f'START training {key}', flush=True)
            _,rec=train_one(B,act,self.X,self.y,self.Xv,self.yv,seed=self.seed,**self.kw)
            rec['seconds']=round(time.perf_counter()-start,3)
            self.cache[key]=rec;self.actual_trains+=1
            tmp=self.path.with_suffix('.tmp')
            tmp.write_text(json.dumps(self.cache,indent=2));tmp.replace(self.path)
            print(f'FIT {key}: val macro-F1 {rec["fitness"]:.4f} best_epoch {rec["best_epoch"]} '
                  f'epochs_run {rec["epochs_ran"]} {rec["seconds"]:.1f}s',flush=True)
        return self.cache[key]


def finalize(name,selection,data_dir='private_data',out='runs',seed=2026,lr=.12,momentum=.8):
    """Only here is held-out test loaded; search module cannot call this during tuning."""
    B=int(selection['B']);act=selection['activation'];epochs=int(selection['best_epoch'])
    if epochs<1:raise ValueError('Selected epoch invalid')
    X,y,Xv,yv=load_split(data_dir)
    Xall=np.concatenate([X,Xv]);yall=np.concatenate([y,yv])
    model,rec=train_one(B,act,Xall,yall,seed=seed,lr=lr,momentum=momentum,
                         min_epochs=1,max_epochs=epochs,final_epochs=epochs)
    xt,yt=load_test(data_dir)
    test=full_metrics(model,xt,yt)
    output=Path(out)/name;output.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'batch_size':B,'activation':act,'seed':seed},output/'model.pt')
    dataset_sha=json.loads((Path(data_dir)/'metadata.json').read_text())['train_source_sha256']
    summary={'selected_config':{'B':B,'activation':act,'best_epoch':epochs},
             'dataset_sha256':dataset_sha,'test':test,'train_val_n':len(yall),'train_history':rec['history']}
    (output/'final.json').write_text(json.dumps(summary,indent=2))
    with (output/'training_epochs.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rec['history'][0]));w.writeheader();w.writerows(rec['history'])
    print(f'{name} FINAL: {B=} {act=} {epochs=} held-out test macro-F1={test["macro_f1"]:.4f}',flush=True)
    return summary
