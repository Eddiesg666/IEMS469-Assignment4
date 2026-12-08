"""Assignment 4 digit-only EMNIST dataset preparation. Test labels never enter tuning."""
from __future__ import annotations
import argparse, hashlib, json, os, zipfile
from pathlib import Path
import numpy as np

TRAIN_NAMES = ('train X.npy', 'train_X.npy', 'trainX.npy')
LABEL_NAMES = ('train y.npy', 'train_y.npy', 'trainy.npy')
TEST_NAMES = ('test X.npy', 'test_X.npy', 'testX.npy')
TEST_LABEL_NAMES = ('test y.npy', 'test_y.npy', 'testy.npy')


def find_file(folder: Path, names):
    for n in names:
        opts = list(folder.rglob(n))
        if opts:
            return opts[0]
    raise FileNotFoundError(f'Cannot find {names} in {folder}')


def image_array(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 4 and x.shape[-1] == 1:
        x = x[...,0]
    if x.ndim == 3 and x.shape[1:] == (28,28):
        x = x.reshape(-1, 784)
    if x.ndim != 2 or x.shape[1] != 784:
        raise ValueError(f'Expected (N,28,28) or (N,784), received {x.shape}')
    if not np.all(np.isfinite(x)):
        raise ValueError('Nonfinite pixel values')
    if x.min() >= 0 and x.max() <= 1.001:
        pass
    elif x.min() >= 0 and x.max() <= 255:
        x = x / 255.0
    else:
        raise ValueError('Unexpected pixel range; expected [0,1] or [0,255]')
    return x.astype(np.float32, copy=False)


def labels(y):
    y = np.asarray(y).reshape(-1)
    if not np.all(np.isfinite(y)) or not np.all(y == y.astype(np.int64)):
        raise ValueError('Labels must be integer and finite')
    y = y.astype(np.int64)
    if len(y)==0 or y.min() < 0 or y.max() > 9:
        raise ValueError('Digit-only labels must be 0..9')
    if not np.all(np.bincount(y, minlength=10) > 0):
        raise ValueError('All ten digit classes are required')
    return y


def load_four_files(folder):
    folder = Path(folder)
    xtr = image_array(np.load(find_file(folder,TRAIN_NAMES),allow_pickle=False))
    ytr = labels(np.load(find_file(folder,LABEL_NAMES),allow_pickle=False))
    xte = image_array(np.load(find_file(folder,TEST_NAMES),allow_pickle=False))
    yte = labels(np.load(find_file(folder,TEST_LABEL_NAMES),allow_pickle=False))
    return xtr,ytr,xte,yte



def load_course_two_files(folder):
    """Load the instructor's ORIGINAL Assignment 3 .npy object arrays.

    Each training array item is one writer dictionary with keys images, labels.
    The one test item contains the independently held-out test set.  Because
    Assignment 4 is DIGITS ONLY, retain labels 0..9 and discard other labels.
    """
    folder=Path(folder)
    train_path=find_file(folder,('train_data.npy',))
    test_path=find_file(folder,('test_data.npy',))
    train_records=np.load(train_path,allow_pickle=True)
    test_records=np.load(test_path,allow_pickle=True)
    if train_records.ndim!=1 or len(train_records)!=100:
        raise ValueError('Expected exactly 100 writer records in train_data.npy')
    if test_records.ndim!=1 or len(test_records)!=1:
        raise ValueError('Expected exactly one held-out test record in test_data.npy')
    def select_digits(record):
        if not isinstance(record,dict) or 'images' not in record or 'labels' not in record:
            raise ValueError('Expected a record containing images and labels')
        y=np.asarray(record['labels'],dtype=np.int64).reshape(-1)
        x=np.asarray(record['images'],dtype=np.float32)
        if len(x)!=len(y):
            raise ValueError('Image/label count mismatch in writer record')
        is_digit=(y>=0)&(y<10)
        return x[is_digit], y[is_digit]
    train_parts=[select_digits(r) for r in train_records]
    test_x,test_y=select_digits(test_records[0])
    train_x=np.concatenate([a for a,_ in train_parts])
    train_y=np.concatenate([b for _,b in train_parts])
    return image_array(train_x),labels(train_y),image_array(test_x),labels(test_y)

def load_assignment3_zip(zip_path):
    """Construct a PROVISIONAL A4-style dataset from the attached A3 62-class archive."""
    import io
    with zipfile.ZipFile(zip_path) as z:
        tn = next(n for n in z.namelist() if n.endswith('train_data.npy'))
        en = next(n for n in z.namelist() if n.endswith('test_data.npy'))
        tr = np.load(io.BytesIO(z.read(tn)),allow_pickle=True)
        te = np.load(io.BytesIO(z.read(en)),allow_pickle=True)
    train_x=[]; train_y=[]
    for rec in tr:
        y=np.asarray(rec['labels'],dtype=np.int64)
        mask=(y>=0)&(y<10)
        train_x.append(np.asarray(rec['images'],dtype=np.float32)[mask]); train_y.append(y[mask])
    tx=np.asarray(te[0]['images'],dtype=np.float32); ty=np.asarray(te[0]['labels'],dtype=np.int64)
    test_mask=(ty>=0)&(ty<10)
    return (image_array(np.concatenate(train_x)), labels(np.concatenate(train_y)),
            image_array(tx[test_mask]), labels(ty[test_mask]))


def stratified_split(y, seed=2026):
    rng = np.random.default_rng(seed)
    tr=[]; va=[]
    for c in range(10):
        inds = np.flatnonzero(y==c)
        rng.shuffle(inds)
        k=int(round(0.2*len(inds)))
        k=max(1,min(len(inds)-1,k))
        va.extend(inds[:k]); tr.extend(inds[k:])
    tr=np.array(sorted(tr),dtype=np.int64); va=np.array(sorted(va),dtype=np.int64)
    assert not set(tr).intersection(va)
    assert len(tr)+len(va)==len(y)
    return tr,va


def prepare(source, output='private_data', mode='four', seed=2026, invert=False):
    if mode=='four':
        x,y,xt,yt=load_four_files(source)
        origin='official_four_npy'
    elif mode=='two':
        x,y,xt,yt=load_course_two_files(source)
        origin='official_assignment3_two_npy_digit_subset'
    elif mode=='assignment3':
        x,y,xt,yt=load_assignment3_zip(source)
        origin='derived_assignment3_62_class_archive_PROVISIONAL'
    else: raise ValueError(mode)
    if len(x)!=len(y) or len(xt)!=len(yt): raise ValueError('Image/label length mismatch')
    if invert: x=1.0-x; xt=1.0-xt
    ti,vi=stratified_split(y,seed)
    path=Path(output); path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/'train.npz',X=x[ti],y=y[ti],source_index=ti)
    np.savez_compressed(path/'val.npz',X=x[vi],y=y[vi],source_index=vi)
    np.savez_compressed(path/'test.npz',X=xt,y=yt)
    data={'source':origin,'source_path':str(source),'seed':seed,'invert':bool(invert),
          'train_n':len(ti),'val_n':len(vi),'test_n':len(yt),
          'train_distribution':np.bincount(y[ti],minlength=10).tolist(),
          'val_distribution':np.bincount(y[vi],minlength=10).tolist(),
          'train_source_sha256':hashlib.sha256(x.tobytes()+y.tobytes()).hexdigest()}
    (path/'metadata.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))
    return data


def load_split(path='private_data'):
    p=Path(path)
    with np.load(p/'train.npz') as f: a,b=f['X'].copy(),f['y'].copy()
    with np.load(p/'val.npz') as f: c,d=f['X'].copy(),f['y'].copy()
    return a,b,c,d


def load_test(path='private_data'):
    with np.load(Path(path)/'test.npz') as f:
        return f['X'].copy(),f['y'].copy()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',required=True,help='Directory with TWO instructor A3 files, FOUR A4 files, or Assignment3-data.zip')
    ap.add_argument('--mode',choices=('two','four','assignment3'),default='four')
    ap.add_argument('--out',default='private_data')
    ap.add_argument('--invert',action='store_true')
    ap.add_argument('--seed',type=int,default=2026)
    args=ap.parse_args()
    prepare(args.source,args.out,args.mode,args.seed,args.invert)
