"""Hold-out test is read once per selected GA/BO configuration, never during optimization."""
import argparse,json
from pathlib import Path
from core import finalize

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',default='private_data');ap.add_argument('--out',default='runs')
    ap.add_argument('--method',choices=('ga','bo','both'),default='both')
    ap.add_argument('--seed',type=int,default=2026)
    a=ap.parse_args()
    for method in (('ga','bo') if a.method=='both' else (a.method,)):
        src=Path(a.out)/method/'selection.json'
        if not src.exists():
            print(f'SKIP {method}: run the {method.upper()} search first');continue
        sel=json.loads(src.read_text())
        md=json.loads((Path(a.data)/'metadata.json').read_text())
        signature=sel.get('fitness_cache_signature')
        if signature and not signature.startswith(md['train_source_sha256'][:12]):
            raise RuntimeError(f'{method} selection belongs to DIFFERENT dataset; rerun search.')
        finalize(method,sel,a.data,a.out,a.seed)
