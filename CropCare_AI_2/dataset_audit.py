"""Read-only preflight for the authorised local Paddy Doctor labeled dataset."""
import argparse, hashlib, json
from pathlib import Path
from collections import Counter, defaultdict
import pandas as pd
from PIL import Image
from model import DISEASES

def audit(root):
    root=Path(root);df=pd.read_csv(root/'train.csv');required=['image_id','label','variety','age']
    if not set(required)<=set(df.columns):raise ValueError('Required columns missing')
    if df[required].isna().any().any():raise ValueError('Missing labels or metadata')
    if df.image_id.duplicated().any():raise ValueError('Repeated image_id')
    if set(df.label)!=set(DISEASES):raise ValueError('Unexpected or incomplete class set')
    ages=pd.to_numeric(df.age,errors='raise');
    if not ages.map(lambda a:0<=a<float('inf')).all():raise ValueError('Invalid ages')
    hashes=defaultdict(list);issues=[];dimensions=Counter()
    for r in df.itertuples():
        if Path(r.image_id).name!=r.image_id or '/' in r.image_id or '\\' in r.image_id:raise ValueError('Unsafe filename')
        p=root/'train_images'/r.label/r.image_id
        try:
            blob=p.read_bytes();h=hashlib.sha256(blob).hexdigest()
            with Image.open(p) as im: dimensions[f'{im.width}x{im.height}']+=1;im.verify()
            hashes[h].append((r.image_id,r.label,str(r.variety),float(r.age)))
        except Exception as e:issues.append({'image_id':r.image_id,'error':type(e).__name__})
    conflicts=[v for v in hashes.values() if len({tuple(x[1:]) for x in v})>1];return {'rows':len(df),'class_counts':{str(k):int(v) for k,v in df.label.value_counts().items()},'variety_counts':{str(k):int(v) for k,v in df.variety.value_counts().items()},'dimensions':dict(dimensions),'verified_unique_hashes':len(hashes),'duplicate_groups':sum(len(v)>1 for v in hashes.values()),'conflicting_duplicate_groups':conflicts,'unreadable':issues,'ready_for_training':not conflicts and not issues,'limitations':'Exact-byte checks only; near-duplicates and farm-level leakage are not ruled out.'}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('--out',type=Path,default=Path('dataset_audit.json'));a=p.parse_args();r=audit(a.data);a.out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2));raise SystemExit(0 if r['ready_for_training'] else 1)
