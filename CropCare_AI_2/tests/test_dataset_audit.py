from PIL import Image
import pandas as pd
from model import DISEASES
from dataset_audit import audit

def test_synthetic_fixture(tmp_path):
    rows=[]
    for i,label in enumerate(DISEASES):
        d=tmp_path/'train_images'/label;d.mkdir(parents=True);name=f'{i}.png';Image.new('RGB',(12,12),(i*20,40,80)).save(d/name);rows.append({'image_id':name,'label':label,'variety':'fixture','age':50})
    pd.DataFrame(rows).to_csv(tmp_path/'train.csv',index=False);r=audit(tmp_path);assert r['ready_for_training'] and r['verified_unique_hashes']==10
    (tmp_path/'train_images'/DISEASES[0]/'0.png').unlink();assert not audit(tmp_path)['ready_for_training']
