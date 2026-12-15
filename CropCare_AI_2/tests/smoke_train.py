"""Synthetic end-to-end plumbing test only; does not measure disease accuracy."""
import tempfile,sys,subprocess,os,json
from pathlib import Path
import numpy as np,pandas as pd
from PIL import Image
from model import DISEASES,load_checkpoint

def main():
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);data=root/'data';rows=[];rng=np.random.default_rng(42)
        for i,label in enumerate(DISEASES):
            folder=data/'train_images'/label;folder.mkdir(parents=True)
            for j in range(12):
                name=f'{i}_{j}.png';Image.fromarray(rng.integers(0,256,(48,48,3),dtype=np.uint8)).save(folder/name)
                rows.append({'image_id':name,'label':label,'variety':f'V{j%2}','age':40+j})
        pd.DataFrame(rows).to_csv(data/'train.csv',index=False)
        out=root/'output';subprocess.run([sys.executable,'train.py','--data',str(data),'--out',str(out),'--epochs','1','--batch','16','--no-pretrained'],check=True,stdout=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
        m=json.loads((out/'metrics.json').read_text());assert sum(m['split_sizes'])==120;assert len(m['confusion_matrix'])==10;assert len(pd.read_csv(out/'test_predictions.csv'))==m['split_sizes'][2];load_checkpoint(out/'cropcare.pt');print('PASS: synthetic training, held-out evaluation, predictions export and checkpoint reload. No synthetic weights retained.')
if __name__=='__main__':main()
