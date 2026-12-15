"""Train using the official labeled Paddy Doctor CSV and folder tree. No competition test labels assumed."""
import argparse, hashlib, json, random
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, mean_absolute_error, classification_report
from model import CropNet,DISEASES,transform

def split_data(df):
    # Exact duplicate bytes are deduplicated before splitting. Near-duplicates and farm-level leakage remain limitations.
    train,rest=train_test_split(df,test_size=.30,random_state=42,stratify=df.label)
    val,test=train_test_split(rest,test_size=.50,random_state=42,stratify=rest.label)
    return train,val,test

class Paddy(Dataset):
    def __init__(self,df,varieties,mean,std,train=False):
        self.df=df.reset_index(drop=True); self.varieties=varieties; self.mean=mean;self.std=std;self.tf=transform(train)
    def __len__(self):return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(r.path) as im: x=self.tf(im.convert('RGB'))
        return x,DISEASES.index(r.label),self.varieties.index(r.variety),(float(r.age)-self.mean)/self.std

def collect(net,loader,device):
    net.eval(); out=[[] for _ in range(6)]
    with torch.inference_mode():
        for x,d,v,a in loader:
            z,w,b=net(x.to(device))
            for bucket,item in zip(out,[z.cpu(),w.cpu(),b.cpu(),d,v,a]):bucket.append(item)
    return [torch.cat(x) for x in out]

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,default=Path('models'));p.add_argument('--epochs',type=int,default=12);p.add_argument('--batch',type=int,default=32);p.add_argument('--no-pretrained',action='store_true');a=p.parse_args()
    if a.epochs<1 or a.batch<2: p.error('epochs >= 1 and batch >= 2 required')
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    df=pd.read_csv(a.data/'train.csv');df['age']=pd.to_numeric(df.age,errors='raise')
    if df[['image_id','label','variety','age']].isna().any().any() or set(df.label)!=set(DISEASES):raise ValueError('Incomplete or unexpected dataset labels')
    df['variety']=df.variety.astype(str)
    if not np.isfinite(df.age).all() or (df.age<0).any():raise ValueError('Invalid age values')
    if any(Path(i).name!=i for i in df.image_id):raise ValueError('Invalid image filenames')
    df['path']=[str(a.data/'train_images'/l/i) for l,i in zip(df.label,df.image_id)]
    df['sha256']=[hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in df.path]
    for _,g in df.groupby('sha256'):
        if len(g[['label','variety','age']].drop_duplicates())>1:raise ValueError('Conflicting labels on duplicate images')
    df=df.drop_duplicates('sha256').reset_index(drop=True)
    tr,va,te=split_data(df);varieties=sorted(tr.variety.unique().tolist());mean=float(tr.age.mean());std=max(float(tr.age.std()),1.)
    if not set(df.variety).issubset(varieties):raise ValueError('A variety is missing from the training partition')
    a.out.mkdir(parents=True,exist_ok=True)
    for name,part in [('train',tr),('validation',va),('test',te)]:part[['image_id','label','variety','age','sha256']].to_csv(a.out/f'{name}_split.csv',index=False)
    loaders=[DataLoader(Paddy(x,varieties,mean,std,i==0),batch_size=a.batch,shuffle=i==0,num_workers=0,generator=torch.Generator().manual_seed(42+i)) for i,x in enumerate([tr,va,te])]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');net=CropNet(len(varieties),not a.no_pretrained).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=1e-4);ce=nn.CrossEntropyLoss();huber=nn.SmoothL1Loss();best=-1;history=[]
    for epoch in range(a.epochs):
        net.train()
        for x,d,v,b in loaders[0]:
            if len(x)==1:continue
            x,d,v,b=x.to(device),d.to(device),v.to(device),b.float().to(device)
            opt.zero_grad();z,w,c=net(x);loss=ce(z,d)+.4*ce(w,v)+.2*huber(c,b);loss.backward();opt.step()
        z,w,c,d,v,b=collect(net,loaders[1],device);score=f1_score(d,z.argmax(1),average='macro');history.append({'epoch':epoch+1,'validation_macro_f1':float(score)});print(history[-1],flush=True)
        if score>best:best=score;state={k:t.detach().cpu().clone() for k,t in net.state_dict().items()}
    net.load_state_dict(state);z,_,_,d,_,_=collect(net,loaders[1],device)
    # Temperature fitted only on validation data. Threshold is provisional, not a guarantee of correctness.
    candidates=np.geomspace(.25,8,81);temp=float(min(candidates,key=lambda t:float(ce(z/float(t),d))))
    z,w,c,d,v,b=collect(net,loaders[2],device);probs=(z/temp).softmax(1);conf,pred=probs.max(1);accepted=conf>=.75
    ece=0.
    for lo,hi in zip(np.linspace(0,1,16)[:-1],np.linspace(0,1,16)[1:]):
        mask=(conf>lo)&(conf<=hi)
        if mask.any():ece+=float(mask.float().mean()*abs(conf[mask].mean()-(pred[mask]==d[mask]).float().mean()))
    metrics={'split_sizes':[len(tr),len(va),len(te)],'disease_accuracy':float(accuracy_score(d,pred)),'macro_f1':float(f1_score(d,pred,average='macro')),'variety_accuracy':float(accuracy_score(v,w.argmax(1))),'age_mae_days':float(mean_absolute_error(b.numpy()*std+mean,c.numpy()*std+mean)),'ece_15_bins':ece,'coverage_at_0.75':float(accepted.float().mean()),'accepted_accuracy':float((pred[accepted]==d[accepted]).float().mean()) if accepted.any() else None,'confusion_matrix':confusion_matrix(d,pred,labels=list(range(len(DISEASES)))).tolist(),'history':history,'temperature':temp,'pretrained':not a.no_pretrained,'limitations':'Image-level split; no farm-level grouping or independent Myanmar field validation.'}
    metrics['class_report']=classification_report(d,pred,labels=list(range(len(DISEASES))),target_names=DISEASES,output_dict=True,zero_division=0)
    metrics['selective_performance']=[{'threshold':t,'coverage':float((conf>=t).float().mean()),'accuracy':float((pred[conf>=t]==d[conf>=t]).float().mean()) if (conf>=t).any() else None} for t in [.5,.6,.7,.75,.8,.9,.95]]
    metrics['label_order']=DISEASES
    pd.DataFrame({'image_id':te.image_id.tolist(),'true_label':[DISEASES[i] for i in d.tolist()],'predicted_label':[DISEASES[i] for i in pred.tolist()],'confidence':conf.tolist(),'accepted':accepted.tolist()}).to_csv(a.out/'test_predictions.csv',index=False)
    torch.save({'state_dict':state,'diseases':DISEASES,'varieties':varieties,'age_mean':mean,'age_std':std,'temperature':temp,'threshold':.75},a.out/'cropcare.pt');(a.out/'metrics.json').write_text(json.dumps(metrics,indent=2));print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
