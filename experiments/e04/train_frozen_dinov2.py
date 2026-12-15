"""E04: frozen DINOv2 ViT-S/14 multi-task representation pilot; S01."""
from pathlib import Path
import hashlib, json, random, gc, time, shutil, sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torchvision import transforms as T
import torchvision
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

SEED, EPOCHS, BATCH, LR = 42, 15, 32, 1e-3
EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path("/kaggle/working/E04_dinov2")
OUT.mkdir(parents=True, exist_ok=True)
assert not (OUT/"history.csv").exists(), "Preserve existing E04 run before rerunning."
paths = list(Path("/kaggle/working").glob("DA04_split_manifest.csv"))
paths += list(Path("/kaggle/input").rglob("DA04_split_manifest.csv"))
matches = [p for p in paths if hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED]
assert matches, "Restore S01 manifest."
df = pd.read_csv(matches[0])
assert df.image_id.is_unique
assert df.split.value_counts().to_dict()=={"train":7207,"validation":1556,"test":1570}
assert df.groupby("group_id").split.nunique().max()==1
tr = df[df.split=="train"].reset_index(drop=True)
va = df[df.split=="validation"].reset_index(drop=True)
classes, varieties = sorted(tr.label.unique()), sorted(tr.variety.unique())
assert len(classes)==10 and set(va.variety).issubset(varieties)
assert not pd.concat([tr,va])[["age","variety"]].isna().any().any()
mu, sigma = float(tr.age.mean()), float(tr.age.std(ddof=0))
assert np.isfinite(sigma) and sigma>0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=True
assert torch.cuda.is_available()
device=torch.device("cuda:0")
for name in ("model","optimizer","ck","loss","dl","zd","zv","za","encoder","heads"):
    globals().pop(name,None)
gc.collect(); torch.cuda.empty_cache()

# Official upstream PyTorch Hub model. Record actual cached source and weights hashes.
encoder=torch.hub.load("facebookresearch/dinov2:main","dinov2_vits14",trust_repo=True)
encoder.eval().requires_grad_(False)
state = {k:v.detach().cpu() for k,v in encoder.state_dict().items()}
torch.save(state, OUT/"encoder.pt")
del state
source_dir=Path(torch.hub.get_dir())/"facebookresearch_dinov2_main"
source_hash=hashlib.sha256()
for p in sorted(source_dir.rglob("*.py")):
    source_hash.update(str(p.relative_to(source_dir)).encode()+b"\0"+p.read_bytes()+b"\0")
encoder=encoder.to(device)
tf=T.Compose([T.Resize((224,224)),T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

class Images(Dataset):
    def __init__(self, rows): self.rows=rows
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows.iloc[i]
        with Image.open(ROOT/"train_images"/r.label/r.image_id) as im:
            x=tf(im.convert("RGB"))
        return x, classes.index(r.label), varieties.index(r.variety), np.float32((r.age-mu)/sigma)

def embed(rows,name):
    features, ds, vs, ages=[],[],[],[]
    loader=DataLoader(Images(rows),batch_size=BATCH,shuffle=False,num_workers=2,pin_memory=True)
    start=time.perf_counter()
    with torch.no_grad():
        for i,(x,y,v,a) in enumerate(loader):
            z=encoder(x.to(device))
            assert z.ndim==2 and z.shape[1]==384 and torch.isfinite(z).all().item()
            features.append(z.cpu()); ds.append(y); vs.append(v); ages.append(a)
            if (i+1)%50==0: print(name,i+1,"/",len(loader),"batches",flush=True)
    result=TensorDataset(torch.cat(features),torch.cat(ds),torch.cat(vs),torch.cat(ages))
    print(name,"embeddings:",len(result),"seconds:",round(time.perf_counter()-start,2),flush=True)
    return result

train=embed(tr,"train"); val=embed(va,"validation")
config=dict(experiment="E04",architecture="DINOv2 ViT-S/14",encoder_frozen=True,
    encoder_parameters=sum(p.numel() for p in encoder.parameters()),embedding_dim=384,
    encoder_checkpoint_sha256=hashlib.sha256((OUT/"encoder.pt").read_bytes()).hexdigest(),
    hub_source="facebookresearch/dinov2:main",hub_python_source_sha256=source_hash.hexdigest(),
    manifest_sha256=EXPECTED,seed=SEED,epochs=EPOCHS,batch_size=BATCH,learning_rate=LR,
    optimizer="AdamW",weight_decay=.01,variety_weight=.2,age_weight=.2,
    resolution=[224,224],augmentation=[],classes=classes,varieties=varieties,
    age_mean=mu,age_std=sigma,selection="validation_macro_f1",
    python=sys.version,pytorch=str(torch.__version__),torchvision=str(torchvision.__version__),
    gpu=torch.cuda.get_device_name(0))
del encoder; gc.collect(); torch.cuda.empty_cache()

class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.dropout=nn.Dropout(.2)
        self.disease=nn.Linear(384,len(classes))
        self.variety=nn.Linear(384,len(varieties))
        self.age=nn.Linear(384,1)
    def forward(self,x):
        x=self.dropout(x)
        return self.disease(x),self.variety(x),self.age(x).squeeze(-1)

heads=Heads().to(device)
config["trainable_parameters"]=sum(p.numel() for p in heads.parameters())
(OUT/"config.json").write_text(json.dumps(config,indent=2))
optimizer=torch.optim.AdamW(heads.parameters(),lr=LR)
ce,mse=nn.CrossEntropyLoss(),nn.MSELoss()
tl=DataLoader(train,batch_size=BATCH,shuffle=True,generator=torch.Generator().manual_seed(SEED))
vl=DataLoader(val,batch_size=BATCH,shuffle=False)

def evaluate():
    heads.eval()
    zs,ys,vs,vps,ages,aps=[],[],[],[],[],[]
    with torch.no_grad():
        for x,y,v,a in vl:
            d,b,c=heads(x.to(device))
            zs.append(d.cpu().numpy()); ys.extend(y.tolist())
            vs.extend(v.tolist()); vps.extend(b.argmax(1).cpu().tolist())
            ages.extend(a.tolist()); aps.extend(c.cpu().tolist())
    z=np.concatenate(zs).astype(np.float64); y=np.asarray(ys)
    return z,y,np.asarray(vs),np.asarray(vps),np.asarray(ages),np.asarray(aps)

history=[]; best=-1
for epoch in range(1,EPOCHS+1):
    start=time.perf_counter(); heads.train(); total=0.
    for x,y,v,a in tl:
        x,y,v,a=[t.to(device) for t in (x,y,v,a)]
        optimizer.zero_grad(set_to_none=True)
        d,b,c=heads(x); loss=ce(d,y)+.2*ce(b,v)+.2*mse(c,a)
        assert torch.isfinite(loss).item()
        loss.backward(); optimizer.step(); total+=loss.item()*len(y)
    z,y,v,vp,a,ap=evaluate()
    pred=z.argmax(1)
    f=float(f1_score(y,pred,labels=list(range(10)),average="macro",zero_division=0))
    row=dict(epoch=epoch,train_loss=total/len(train),
        val_loss=float(np.mean(logsumexp(z,axis=1)-z[np.arange(len(y)),y])),
        val_accuracy=float(accuracy_score(y,pred)),val_macro_f1=f,
        val_variety_accuracy=float(accuracy_score(v,vp)),val_age_mae_days=float(np.mean(abs(a-ap))*sigma),
        seconds=round(time.perf_counter()-start,2))
    history.append(row); pd.DataFrame(history).to_csv(OUT/"history.csv",index=False)
    if f>best:
        best=f
        torch.save(dict(state_dict={k:v.cpu() for k,v in heads.state_dict().items()},
                        config=config,epoch=epoch,val_macro_f1=f),OUT/"best.pt")
        (OUT/"best_epoch.json").write_text(json.dumps(row,indent=2))
    print(f"Epoch {epoch:02d}/{EPOCHS} | val acc {row['val_accuracy']:.4f} | val F1 {f:.4f} | variety {row['val_variety_accuracy']:.4f} | age MAE {row['val_age_mae_days']:.2f}",flush=True)

ck=torch.load(OUT/"best.pt",map_location="cpu",weights_only=True)
heads.load_state_dict(ck["state_dict"])
z,y,v,vp,a,ap=evaluate(); pred=z.argmax(1)
assert len(y)==1556
assert abs(f1_score(y,pred,average="macro",labels=list(range(10)),zero_division=0)-ck["val_macro_f1"])<1e-6
def nll(t):
    s=z/t
    return float(np.mean(logsumexp(s,axis=1)-s[np.arange(len(y)),y]))
fit=minimize_scalar(lambda t:nll(np.exp(t)),bounds=(np.log(.05),np.log(20)),method="bounded")
assert fit.success
temperature=float(np.exp(fit.x))
def metrics(t):
    s=z/t; p=np.exp(s-logsumexp(s,axis=1,keepdims=True))
    c=p.max(1); ok=pred==y; bins=np.minimum((c*15).astype(int),14)
    reliability=[]; ece=0.
    for i in range(15):
        mask=bins==i
        if mask.any():
            acc=float(ok[mask].mean()); conf=float(c[mask].mean())
            ece+=float(mask.mean())*abs(acc-conf)
            reliability.append(dict(bin=i,count=int(mask.sum()),accuracy=acc,mean_confidence=conf))
    selective=[]
    for threshold in [.5,.6,.7,.8,.9,.95,.99]:
        accept=c>=threshold
        selective.append(dict(threshold=threshold,coverage=float(accept.mean()),
                              accuracy=float(ok[accept].mean()) if accept.any() else None))
    return dict(nll=nll(t),brier=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1))),
        ece_15_bins=ece,mean_confidence=float(c.mean()),reliability=reliability,selective=selective)
report=dict(experiment="E04.1",split="validation",manifest_sha256=EXPECTED,
    checkpoint_sha256=hashlib.sha256((OUT/"best.pt").read_bytes()).hexdigest(),
    encoder_checkpoint_sha256=config["encoder_checkpoint_sha256"],
    epoch=ck["epoch"],samples=len(y),accuracy=float((pred==y).mean()),macro_f1=ck["val_macro_f1"],
    classes=classes,temperature=temperature,before=metrics(1.),after=metrics(temperature),
    per_class=classification_report(y,pred,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0),
    confusion_matrix=confusion_matrix(y,pred,labels=list(range(10))).tolist(),
    auxiliary_metrics=dict(variety_accuracy=float(accuracy_score(v,vp)),
        variety_macro_f1=float(f1_score(v,vp,labels=list(range(len(varieties))),average="macro",zero_division=0)),
        age_mae_days=float(np.mean(abs(a-ap))*sigma),
        majority_variety_accuracy=float(np.mean(v==varieties.index(tr.variety.value_counts().idxmax()))),
        median_age_baseline_mae_days=float(np.mean(abs(va.age.to_numpy()-tr.age.median())))),
    calibration_scope="Temperature fitted and evaluated on model-selection validation set; test reserved.")
(OUT/"validation_diagnostics.json").write_text(json.dumps(report,indent=2))
np.savez_compressed(OUT/"validation_logits.npz",logits=z,labels=y,image_ids=va.image_id.to_numpy(dtype=str))
archive=shutil.make_archive("/kaggle/working/CropCare_E04_Backup","zip",OUT)
print(json.dumps({k:report[k] for k in ["epoch","samples","accuracy","macro_f1","temperature","checkpoint_sha256","auxiliary_metrics"]},indent=2))
for key in ["before","after"]:
    print(key,{k:report[key][k] for k in ["nll","brier","ece_15_bins","mean_confidence"]})
print("E04 COMPLETE. Backup:",archive,flush=True)
