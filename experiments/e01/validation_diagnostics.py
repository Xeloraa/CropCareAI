"""E01.3 — selected checkpoint diagnostics and validation temperature fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.models import mobilenet_v2
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path("/kaggle/working/E01_baseline")
candidates = list(Path("/kaggle/working").glob("DA04_split_manifest.csv"))
candidates += list(Path("/kaggle/input").rglob("DA04_split_manifest.csv"))
matches = [p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED]
assert matches, "Restore S01 manifest"
df = pd.read_csv(matches[0])
assert df.image_id.is_unique
assert df.split.value_counts().to_dict() == {"train":7207,"validation":1556,"test":1570}
assert df.groupby("group_id").split.nunique().max() == 1
assert torch.cuda.is_available()
device = torch.device("cuda:0")
checkpoint_path = OUT/"best.pt"
from torch.torch_version import TorchVersion

# E01 checkpoint configuration contains a TorchVersion object.
# Restrict the allowlist to this trusted, locally generated checkpoint load.
with torch.serialization.safe_globals([TorchVersion]):
    ck = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
assert ck["config"]["manifest_sha256"] == EXPECTED
assert ck["epoch"] == 15
classes = ck["classes"]
assert classes == sorted(df.loc[df.split == "train","label"].unique())
rows = df[df.split == "validation"].reset_index(drop=True)
tf = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])

class ValidationDataset(Dataset):
    def __len__(self): return len(rows)
    def __getitem__(self,i):
        r=rows.iloc[i]
        with Image.open(ROOT/"train_images"/r.label/r.image_id) as im:
            x=tf(im.convert("RGB"))
        return x, classes.index(r.label)

model=mobilenet_v2(weights=None)
model.classifier[1]=nn.Linear(model.last_channel,len(classes))
model.load_state_dict(ck["state_dict"])
model=model.to(device).eval()
loader=DataLoader(ValidationDataset(),batch_size=32,shuffle=False,num_workers=2,pin_memory=True)
zs,ys=[],[]
with torch.inference_mode():
    for x,y in loader:
        zs.append(model(x.to(device)).cpu().numpy())
        ys.append(y.numpy())
z=np.concatenate(zs).astype(np.float64)
y=np.concatenate(ys)
assert z.shape==(1556,10) and np.isfinite(z).all()
pred=z.argmax(axis=1)
acc=float(accuracy_score(y,pred))
f1=float(f1_score(y,pred,labels=list(range(10)),average="macro",zero_division=0))
assert abs(f1-ck["val_macro_f1"])<1e-6, "Checkpoint validation mismatch"

def nll(t):
    s=z/t
    return float(np.mean(logsumexp(s,axis=1)-s[np.arange(len(y)),y]))

fit=minimize_scalar(lambda log_t:nll(np.exp(log_t)),bounds=(np.log(.05),np.log(20)),method="bounded")
assert fit.success
temperature=float(np.exp(fit.x))

def metrics(t):
    s=z/t
    p=np.exp(s-logsumexp(s,axis=1,keepdims=True))
    conf=p.max(axis=1)
    correct=(pred==y)
    bins=np.minimum((conf*15).astype(int),14)
    ece=0.0
    reliability=[]
    for i in range(15):
        mask=bins==i
        if mask.any():
            a=float(correct[mask].mean())
            c=float(conf[mask].mean())
            ece+=float(mask.mean())*abs(a-c)
            reliability.append(dict(bin=i,count=int(mask.sum()),accuracy=a,mean_confidence=c))
    selective=[]
    for threshold in [.5,.6,.7,.8,.9,.95,.99]:
        accept=conf>=threshold
        selective.append(dict(threshold=threshold,coverage=float(accept.mean()),
            accuracy=float(correct[accept].mean()) if accept.any() else None))
    return dict(nll=nll(t),brier=float(np.mean(np.sum((p-np.eye(10)[y])**2,axis=1))),
                ece_15_bins=ece,mean_confidence=float(conf.mean()),
                reliability=reliability,selective=selective)

report=dict(experiment="E01.3",split="validation",manifest_sha256=EXPECTED,
    checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    epoch=ck["epoch"],samples=len(y),accuracy=acc,macro_f1=f1,classes=classes,
    per_class=classification_report(y,pred,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0),
    confusion_matrix=confusion_matrix(y,pred,labels=list(range(10))).tolist(),
    temperature=temperature,before=metrics(1.),after=metrics(temperature),
    calibration_scope="Temperature fitted and summarised on the model-selection validation set; final test reserved.")
(OUT/"validation_diagnostics.json").write_text(json.dumps(report,indent=2))
np.savez_compressed(OUT/"validation_logits.npz",logits=z,labels=y)
print(json.dumps({k:report[k] for k in ["epoch","samples","accuracy","macro_f1","temperature","checkpoint_sha256"]},indent=2))
for key in ["before","after"]:
    print(key,{k:report[key][k] for k in ["nll","brier","ece_15_bins","mean_confidence"]})
print("E01 VALIDATION DIAGNOSTICS COMPLETE")
print("Report:",OUT/"validation_diagnostics.json")
