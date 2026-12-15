"""E03 — matched EfficientNetV2-S multi-task architecture pilot on frozen S01."""
from pathlib import Path
import hashlib, json, random, time, sys, gc
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.models import efficientnet_v2_s, EfficientNet_V2_S_Weights
from sklearn.metrics import f1_score, accuracy_score

# Change only SEED to 44 for the second replication.
SEED, EPOCHS, BATCH, LR = 43, 15, 32, 1e-4
assert SEED in (43, 44), "Use the predeclared replication seeds."
EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path(f"/kaggle/working/E03_efficientnetv2s_seed{SEED}")
OUT.mkdir(parents=True, exist_ok=False)  # Never overwrite a previous run.
assert not (OUT/"history.csv").exists(), "Existing E03 history found; preserve it before a new run."

candidates = list(Path("/kaggle/working").glob("DA04_split_manifest.csv"))
candidates += list(Path("/kaggle/input").rglob("DA04_split_manifest.csv"))
matches = [p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED]
assert matches, "Restore S01 manifest"
df = pd.read_csv(matches[0])
assert df.image_id.is_unique
assert df.split.value_counts().to_dict() == {"train":7207,"validation":1556,"test":1570}
assert df.groupby("group_id").split.nunique().max() == 1
classes = sorted(df.loc[df.split == "train", "label"].unique())
assert len(classes) == 10
train_rows = df[df.split == "train"]
val_rows = df[df.split == "validation"]
assert not pd.concat([train_rows,val_rows])[["variety","age"]].isna().any().any()
varieties = sorted(train_rows.variety.unique())
assert set(val_rows.variety).issubset(varieties)
age_mean = float(train_rows.age.mean())
age_std = float(train_rows.age.std(ddof=0))
assert np.isfinite(age_std) and age_std > 0
W_VARIETY, W_AGE = 0.2, 0.2
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
assert torch.cuda.is_available()
device = torch.device("cuda:0")

norm = T.Normalize([.485,.456,.406],[.229,.224,.225])
train_tf = T.Compose([T.Resize((224,224)), T.RandomHorizontalFlip(),
                      T.RandomRotation(10), T.ToTensor(), norm])
val_tf = T.Compose([T.Resize((224,224)), T.ToTensor(), norm])

class RiceDataset(Dataset):
    def __init__(self, split, tf):
        self.rows = df[df.split == split].reset_index(drop=True)
        self.tf = tf
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, i):
        row = self.rows.iloc[i]
        with Image.open(ROOT / "train_images" / row.label / row.image_id) as im:
            x = self.tf(im.convert("RGB"))
        return x, classes.index(row.label), varieties.index(row.variety), np.float32((row.age-age_mean)/age_std)

train_loader = DataLoader(RiceDataset("train",train_tf), batch_size=BATCH,
    shuffle=True, num_workers=2, pin_memory=True,
    generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(RiceDataset("validation",val_tf), batch_size=BATCH,
    shuffle=False, num_workers=2, pin_memory=True)
# Release model/optimizer references retained by earlier notebook cells.
for name in ("model", "optimizer", "ck", "loss", "dl", "zd", "zv", "za"):
    globals().pop(name, None)
gc.collect()
torch.cuda.empty_cache()
model = efficientnet_v2_s(weights=EfficientNet_V2_S_Weights.IMAGENET1K_V1)
features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(features, len(classes))

class MultiHead(nn.Module):
    def __init__(self, original, features):
        super().__init__()
        self.dropout = original[0]
        self.disease = original[1]
        self.variety = nn.Linear(features, len(varieties))
        self.age = nn.Linear(features, 1)
    def forward(self, x):
        x = self.dropout(x)
        return self.disease(x), self.variety(x), self.age(x).squeeze(-1)

model.classifier = MultiHead(model.classifier, features)
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()
age_loss = nn.MSELoss()

config = dict(experiment="E03", split="S01", manifest_sha256=EXPECTED,
    seed=SEED, epochs=EPOCHS, batch_size=BATCH, learning_rate=LR,
    optimizer="AdamW", weight_decay=0.01, loss="disease_ce_plus_weighted_variety_ce_and_standardized_age_mse",
    variety_weight=W_VARIETY, age_weight=W_AGE, varieties=varieties,
    age_mean=age_mean, age_std=age_std,
    architecture="EfficientNetV2-S", initialization="IMAGENET1K_V1",
    parameter_count=sum(p.numel() for p in model.parameters()),
    trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
    resolution=[224,224], augmentation=["horizontal_flip","rotation_10deg"],
    checkpoint_selection="validation_macro_f1", classes=classes,
    python=sys.version, pytorch=str(torch.__version__), torchvision=str(torchvision.__version__),
    gpu=torch.cuda.get_device_name(0), precision="float32")
config["replication_seed"] = SEED
config["training_source_blob"] = "20510cc025f78827df4894c4bcd13e7b70da82cd"
config["diagnostics_source_blob"] = "db86f93a982372de559a4ad52437ca509fbf1f28"
(OUT/"config.json").write_text(json.dumps(config,indent=2))
history, best = [], -1.0
print("E03 parameters:", config["parameter_count"], flush=True)
print("GPU:", config["gpu"], flush=True)

for epoch in range(1,EPOCHS+1):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    model.train()
    total_loss, disease_total, total = 0.0, 0.0, 0
    for x,y,v,a in train_loader:
        x,y,v,a = x.to(device),y.to(device),v.to(device),a.to(device)
        optimizer.zero_grad(set_to_none=True)
        zd,zv,za = model(x)
        dl = criterion(zd,y)
        loss = dl + W_VARIETY*criterion(zv,v) + W_AGE*age_loss(za,a)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total_loss += loss.item()*len(y)
        disease_total += dl.item()*len(y)
        total += len(y)

    model.eval()
    labels,predictions = [],[]
    val_loss, val_n = 0.0,0
    variety_correct, age_abs = 0,0.0
    with torch.inference_mode():
        for x,y,v,a in val_loader:
            x,y,v,a = x.to(device),y.to(device),v.to(device),a.to(device)
            z,zv,za = model(x)
            variety_correct += int((zv.argmax(1)==v).sum().item())
            age_abs += (za-a).abs().sum().item()*age_std
            val_loss += criterion(z,y).item()*len(y)
            val_n += len(y)
            labels.extend(y.cpu().tolist())
            predictions.extend(z.argmax(1).cpu().tolist())
    score = float(f1_score(labels,predictions,labels=list(range(10)),
                           average="macro",zero_division=0))
    torch.cuda.synchronize(device)
    row = dict(epoch=epoch,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device)/1024**3, train_loss=total_loss/total, train_disease_loss=disease_total/total,
        val_variety_accuracy=variety_correct/val_n, val_age_mae_days=age_abs/val_n,
        val_loss=val_loss/val_n, val_accuracy=float(accuracy_score(labels,predictions)),
        val_macro_f1=score, seconds=round(time.perf_counter()-start,2))
    history.append(row)
    pd.DataFrame(history).to_csv(OUT/"history.csv",index=False)
    if score > best:
        best = score
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
            classes=classes, epoch=epoch, val_macro_f1=score, config=config), OUT/"best.pt")
        (OUT/"best_epoch.json").write_text(json.dumps(row,indent=2))
    print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f} | val acc {row['val_accuracy']:.4f} | val F1 {score:.4f} | variety acc {row['val_variety_accuracy']:.4f} | age MAE {row['val_age_mae_days']:.2f} days | peak VRAM {row['peak_allocated_gib']:.2f} GiB",flush=True)

print("E03 TRAINING COMPLETE")
print((OUT/"best_epoch.json").read_text())
print("Outputs:",OUT)

# Back up the training artifacts before the diagnostics stage.
import shutil, os, gc
from zipfile import ZipFile
from IPython.display import FileLink, display
archive_base = Path(f"/kaggle/working/CropCare_E03_seed{SEED}_Backup")
def save_replication_archive():
    temporary = Path(shutil.make_archive(str(archive_base)+".tmp", "zip", OUT))
    with ZipFile(temporary) as archive:
        assert archive.testzip() is None
    os.replace(temporary, archive_base.with_suffix(".zip"))
    print("Backup:", archive_base.with_suffix(".zip"), flush=True)
save_replication_archive()
for _name in ("model", "optimizer", "loss", "dl", "zd", "zv", "za"):
    globals().pop(_name, None)
gc.collect()
torch.cuda.empty_cache()

# Inference and temperature fitting on the selected replication checkpoint.
"""E03.1 — EfficientNetV2-S checkpoint diagnostics and temperature fitting."""
from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from torchvision.models import efficientnet_v2_s
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path(f"/kaggle/working/E03_efficientnetv2s_seed{SEED}")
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
assert ck["epoch"] == json.loads((OUT/"best_epoch.json").read_text())["epoch"]
assert ck["config"]["seed"] == SEED
assert ck["config"]["replication_seed"] == SEED
assert ck["config"]["experiment"] == "E03"
classes = ck["classes"]
assert classes == sorted(df.loc[df.split == "train","label"].unique())
varieties = ck["config"]["varieties"]
age_mean = ck["config"]["age_mean"]
age_std = ck["config"]["age_std"]
train_rows = df[df.split == "train"]
assert varieties == sorted(train_rows.variety.unique())
rows = df[df.split == "validation"].reset_index(drop=True)
tf = T.Compose([T.Resize((224,224)), T.ToTensor(), T.Normalize([.485,.456,.406],[.229,.224,.225])])

class ValidationDataset(Dataset):
    def __len__(self): return len(rows)
    def __getitem__(self,i):
        r=rows.iloc[i]
        with Image.open(ROOT/"train_images"/r.label/r.image_id) as im:
            x=tf(im.convert("RGB"))
        return x, classes.index(r.label), varieties.index(r.variety), float(r.age)

model=efficientnet_v2_s(weights=None)
features=model.classifier[1].in_features
model.classifier[1]=nn.Linear(features,len(classes))
class MultiHead(nn.Module):
    def __init__(self, original, features):
        super().__init__()
        self.dropout = original[0]
        self.disease = original[1]
        self.variety = nn.Linear(features, len(varieties))
        self.age = nn.Linear(features, 1)
    def forward(self, x):
        x = self.dropout(x)
        return self.disease(x), self.variety(x), self.age(x).squeeze(-1)

model.classifier = MultiHead(model.classifier, features)
model.load_state_dict(ck["state_dict"])
model=model.to(device).eval()
loader=DataLoader(ValidationDataset(),batch_size=32,shuffle=False,num_workers=2,pin_memory=True)
zs,ys,vs,vpreds,ages,apreds=[],[],[],[],[],[]
with torch.inference_mode():
    for x,y,v,a in loader:
        zd,zv,za = model(x.to(device))
        zs.append(zd.cpu().numpy())
        ys.append(y.numpy())
        vs.extend(v.tolist())
        vpreds.extend(zv.argmax(1).cpu().tolist())
        ages.extend(a.tolist())
        apreds.extend((za.cpu().double()*age_std+age_mean).tolist())
majority = varieties.index(train_rows.variety.value_counts().idxmax())
age_median = float(train_rows.age.median())
aux = dict(variety_accuracy=float(accuracy_score(vs,vpreds)),
    variety_macro_f1=float(f1_score(vs,vpreds,labels=list(range(len(varieties))),average="macro",zero_division=0)),
    majority_variety_accuracy=float(np.mean(np.asarray(vs)==majority)),
    age_mae_days=float(np.mean(np.abs(np.asarray(ages)-np.asarray(apreds)))),
    median_age_baseline_mae_days=float(np.mean(np.abs(np.asarray(ages)-age_median))))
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

report=dict(experiment="E03.1",auxiliary_metrics=aux,split="validation",manifest_sha256=EXPECTED,
    checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
    epoch=ck["epoch"],samples=len(y),accuracy=acc,macro_f1=f1,classes=classes,
    per_class=classification_report(y,pred,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0),
    confusion_matrix=confusion_matrix(y,pred,labels=list(range(10))).tolist(),
    temperature=temperature,before=metrics(1.),after=metrics(temperature),
    calibration_scope="Temperature fitted and summarised on the model-selection validation set; final test reserved.")
(OUT/"validation_diagnostics.json").write_text(json.dumps(report,indent=2))
np.savez_compressed(OUT/"validation_logits.npz",logits=z,labels=y,image_ids=rows.image_id.to_numpy(dtype=str))
print(json.dumps({k:report[k] for k in ["epoch","samples","accuracy","macro_f1","temperature","checkpoint_sha256"]},indent=2))
for key in ["before","after"]:
    print(key,{k:report[key][k] for k in ["nll","brier","ece_15_bins","mean_confidence"]})
print("Auxiliary metrics:",json.dumps(aux,indent=2))
print("E03 VALIDATION DIAGNOSTICS COMPLETE")
print("Report:",OUT/"validation_diagnostics.json")

# Refresh archive with diagnostics and display a relative download link.
report["seed"] = SEED
(OUT/"validation_diagnostics.json").write_text(json.dumps(report,indent=2))
save_replication_archive()
os.chdir("/kaggle/working")
print("REPLICATION COMPLETE:", "E03", "seed", SEED)
display(FileLink(archive_base.with_suffix(".zip").name))
