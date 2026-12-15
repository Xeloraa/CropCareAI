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

SEED, EPOCHS, BATCH, LR = 42, 15, 32, 1e-4
EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path("/kaggle/working/E03_efficientnetv2s")
OUT.mkdir(parents=True, exist_ok=True)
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
