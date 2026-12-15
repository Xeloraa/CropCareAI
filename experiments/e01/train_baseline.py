"""E01 — disease-only MobileNetV2 baseline on frozen S01."""
from pathlib import Path
import hashlib, json, random, time, sys
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from sklearn.metrics import f1_score, accuracy_score

SEED, EPOCHS, BATCH, LR = 42, 15, 32, 1e-4
EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path("/kaggle/working/E01_baseline")
OUT.mkdir(parents=True, exist_ok=True)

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
        return x, classes.index(row.label)

train_loader = DataLoader(RiceDataset("train",train_tf), batch_size=BATCH,
    shuffle=True, num_workers=2, pin_memory=True,
    generator=torch.Generator().manual_seed(SEED))
val_loader = DataLoader(RiceDataset("validation",val_tf), batch_size=BATCH,
    shuffle=False, num_workers=2, pin_memory=True)
model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2)
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
criterion = nn.CrossEntropyLoss()

config = dict(experiment="E01", split="S01", manifest_sha256=EXPECTED,
    seed=SEED, epochs=EPOCHS, batch_size=BATCH, learning_rate=LR,
    optimizer="AdamW", weight_decay=0.01, loss="unweighted_cross_entropy",
    architecture="MobileNetV2", initialization="IMAGENET1K_V2",
    resolution=[224,224], augmentation=["horizontal_flip","rotation_10deg"],
    checkpoint_selection="validation_macro_f1", classes=classes,
    python=sys.version, pytorch=torch.__version__, torchvision=torchvision.__version__,
    gpu=torch.cuda.get_device_name(0), precision="float32")
(OUT/"config.json").write_text(json.dumps(config,indent=2))
history, best = [], -1.0

for epoch in range(1,EPOCHS+1):
    start = time.perf_counter()
    model.train()
    total_loss, total = 0.0, 0
    for x,y in train_loader:
        x,y = x.to(device),y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x),y)
        if not torch.isfinite(loss).item():
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total_loss += loss.item()*len(y)
        total += len(y)

    model.eval()
    labels,predictions = [],[]
    val_loss, val_n = 0.0,0
    with torch.inference_mode():
        for x,y in val_loader:
            x,y = x.to(device),y.to(device)
            z = model(x)
            val_loss += criterion(z,y).item()*len(y)
            val_n += len(y)
            labels.extend(y.cpu().tolist())
            predictions.extend(z.argmax(1).cpu().tolist())
    score = float(f1_score(labels,predictions,labels=list(range(10)),
                           average="macro",zero_division=0))
    row = dict(epoch=epoch, train_loss=total_loss/total,
        val_loss=val_loss/val_n, val_accuracy=float(accuracy_score(labels,predictions)),
        val_macro_f1=score, seconds=round(time.perf_counter()-start,2))
    history.append(row)
    pd.DataFrame(history).to_csv(OUT/"history.csv",index=False)
    if score > best:
        best = score
        torch.save(dict(state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
            classes=classes, epoch=epoch, val_macro_f1=score, config=config), OUT/"best.pt")
        (OUT/"best_epoch.json").write_text(json.dumps(row,indent=2))
    print(f"Epoch {epoch:02d}/{EPOCHS} | train loss {row['train_loss']:.4f} | val loss {row['val_loss']:.4f} | val acc {row['val_accuracy']:.4f} | val F1 {score:.4f}",flush=True)

print("E01 TRAINING COMPLETE")
print((OUT/"best_epoch.json").read_text())
print("Outputs:",OUT)
