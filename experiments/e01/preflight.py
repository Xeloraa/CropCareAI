"""E01.1: frozen-manifest and single-GPU integration preflight."""
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd
from PIL import Image
import torch
from torch import nn
from torchvision import transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
import torchvision

EXPECTED = "404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4"
ROOT = Path("/kaggle/input/competitions/paddy-disease-classification")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
candidates = list(OUT.glob("DA04_split_manifest.csv"))
candidates += list(Path("/kaggle/input").rglob("DA04_split_manifest.csv"))
matches = [p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == EXPECTED]
assert matches, "Restore the original S01 manifest before continuing."
manifest = pd.read_csv(matches[0])
assert manifest["image_id"].is_unique
assert manifest["split"].value_counts().to_dict() == {"train": 7207, "validation": 1556, "test": 1570}
assert manifest.groupby("group_id")["split"].nunique().max() == 1
train = manifest.loc[manifest["split"] == "train"]
classes = sorted(train["label"].unique())
assert len(classes) == 10
assert torch.cuda.is_available()
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
device = torch.device("cuda:0")
weights = MobileNet_V2_Weights.IMAGENET1K_V2
model = mobilenet_v2(weights=weights)
model.classifier[1] = nn.Linear(model.last_channel, len(classes))
model = model.to(device).train()
tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
images, labels = [], []
for row in train.sample(n=32, random_state=42).itertuples(index=False):
    with Image.open(ROOT / "train_images" / row.label / row.image_id) as img:
        images.append(tf(img.convert("RGB")))
    labels.append(classes.index(row.label))
x = torch.stack(images).to(device)
y = torch.tensor(labels, dtype=torch.long, device=device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
before = model.classifier[1].weight.detach().clone()
optimizer.zero_grad(set_to_none=True)
logits = model(x)
assert logits.shape == (32, 10)
loss = nn.CrossEntropyLoss()(logits, y)
assert torch.isfinite(loss).item()
loss.backward()
assert all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
optimizer.step()
assert not torch.equal(before, model.classifier[1].weight.detach())
report = {
    "python": sys.version.split()[0],
    "pytorch": torch.__version__,
    "torchvision": torchvision.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "gpu_count": torch.cuda.device_count(),
    "manifest_sha256": EXPECTED,
    "initialization": weights.name,
    "input_shape": list(x.shape),
    "output_shape": list(logits.shape),
    "finite_loss": True,
    "finite_gradients": True,
    "optimizer_step": "passed",
    "batch_loss": float(loss.detach().cpu()),
    "status": "PASS",
}
(OUT / "E01_preflight.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
del optimizer, model, x, y, logits, loss, before
torch.cuda.empty_cache()
