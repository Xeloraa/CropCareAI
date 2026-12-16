"""Load the two verified S01 research checkpoints without retraining."""
import hashlib
import io
import math
import zipfile
import torch
from torch import nn
from torch.torch_version import TorchVersion
from torchvision.models import mobilenet_v2, efficientnet_v2_s
from model import DISEASES

MANIFEST = '404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4'
REGISTRY = {
    '6710d28ce7f7b5481d0c8d039eb4a5cd53d4d1bbe05decbcb706927f1fb609bb': ('E02', 14, 1.3182256392398006, mobilenet_v2),
    '3aa0801e6150328c669865da93953bbf18f13331150842557af95d8742976ef1': ('E03', 12, 1.4603928752907798, efficientnet_v2_s),
}

class MultiHead(nn.Module):
    def __init__(self, original, n_varieties):
        super().__init__()
        self.dropout = original[0]
        n = original[1].in_features
        self.disease = nn.Linear(n, len(DISEASES))
        self.variety = nn.Linear(n, n_varieties)
        self.age = nn.Linear(n, 1)
    def forward(self, x):
        x = self.dropout(x)
        return self.disease(x), self.variety(x), self.age(x).squeeze(-1)

def load_research_archive(path):
    # No extraction, no unrestricted pickle, no external pretrained downloads.
    with zipfile.ZipFile(path) as archive:
        matches = [i for i in archive.infolist() if i.filename == 'best.pt']
        if len(matches) != 1 or matches[0].file_size > 100_000_000:
            raise ValueError('Invalid checkpoint archive')
        raw = archive.read(matches[0])
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in REGISTRY:
        raise ValueError('Unknown research checkpoint digest')
    name, epoch, temperature, constructor = REGISTRY[digest]
    with torch.serialization.safe_globals([TorchVersion]):
        ck = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    cfg = ck['config']
    if (ck['classes'] != DISEASES or cfg['classes'] != DISEASES or
            cfg['manifest_sha256'] != MANIFEST or cfg['experiment'] != name or
            ck['epoch'] != epoch or cfg['seed'] != 42):
        raise ValueError('Checkpoint protocol mismatch')
    varieties = cfg['varieties']
    mean, std = float(cfg['age_mean']), float(cfg['age_std'])
    if not varieties or len(set(varieties)) != len(varieties) or not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError('Invalid auxiliary metadata')
    net = constructor(weights=None)
    net.classifier = MultiHead(net.classifier, len(varieties))
    net.load_state_dict(ck['state_dict'], strict=True)
    net.eval()
    return net, dict(varieties=varieties, age_mean=mean, age_std=std,
        temperature=temperature, threshold=.90, experiment=name,
        checkpoint_sha256=digest, calibration_scope='S01 model-selection validation; external performance unverified')

def screen_outputs(d, v, a, ck):
    if d.shape != (1, len(DISEASES)) or v.shape != (1,len(ck['varieties'])) or a.shape != (1,):
        raise ValueError('Unexpected prediction shape')
    if not all(torch.isfinite(x).all().item() for x in (d,v,a)):
        raise ValueError('Nonfinite prediction')
    p = (d/ck['temperature']).softmax(1)[0]
    scores, ids = p.topk(3)
    conf = float(scores[0]); accepted = conf >= ck['threshold']
    age = float(a[0])*ck['age_std']+ck['age_mean']
    return dict(label=DISEASES[int(ids[0])] if accepted else None, confidence=conf,
        uncertain=not accepted, top3=[dict(label=DISEASES[int(i)],score=float(s)) for i,s in zip(ids,scores)],
        variety=ck['varieties'][int(v.argmax(1))] if accepted else None,
        age_days=round(age,1) if accepted and math.isfinite(age) and age>=0 else None,
        experiment=ck.get('experiment','legacy'), threshold=ck['threshold'],
        calibration_scope=ck.get('calibration_scope','Legacy checkpoint; validation provenance not established here'),
        warning='Research screening only; high confidence does not establish correctness for unfamiliar crops or diseases. Confirm with an agricultural specialist.')
