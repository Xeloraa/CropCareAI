"""MobileNetV2 multi-task baseline. Age is measured in days, not normalized units."""
import math
import torch
from torch import nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
from torchvision import transforms as T
DISEASES = ['bacterial_leaf_blight','bacterial_leaf_streak','bacterial_panicle_blight','blast','brown_spot','dead_heart','downy_mildew','hispa','normal','tungro']

def transform(train=False):
    ops=[T.Resize((224,224))]
    if train: ops += [T.RandomHorizontalFlip(),T.RandomRotation(12),T.ColorJitter(brightness=.15,contrast=.15,saturation=.1)]
    return T.Compose(ops+[T.ToTensor(),T.Normalize([.485,.456,.406],[.229,.224,.225])])

class CropNet(nn.Module):
    def __init__(self,n_varieties,pretrained=False):
        super().__init__()
        self.features=mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained else None).features
        self.pool=nn.AdaptiveAvgPool2d(1)
        self.disease=nn.Linear(1280,len(DISEASES)); self.variety=nn.Linear(1280,n_varieties); self.age=nn.Linear(1280,1)
    def forward(self,x):
        z=self.pool(self.features(x)).flatten(1)
        return self.disease(z),self.variety(z),self.age(z).squeeze(1)

def load_checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['diseases']!=DISEASES: raise ValueError('Unexpected disease label mapping')
    if not ck['varieties'] or len(set(ck['varieties']))!=len(ck['varieties']) or not (0 < ck['temperature'] < 100) or not (0 < ck['threshold'] <= 1) or not math.isfinite(ck['age_mean']) or not (0 < ck['age_std'] < float('inf')): raise ValueError('Invalid checkpoint metadata')
    net=CropNet(len(ck['varieties']));net.load_state_dict(ck['state_dict']);net.eval()
    return net,ck
