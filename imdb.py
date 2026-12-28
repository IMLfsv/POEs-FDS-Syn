"""IMDB-WIKI-DIR regression with a ResNet-50 trunk and the upstream POE head/loss."""

import hashlib, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms as T, models

upstream = Path(__file__).resolve().parent / "upstream"
if not (upstream / "poe/vgg.py").is_file():
    raise RuntimeError("Run python fetch_upstream.py first.")
sys.path.insert(0, str(upstream))
from poe.vgg import VGG
from poe.probordiloss import ProbOrdiLoss


class IMDBWiki(torch.utils.data.Dataset):
    def __init__(self, root, df, train):
        self.root, self.rows = root, list(zip(df.path, df.age))
        aug = [T.RandomCrop(224, padding=16), T.RandomHorizontalFlip()] if train else []
        self.transform = T.Compose(
            [
                T.Resize((224, 224)),
                *aug,
                T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, age = self.rows[i]
        with Image.open(self.root / path) as image:
            return self.transform(image.convert("RGB")), int(age)


class ResNetPOE(VGG):
    # Inherit upstream stochastic forward and initialization, without allocating VGG.
    def __init__(self, weights):
        nn.Module.__init__(self)
        self.classifier = nn.Sequential(
            nn.Linear(2048, 4096), nn.ReLU(True), nn.Dropout()
        )
        self.emd = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(True))
        self.var = nn.Sequential(
            nn.Linear(4096, 4096), nn.BatchNorm1d(4096, eps=0.001, affine=False)
        )
        self.drop = nn.Dropout()
        self.final = nn.Linear(4096, 1)
        self._initialize_weights()
        trunk = models.resnet50(weights=None)
        if weights:
            assert (
                hashlib.sha256(weights.read_bytes()).hexdigest().startswith("0676ba61")
            )
            trunk.load_state_dict(
                torch.load(weights, map_location="cpu", weights_only=True)
            )
        trunk.fc = nn.Identity()
        self.features = trunk


@torch.no_grad()
def evaluate(model, loader, counts):
    model.eval()
    frames = []
    for x, y in loader:
        logits, mu, lv = model(x.cuda(), max_t=50, use_sto=True)
        pred = model.final(mu).flatten()
        frames.append(
            pd.DataFrame(
                dict(
                    age=y.numpy(),
                    prediction=pred.cpu().numpy(),
                    mc50=logits.mean(0).flatten().cpu().numpy(),
                )
            )
        )
    table = pd.concat(frames, ignore_index=True)
    assert len(table) == len(loader.dataset) and np.isfinite(table.values).all()
    freq = table.age.map(counts).fillna(0)
    err = (table.prediction - table.age).abs()
    gm = float(np.exp(np.log(err).mean())) if err.min() > 0 else 0.0
    return table, dict(
        mae=err.mean(),
        gmean=gm,
        many=err[freq > 100].mean(),
        medium=err[(freq >= 20) & (freq <= 100)].mean(),
        few=err[freq < 20].mean(),
        mc50_mae=(table.mc50 - table.age).abs().mean(),
    )
