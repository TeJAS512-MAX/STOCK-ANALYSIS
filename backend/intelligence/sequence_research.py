"""Auxiliary sequence forecasts, isolated from trading decisions."""
import numpy as np
import torch
from torch import nn

from intelligence import paper_models as pm

ARTIFACT = pm.ROOT / "paper_sequence.pt"
NAMES = ("lstm", "transformer")


class Recurrent(nn.Module):
    def __init__(self):
        super().__init__()
        self.memory = nn.LSTM(len(pm.SEQUENCE), 16, batch_first=True)
        self.head = nn.Linear(16, len(pm.DAYS))

    def forward(self, x):
        return self.head(self.memory(x)[0][:, -1])


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(len(pm.SEQUENCE), 16)
        self.position = nn.Parameter(torch.randn(1, pm.WINDOW, 16) * .03)
        self.encoder = nn.TransformerEncoderLayer(16, 2, 32, dropout=.1, batch_first=True)
        self.head = nn.Linear(16, len(pm.DAYS))

    def forward(self, x):
        # Every token is at or before the signal close.
        return self.head(self.encoder(self.embed(x) + self.position)[:, -1])


def inputs(frame):
    return torch.from_numpy(pm.sequence(frame)).transpose(1, 2).contiguous()


def predict(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(part) for part in x.split(512)]).numpy()


def train(model, x, y):
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scale = torch.tensor(np.sqrt(pm.DAYS), dtype=torch.float32)
    for epoch in range(5):
        model.train()
        for idx in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            loss = nn.functional.smooth_l1_loss(model(x[idx])/scale, y[idx]/scale, beta=1.5)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        print(type(model).__name__, epoch + 1, flush=True)


def forecasts(frame, bundle):
    x = inputs(frame)
    predictions = {}
    for name, cls in zip(NAMES, (Recurrent, Attention)):
        model = cls()
        model.load_state_dict(bundle["states"][name])
        predictions[name] = predict(model, x)
    return predictions

