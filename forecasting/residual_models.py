"""Forecast residuals from exactly the permitted history and optional known metadata."""

import numpy as np
import torch
from torch import nn
from .change_mechanisms import HORIZON, observed

MODELS = ("linear", "mlp", "transformer", "mamba")


def inputs(x, rep, context=None, interactions=False):
    z = observed(x, rep)
    if context is not None:
        a, d = context.T
        metadata = np.column_stack([np.log(a), d])
        if interactions:
            return np.column_stack(
                [z, metadata, z * metadata[:, 0:1], z * metadata[:, 1:2]]
            )
        z = np.column_stack([z, metadata])
    return z


class SequenceRegressor(nn.Module):
    """Non-overlapping ordered patches. No sample-wise removal of levels."""

    def __init__(self, model, length, width, patch, conditional):
        super().__init__()
        self.patch = patch
        self.conditional = conditional
        self.tokens = (length + patch - 1) // patch
        self.embed = nn.Linear(patch, width)
        self.position = nn.Parameter(torch.randn(1, self.tokens, width) * 0.02)
        if conditional:
            self.context = nn.Linear(2, width)
        self.transformer = model == "transformer"
        if self.transformer:
            self.encoder = nn.TransformerEncoderLayer(
                width,
                4,
                width * 2,
                dropout=0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
        else:
            from mamba_ssm import Mamba

            self.encoder = Mamba(d_model=width, d_state=16, d_conv=4, expand=2)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.tokens * width, 64),
            nn.GELU(),
            nn.Linear(64, HORIZON),
        )

    def forward(self, x):
        raw = x[:, :-2] if self.conditional else x
        raw = nn.functional.pad(raw, (self.tokens * self.patch - raw.size(1), 0))
        z = self.embed(raw.reshape(-1, self.tokens, self.patch)) + self.position
        if self.conditional:
            z = z + self.context(x[:, -2:])[:, None, :]
        encoded = self.encoder(z)
        return self.head(encoded if self.transformer else z + encoded)


def network(model, n_features, conditional, cfg):
    if model == "mlp":
        return nn.Sequential(
            nn.Linear(n_features, 192),
            nn.GELU(),
            nn.Linear(192, 96),
            nn.GELU(),
            nn.Linear(96, HORIZON),
        )
    if model not in ("mamba", "transformer"):
        raise ValueError(model)
    return SequenceRegressor(
        model,
        n_features - 2 * conditional,
        cfg["model_width"],
        cfg["patch_length"],
        conditional,
    )


def tensor(z):
    return torch.as_tensor(z, dtype=torch.float32, device="cuda")


def fit(model, rep, train, valid, cfg, seed, load, save, heartbeat):
    x, y, metadata = train
    conditional = metadata is not None

    def features(history, meta):
        return inputs(history, rep, meta, model == "linear" and conditional)

    z = features(x, metadata)
    center = z.mean(0)
    scale = z.std(0).clip(1e-6)

    def transform(history, meta):
        return (features(history, meta) - center) / scale

    z = (z - center) / scale
    if model == "linear":
        # Ridge with a fixed small penalty per observation. No penalty on the intercept.
        penalty = cfg["ridge"] * len(z)
        coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ y)
        return lambda x, m: transform(x, m) @ coef + y.mean(0), [
            float(
                np.mean(
                    (transform(valid[0], valid[2]) @ coef + y.mean(0) - valid[1]) ** 2
                )
            )
        ]
    torch.manual_seed(seed)
    net = network(model, z.shape[1], conditional, cfg).cuda()
    opt = torch.optim.AdamW(
        net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
    )
    z = tensor(z)
    target = tensor(y)
    vx = tensor(transform(valid[0], valid[2]))
    vy = tensor(valid[1])
    batch = cfg["batch_size"]
    history = []
    best = None
    checkpoint = load()
    if checkpoint:
        net.load_state_dict(checkpoint["network"])
        opt.load_state_dict(checkpoint["optimizer"])
        best = checkpoint["best"]
        history = checkpoint["history"]
    for epoch in range(len(history), cfg["epochs"]):
        net.train()
        torch.manual_seed(seed + epoch + 1)
        for idx in torch.randperm(len(z), device="cuda").split(batch):
            opt.zero_grad(set_to_none=True)
            loss = (net(z[idx]) - target[idx]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            error = float((net(vx) - vy).square().mean())
        if not np.isfinite(error):
            raise FloatingPointError("nonfinite validation")
        if not history or error < min(history):
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history.append(error)
        heartbeat()
        if (epoch + 1) % 4 == 0 or epoch + 1 == cfg["epochs"]:
            save(
                dict(
                    network=net.state_dict(),
                    optimizer=opt.state_dict(),
                    best=best,
                    history=history,
                )
            )
    net.load_state_dict(best)
    net.eval()

    @torch.no_grad()
    def predict(history, meta):
        return (
            torch.cat(
                [net(part) for part in tensor(transform(history, meta)).split(batch)]
            )
            .cpu()
            .numpy()
            .astype(float)
        )

    return predict, history
