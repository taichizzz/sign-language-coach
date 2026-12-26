"""GRU word-sign classifier for the Sign Language Practice Coach (written by Notebook 4)."""
import numpy as np
import torch
import torch.nn as nn


class WordGRU(nn.Module):
    """frames (N, T, F) -> sign scores (N, n_signs).
    Each frame goes through a small layer, then a 2-layer bidirectional GRU reads the video
    forwards and backwards; the average and the maximum over time go to the final layer."""

    def __init__(self, n_features, n_signs, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.frame = nn.Sequential(nn.Linear(n_features, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * hidden, n_signs))

    def forward(self, x):
        h, _ = self.gru(self.frame(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values], dim=1))


def augment(x, noise=0.02, max_crop=0.2, p_drop=0.1):
    """Random changes for training only, so the GRU does not memorize exact videos:
    small noise, a random cut of the start/end stretched back to full length (different speeds),
    and a few frames replaced by the previous one (like MediaPipe stalls)."""
    N, T, F = x.shape
    out = torch.empty_like(x)
    for i in range(N):
        keep = 1.0 - torch.rand(1).item() * max_crop
        start = torch.rand(1).item() * (1.0 - keep) * (T - 1)
        t = start + torch.linspace(0, keep * (T - 1), T, device=x.device)
        i0 = t.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(max=T - 1)
        w = (t - i0.float()).unsqueeze(1)
        out[i] = x[i, i0] * (1 - w) + x[i, i1] * w
    drop = torch.rand(N, T, device=x.device) < p_drop
    drop[:, 0] = False
    idx = torch.arange(T, device=x.device).expand(N, T).clone()
    idx[drop] -= 1
    out = torch.gather(out, 1, idx.unsqueeze(-1).expand(N, T, F))
    return out + noise * torch.randn_like(out)


@torch.no_grad()
def predict_proba(model, X, mean, std, device="cpu", batch=512):
    """X: (N, T, F) raw features -> (N, n_signs) probabilities."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor((X[i:i + batch] - mean) / std, dtype=torch.float32, device=device)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, model.head[-1].out_features))


def load_word_model(path, device="cpu"):
    """Loads the file Notebook 4 saves (results/models/word_gru.pt). Returns (model, bundle)."""
    b = torch.load(path, map_location=device, weights_only=False)
    m = WordGRU(b["n_features"], len(b["signs"]), **b["arch"]).to(device)
    m.load_state_dict(b["state_dict"])
    m.eval()
    return m, b
