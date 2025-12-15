import numpy as np
import torch

def load_npz(path: str):
    d = np.load(path)
    return d["X"], d["y"]

def to_torch(X, y, device="cpu"):
    # X: (N, 28, 28) -> (N, 1, 28, 28)
    X_t = torch.tensor(X, dtype=torch.float32).unsqueeze(1).to(device)
    y_t = torch.tensor(y, dtype=torch.long).to(device)
    return X_t, y_t

def accuracy(logits, y_true):
    preds = torch.argmax(logits, dim=1)
    return (preds == y_true).float().mean().item()
