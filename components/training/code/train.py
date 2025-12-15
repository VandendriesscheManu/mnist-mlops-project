import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from utils import load_npz, to_torch, accuracy

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, required=True)
    parser.add_argument("--val_dir", type=str, required=True)
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.model_dir, exist_ok=True)

    X_tr, y_tr = load_npz(os.path.join(args.train_dir, "train.npz"))
    X_val, y_val = load_npz(os.path.join(args.val_dir, "val.npz"))

    X_tr_t, y_tr_t = to_torch(X_tr, y_tr, device=device)
    X_val_t, y_val_t = to_torch(X_val, y_val, device=device)

    model = SimpleCNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=args.lr)

    batch_size = 128
    n = X_tr_t.size(0)

    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        epoch_loss = 0.0

        for i in range(0, n, batch_size):
            idx = perm[i:i+batch_size]
            xb = X_tr_t[idx]
            yb = y_tr_t[idx]

            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            epoch_loss += loss.item()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_acc = accuracy(val_logits, y_val_t)

        print(f"Epoch {epoch+1}/{args.epochs} | loss={epoch_loss:.4f} | val_acc={val_acc:.4f}")

    model_path = os.path.join(args.model_dir, "mnist_cnn.pt")
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to: {model_path}")

if __name__ == "__main__":
    main()
