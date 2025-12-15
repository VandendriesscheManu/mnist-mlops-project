import os
import glob
import torch
import torch.nn as nn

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
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.net(x)

def find_model_file(model_dir: str) -> str:
    # Azure ML download kan soms subfolders maken → zoek recursief
    candidates = glob.glob(os.path.join(model_dir, "**", "*.pt"), recursive=True)
    if not candidates:
        raise FileNotFoundError(f"No .pt model file found in: {model_dir}")
    # neem de eerste (of sorteer)
    return sorted(candidates)[0]

def load_model(model_dir: str, device: str = "cpu"):
    model_path = find_model_file(model_dir)
    model = SimpleCNN().to(device)
    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model, model_path
