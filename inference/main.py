import io
import os
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from torchvision import transforms

from preprocess import preprocess_mnist
from model import load_model

app = FastAPI()

# CORS: allow all (zoals labo)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DEVICE = os.getenv("DEVICE", "cpu")
MODEL_DIR = os.getenv("MODEL_DIR", os.path.join(os.path.dirname(__file__), "model"))

model, model_path = load_model(MODEL_DIR, device=DEVICE)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "model_path": model_path}

@app.post("/upload/image")
async def upload_image(img: UploadFile = File(...)):
    content = await img.read()
    original = Image.open(io.BytesIO(content))

    processed = preprocess_mnist(original)
    x = transform(processed).unsqueeze(0).to(DEVICE)  # (1,1,28,28)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).cpu().numpy().tolist()[0]
        pred = int(torch.argmax(logits, dim=1).item())

    return {
        "prediction": pred,
        "probabilities": probs
    }
