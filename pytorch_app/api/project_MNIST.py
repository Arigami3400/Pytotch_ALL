from fastapi import APIRouter, UploadFile, HTTPException, File
import io

import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

check_mnist_router = APIRouter(prefix='/predict_mnist', tags=['/'])

class CheckImage(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 14 * 14, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CheckImage()
torch.load('pytorch_app/model_pth/model_MNIST.pth', map_location=device)
model.load_state_dict(torch.load('pytorch_app/model_pth/model_MNIST.pth', map_location=device))
model.to(device)
model.eval()

@check_mnist_router.post('/')
async def predict_mnist(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail="Файл кошулган жок")

        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_predict = model(img_tensor)
            pred = y_predict.argmax(dim=1).item()

        return {"Predict": pred}




    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


