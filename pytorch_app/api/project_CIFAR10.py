from fastapi import APIRouter, UploadFile, HTTPException, File
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

check_cifar10_router = APIRouter(prefix='/predict_cifar10', tags=['/'])


class CIFAR10(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),

    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 4 * 4, 256),
        nn.ReLU(),
        nn.Linear(256, 10),

    )
  def forward(self, image):
    image = self.first(image)
    image = self.second(image)
    return image
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
])


device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")
model = CIFAR10()
torch.load('pytorch_app/model_pth/model_cifar10.pth', map_location=device)
model.load_state_dict(torch.load('pytorch_app/model_pth/model_cifar10.pth', map_location=device))
model.to(device)
model.eval()

class_name = ['airplane',
 'automobile',
 'bird',
 'cat',
 'deer',
 'dog',
 'frog',
 'horse',
 'ship',
 'truck']

@check_cifar10_router.post('/')
async def predict_cifar10(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail='Файл не найден')
        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_predict = model(img_tensor)
            pred_index = y_predict.argmax(dim=1).item()
        return {"predict": class_name[pred_index]}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))