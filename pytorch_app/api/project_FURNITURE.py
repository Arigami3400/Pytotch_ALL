from fastapi import APIRouter, UploadFile, HTTPException, File
import io
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

check_furniture_router = APIRouter(prefix='/predict_furniture', tags=['/'])

class CheckFurniture(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
        nn.Conv2d(3,64,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64,64,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(64,128,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(128,128,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(128,256,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256,256,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(256,256,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(256,512,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512,512,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.Conv2d(512,512,kernel_size=3,padding=1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(512*8*8,512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, 5),
    )
  def forward(self,image):
      image = self.first(image)
      image = self.second(image)
      return image
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

pred_name = ['almirah', 'chair', 'fridge', 'table', 'tv']

device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")
model = CheckFurniture()
torch.load('pytorch_app/model_pth/model_furniture.pth', map_location=device)
model.load_state_dict(torch.load('pytorch_app/model_pth/model_furniture.pth', map_location=device))
model.to(device)
model.eval()

@check_furniture_router.post('/')
async def predict_furniture(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail='Файл не найден')
        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_predict = model(img_tensor)
            pred_class = y_predict.argmax(dim=1).item()
        return {"predicted": pred_name[pred_class]}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))