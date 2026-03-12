from fastapi import APIRouter, UploadFile, HTTPException, File
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image

check_fashion_router = APIRouter(prefix='/predict_fashion', tags=['/'])

work = {
    0: 'T-shirt/top',
    1: 'Trouser',
    2: 'Pullover',
    3: 'Dress',
    4: 'Coat',
    5: 'Sandal',
    6: 'Shirt',
    7: 'Sneaker',
    8: 'Bag',
    9: 'Ankle boot'
}



class CheckImage(nn.Module):
   def __init__(self):
     super().__init__()
     self.conv = nn.Sequential(
         nn.Conv2d(1, 32, kernel_size=3, padding=1),
         nn.ReLU(),
         nn.MaxPool2d(2)
     )
     self.fc = nn.Sequential(
         nn.Flatten(),
         nn.Linear(32 * 14 * 14, 128),
         nn.ReLU(),
         nn.Linear(128, 64),
         nn.ReLU(),
         nn.Linear(64, 32),
         nn.ReLU(),
         nn.Linear(32, 10),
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

device = torch.device("cuda"  if torch.cuda.is_available() else "cpu")
model = CheckImage()
torch.load('pytorch_app/model_pth/model_fashion.pth', map_location=device)
model.load_state_dict(torch.load('pytorch_app/model_pth/model_fashion.pth', map_location=device))
model.to(device)
model.eval()

@check_fashion_router.post('/')
async def predict_fashion(file: UploadFile = File(...)):
    try:
        image_bytes = await  file.read()

        if not image_bytes:
            raise HTTPException(status_code=400, detail='Файл не найден')
        img = Image.open(io.BytesIO(image_bytes))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_predict = model(img_tensor)
            pred_index = y_predict.argmax(dim=1).item()
            pred = work.get(pred_index, "Unknown")
        return {'Predict': pred}


    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
