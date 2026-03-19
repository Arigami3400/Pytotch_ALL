from fastapi import FastAPI
from pytorch_app.api import project_Fashion, project_MNIST, project_CIFAR10, project_FLOWERS, project_FURNITURE
import uvicorn


pytorch_app = FastAPI()
pytorch_app.include_router(project_Fashion.check_fashion_router)
pytorch_app.include_router(project_MNIST.check_mnist_router)
pytorch_app.include_router(project_CIFAR10.check_cifar10_router)
pytorch_app.include_router(project_FURNITURE.check_furniture_router)
pytorch_app.include_router(project_FLOWERS.check_flowers_router)

if __name__ == '__main__':
    uvicorn.run(pytorch_app, host='127.0.0.1', port=8000)


