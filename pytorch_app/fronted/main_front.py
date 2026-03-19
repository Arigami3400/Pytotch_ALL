import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from pytorch_app.fronted.front_MNIST import check_mnist
from pytorch_app.fronted.front_Fashion import check_fashion
from pytorch_app.fronted.front_CIFAR10 import check_cifar10
from pytorch_app.fronted.front_FURNITURE import check_furniture
from pytorch_app.fronted.front_FLOWERS import check_flowers




with st.sidebar:
    name = st.radio('Pytorch models:', ['Info','MNIST', 'Fashion', 'CIFAR10', 'FLOWERS', 'FURNITURE'])


if name =='Info':
    st.title('Добро Пожаловать')
    st.text('Все Модели Для Определения Картин')
    st.text('__________________________________________________________________')
    st.text('MNIST -- Определение Чисел')
    st.text('Fashion -- Определение Вида Одежды')
    st.text('CIFAR10 -- Определение фото')
    st.text('FLOWER -- Определение цветов')
    st.text('FURNITURE -- Определение мебели')
    st.text('__________________________________________________________________')

elif name == 'MNIST':
    check_mnist()

elif name == 'Fashion':
    check_fashion()

elif name == 'CIFAR10':
    check_cifar10()

elif name == 'FLOWERS':
    check_flowers()

elif name == 'FURNITURE':
    check_furniture()


