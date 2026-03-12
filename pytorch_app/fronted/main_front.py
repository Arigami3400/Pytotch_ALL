import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
from pytorch_app.fronted.front_MNIST import check_mnist
from pytorch_app.fronted.front_Fashion import check_fashion


with st.sidebar:
    name = st.radio('Pytorch models:', ['Info','MNIST', 'Fashion'])


if name =='Info':
    st.title('Добро Пожаловать')
    st.text('Все Модели Для Определения Картин')
    st.text('__________________________________________________________________')
    st.text('MNIST -- Определение Чисел')
    st.text('Fashion -- Определение Вида Одежды')
    st.text('__________________________________________________________________')

elif name == 'MNIST':
    check_mnist()

elif name == 'Fashion':
    check_fashion()


