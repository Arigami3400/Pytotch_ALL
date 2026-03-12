import streamlit as st
import requests

def check_mnist():
    api_url = "http://127.0.0.1:8000/predict_mnist/"
    st.title("MNIST Определение Чисел")

    uploaded_file = st.file_uploader(
        "Загрузите изображение", type=["png", "jpg", "jpeg"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Загруженное изображение", width=200)

        if st.button("Проверка"):

            files = {"file": (uploaded_file.name, uploaded_file, uploaded_file.type)}
            try:
                answer = requests.post(api_url, files=files, timeout=10)
                if answer.status_code == 200:
                    result = answer.json()
                    st.success(f"класс: {result.get('Predict')}")
                else:
                    st.error(f'ОШибка: {answer.status_code}')

            except requests.exceptions.RequestException:
                st.error("Не удалось подключиться к API")