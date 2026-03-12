import streamlit as st
import requests
import streamlit as st
import requests

def check_fashion():
    api_url = 'http://127.0.0.1:8000/predict_fashion/'
    st.title('Fashion;  Определение вида Одежды')
    file = st.file_uploader('Загрузите изображение одежды',type=['png', 'jpg', 'jpeg'])
    if file is not None:
        st.image(file, caption='Загруженное Изображение', width=200)

    if st.button("Проверка"):

        files = {"file": (file.name, file, file.type)}
        try:
            answer = requests.post(api_url, files=files, timeout=10)
            if answer.status_code == 200:
                result = answer.json()
                st.success(f"класс: {result.get('Predict')}")
            else:
                st.error(f'ОШибка: {answer.status_code}')

        except requests.exceptions.RequestException:
            st.error("Не удалось подключиться к API")