import requests
import streamlit as st


def check_furniture():
    api_url = 'http://127.0.0.1:8000/predict_furniture/'
    st.title('Furniture- определение мебели')

    file = st.file_uploader('Загрузите изображение', type=['png', 'jpg', 'jpeg'])

    if file is not None:
        st.image(file, caption='Загруженное изображение', width=200)

        if st.button('Проверка'):
            try:

                file_bytes = file.read()
                files = {"file": (file.name, file_bytes, file.type)}

                response = requests.post(api_url, files=files)

                if response.status_code == 200:
                    result = response.json()
                    st.success(f"Класс: {result.get('predicted')}")
                else:
                    st.error(f"Ошибка: {response.status_code} - {response.text}")

            except requests.exceptions.RequestException as e:
                st.error(f"Не удалось подключиться к API: {e}")