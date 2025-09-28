import streamlit as st
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from PIL import Image

# =========================
# Настройки
# =========================
CLASS_NAMES = {
    0: "Футболка/топ",
    1: "Брюки",
    2: "Пуловер",
    3: "Платье",
    4: "Пальто",
    5: "Сандалии",
    6: "Рубашка",
    7: "Кроссовки",
    8: "Сумка",
    9: "Ботильоны",
}

MODELS = {
    "Сверточная CNN": {
        "model": "cnn_model.keras",
        "history": "cnn_history.json",
        "input_size": (28, 28),
        "grayscale": True,
        "type": "cnn",
    },
    "VGG16": {
        "model": "vgg_model.keras",
        "history": "vgg_history.json",
        "input_size": (48, 48),
        "grayscale": False,
        "type": "vgg",
    },
}

# =========================
# Функции
# =========================
def load_history(json_path):
    with open(json_path, "r") as f:
        return json.load(f)

def plot_history(history, title):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    ax[0].plot(history["loss"], label="Train Loss")
    if "val_loss" in history:
        ax[0].plot(history["val_loss"], label="Val Loss")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(history.get("accuracy", history.get("acc", [])), label="Train Accuracy")
    if "val_accuracy" in history or "val_acc" in history:
        ax[1].plot(history.get("val_accuracy", history.get("val_acc", [])), label="Val Accuracy")
    ax[1].set_title("Accuracy")
    ax[1].legend()

    fig.suptitle(title)
    st.pyplot(fig)

def preprocess_image(image, target_size, grayscale=True):
    if grayscale:
        image = image.convert("L")
    else:
        image = image.convert("RGB")
    image = image.resize(target_size)
    img_array = img_to_array(image) / 255.0
    if grayscale:
        img_array = np.expand_dims(img_array, axis=-1)
    return np.expand_dims(img_array, axis=0)

# =========================
# Интерфейс
# =========================
st.title("Классификация изображений одежды 👕👗👜👟")

# Выбор модели
model_choice = st.sidebar.radio(
    "Выберите модель для классификации:",
    list(MODELS.keys())
)

model_data = MODELS[model_choice]

# Загружаем модель
model = load_model(model_data["model"])

# Для VGG загружаем feature extractor
if model_data["type"] == "vgg":
    feature_extractor = VGG16(
        # weights="imagenet",
        weights="models/vgg16_weights_tf_dim_ordering_tf_kernels_notop.h5",
        include_top=False,
        input_shape=(48, 48, 3)
    )
    feature_extractor.trainable = False

# Отображение графиков истории
st.subheader(f"Графики обучения: {model_choice}")
history = load_history(model_data["history"])
plot_history(history, title=model_choice)

st.markdown("---")

# Загрузка изображения
uploaded_file = st.file_uploader("Загрузите изображение", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Загруженное изображение", use_container_width=True)

    # Preprocess
    processed = preprocess_image(
        image,
        target_size=model_data["input_size"],
        grayscale=model_data["grayscale"]
    )

    # Если VGG — прогоняем через extractor
    if model_data["type"] == "vgg":
        features = feature_extractor.predict(processed)
        features = features.reshape((features.shape[0], -1))
        predictions = model.predict(features)[0]
    else:
        predictions = model.predict(processed)[0]

    predicted_class = np.argmax(predictions)
    confidence = np.max(predictions)

    st.subheader("Результаты классификации")
    st.write(f"Предсказанный класс: **{CLASS_NAMES[predicted_class]}**")
    st.write(f"Уверенность: {confidence:.2f}")

    st.subheader("Вероятности по классам")
    probs = {CLASS_NAMES[i]: float(predictions[i]) for i in range(len(predictions))}
    st.table(probs.items())
    st.bar_chart(predictions)
