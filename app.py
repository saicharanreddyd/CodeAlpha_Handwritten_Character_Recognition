import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image


# Load trained model
model = tf.keras.models.load_model(
    "models/handwritten_model.h5"
)


st.title("Handwritten Digit Recognition")

st.write(
    "Upload a handwritten digit image (0-9)"
)


uploaded_file = st.file_uploader(
    "Choose an image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(
        image,
        caption="Uploaded Image",
        width=200
    )

    # Resize image
    image = image.resize((28,28))

    image_array = np.array(image)

    # Normalize
    image_array = image_array / 255.0

    # Reshape for CNN
    image_array = image_array.reshape(
        1,28,28,1
    )

    prediction = model.predict(image_array)

    digit = np.argmax(prediction)

    st.success(
        f"Predicted Digit: {digit}"
    )
    