import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

# Load your trained model
MODEL_PATH = 'mobilenet_classification_model.h5'  # Change the path if needed
model = load_model(MODEL_PATH)

# Define the classes based on your dataset
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']  # Update to your actual classes

# Function to predict the uploaded image
def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0  # Normalize the image to [0, 1]

    # Make prediction
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions[0])]
    confidence = np.max(predictions[0]) * 100

    return predicted_class, confidence

# Streamlit app layout
st.title("Garbage Classification App")
st.write("Upload an image of garbage and the model will classify it into the appropriate category.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Save the uploaded image
    img_path = os.path.join("tempDir", uploaded_file.name)
    with open(img_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Display the image
    st.image(img_path, caption="Uploaded Image", use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Perform prediction
    predicted_class, confidence = predict_image(img_path)
    st.write(f"Prediction: {predicted_class}")
    st.write(f"Confidence: {confidence:.2f}%")
