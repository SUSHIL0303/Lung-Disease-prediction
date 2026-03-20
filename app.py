import streamlit as st
from PIL import Image
import torch
import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from torchvision import transforms

from modules.classifier import load_model, predict, disease_list
from modules.caption import generate_caption
from modules.vqa import answer_question

st.title("🩺 Lung Disease Detection System")

# Load model
model = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
])

uploaded_file = st.file_uploader("Upload Chest X-ray", type=["png", "jpg"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)
    
    image_tensor = transform(image)
    
    # 🔥 Prediction
    probs = predict(image_tensor, model)
    
    st.subheader("Predicted Diseases:")
    
    for i, prob in enumerate(probs):
        if prob > 0.2:
            st.write(f"{disease_list[i]}: {prob:.2f}")
    
    # 🔥 Caption
    caption = generate_caption(uploaded_file)
    st.subheader("Image Description:")
    st.write(caption)
    
    # 🔥 Q&A
    question = st.text_input("Ask a question:")
    
    if question:
        diseases = ", ".join([disease_list[i] for i, p in enumerate(probs) if p > 0.2])
        answer = answer_question(diseases, question)
        
        st.subheader("Answer:")
        st.write(answer)