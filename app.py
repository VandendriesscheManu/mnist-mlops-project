import os
import streamlit as st
import torch
from PIL import Image
import numpy as np
from torchvision import transforms
import matplotlib.pyplot as plt

# Import from inference directory
from inference.model import load_model
from inference.preprocess import preprocess_mnist

# Page config
st.set_page_config(
    page_title="MNIST Digit Classifier",
    page_icon="🔢",
    layout="centered"
)

# Title and description
st.title("🔢 MNIST Digit Classifier")
st.markdown("""
Upload an image of a handwritten digit (0-9) and the model will predict what digit it is!
""")

# Load model (cached for performance)
@st.cache_resource
def get_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = os.path.join(os.path.dirname(__file__), "inference", "model")
    model, model_path = load_model(model_dir, device=device)
    st.sidebar.success(f"✅ Model loaded from: {os.path.basename(model_path)}")
    st.sidebar.info(f"🖥️ Using device: {device}")
    return model, device

model, device = get_model()

# Transform for model input
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Sidebar info
st.sidebar.title("ℹ️ About")
st.sidebar.markdown("""
This app uses a CNN model trained on the MNIST dataset to recognize handwritten digits.

**Tips for best results:**
- Use images with dark digits on light background
- Clear, centered digits work best
- The model expects 28x28 grayscale images
""")

# File uploader
uploaded_file = st.file_uploader(
    "Choose an image...", 
    type=["png", "jpg", "jpeg", "bmp"],
    help="Upload an image containing a handwritten digit"
)

if uploaded_file is not None:
    # Display original image
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Original Image")
        original_image = Image.open(uploaded_file)
        st.image(original_image, use_container_width=True)
    
    # Preprocess image
    processed_image = preprocess_mnist(original_image)
    
    with col2:
        st.subheader("🔄 Preprocessed Image")
        st.image(processed_image, use_container_width=True, caption="28x28 grayscale")
    
    # Make prediction
    with st.spinner("🤔 Analyzing..."):
        # Convert to tensor
        x = transform(processed_image).unsqueeze(0).to(device)
        
        # Get prediction
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = int(torch.argmax(logits, dim=1).item())
    
    # Display results
    st.markdown("---")
    st.subheader("📊 Prediction Results")
    
    # Main prediction
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.metric(
            label="Predicted Digit", 
            value=str(pred),
            help=f"Confidence: {probs[pred]*100:.2f}%"
        )
        st.progress(float(probs[pred]))
        st.caption(f"Confidence: {probs[pred]*100:.2f}%")
    
    # Probability distribution
    st.subheader("📈 Probability Distribution")
    
    fig, ax = plt.subplots(figsize=(10, 4))
    bars = ax.bar(range(10), probs, color=['#FF6B6B' if i == pred else '#4ECDC4' for i in range(10)])
    ax.set_xlabel('Digit', fontsize=12)
    ax.set_ylabel('Probability', fontsize=12)
    ax.set_xticks(range(10))
    ax.set_ylim([0, 1])
    ax.grid(axis='y', alpha=0.3)
    
    # Highlight the predicted digit
    bars[pred].set_color('#FF6B6B')
    
    st.pyplot(fig)
    
    # Detailed probabilities
    with st.expander("🔍 View detailed probabilities"):
        for i in range(10):
            st.write(f"Digit {i}: {probs[i]*100:.2f}%")

else:
    # Show example/instructions when no file is uploaded
    st.info("👆 Please upload an image to get started!")
    
    st.markdown("---")
    st.subheader("🎨 Try drawing a digit!")
    st.markdown("""
    You can:
    1. Draw a digit on paper and take a photo
    2. Use a drawing app to create a digit
    3. Download MNIST sample images from the internet
    
    The model works best with clear, centered digits on a light background.
    """)
