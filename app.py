#!/usr/bin/env streamlit
"""
Streamlit web app: upload an image and get a CIFAR-10 prediction
using the trained model.
"""

import os
import torch
import torch.nn as nn
from PIL import Image
import streamlit as st
import numpy as np

# Import torchvision for model loading
import torchvision.models as models_lib
import torchvision.transforms as T

# ──────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CIFAR-10 Image Classifier",
    page_icon="🖼️",
    layout="centered",
)

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
CLASS_NAMES = (
    "airplane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CHECKPOINT_PATH = "best_resnet18_cifar10.pth"

# ──────────────────────────────────────────────────────────────────────
# Helper: load model once (cached by Streamlit)
# ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Load ResNet18 with trained weights; returns eval model on correct device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models_lib.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def preprocess(image: Image.Image, device: torch.device) -> torch.Tensor:
    """Convert PIL image → normalized tensor with batch dim."""
    transform = T.Compose(
        [
            # CIFAR-10 images are 32×32; resize if larger/smaller
            T.Resize((32, 32)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transform(image).unsqueeze(0).to(device)


# ──────────────────────────────────────────────────────────────────────
# Prediction function
# ──────────────────────────────────────────────────────────────────────
def predict_image(image: Image.Image):
    """Return (predicted_class, confidence%, probs_array)."""
    model = load_model()
    device = next(model.parameters()).device

    tensor = preprocess(image, device)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy

    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx] * 100), probs


# ──────────────────────────────────────────────────────────────────────
# Streamlit UI
# ──────────────────────────────────────────────────────────────────────
st.title("🖼️ CIFAR-10 Image Classifier")
st.markdown(
    "Upload an image ( airplane, car, bird, cat, deer, dog, frog, horse, ship, truck ) "
    "and the model will predict its class using **transfer learning** with a pretrained ResNet18."
)

# Upload widget
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Predict
    with st.spinner("Analyzing..."):
        predicted_class, confidence, all_probs = predict_image(image)

    # Show result
    st.success(f"### Prediction: **{predicted_class}**")
    st.info(f"Confidence: **{confidence:.2f}%**")

    # Bar chart of all probabilities
    prob_df = {"Class": CLASS_NAMES, "Probability": all_probs}
    st.bar_chart(data=prob_df.set_index("Class"))

    # Show raw probabilities in an expander
    with st.expander("Show all probabilities"):
        for cls, prob in zip(CLASS_NAMES, all_probs):
            st.write(f"**{cls}**: {prob:.2f}%")


# Footer
st.markdown("---")
st.caption(
    "Built with ❤️ using PyTorch + Streamlit. "
    "Dataset: CIFAR-10 • Architecture: ResNet18 (transfer learning)"
)