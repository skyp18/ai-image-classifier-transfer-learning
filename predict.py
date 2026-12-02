#!/usr/bin/env python
"""
Predict the class of a single CIFAR-10 image using the trained model.
"""

import argparse
import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from PIL import Image
import numpy as np

CLASS_NAMES = ("airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def load_model(checkpoint_path: str = "best_resnet18_cifar10.pth", device: torch.device = None):
    """Instantiate ResNet18 and load saved weights."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def preprocess_image(img_path: str, device: torch.device = None) -> torch.Tensor:
    """Load image from path, apply CIFAR-10 normalization, add batch dim."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose(
        [
            transforms.Resize((32, 32)),            # CIFAR images are 32x32
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    img = Image.open(img_path).convert("RGB")
    tensor = transform(img).unsqueeze(0)  # add batch dimension
    return tensor.to(device)


def predict(img_path: str, checkpoint_path: str = "best_resnet18_cifar10.pth"):
    """Print predicted class and confidence scores."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(checkpoint_path, device)
    input_tensor = preprocess_image(img_path, device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)[0]  # shape: [10]

    # Get top predictions
    top_probs, top_idxs = torch.topk(probs, k=5)
    top_idxs = top_idxs.cpu().numpy()
    top_probs = top_probs.cpu().numpy()

    print(f"\n🔍 Predictions for: {img_path}")
    print(f"{'Rank':<6} {'Class':<12} {'Confidence':>10}")
    print("-" * 35)
    for rank, (idx, prob) in enumerate(zip(top_idxs, top_probs), start=1):
        print(f"{rank:<6} {CLASS_NAMES[idx]:<12} {prob*100:>9.2f}%")

    print(f"\n🏆 Top prediction: {CLASS_NAMES[top_idxs[0]]} ({top_probs[0]*100:.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Predict CIFAR-10 class for a single image")
    parser.add_argument("image_path", type=str, help="Path to the image file")
    parser.add_argument(
        "--checkpoint", type=str, default="best_resnet18_cifar10.pth", help="Path to model checkpoint"
    )
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print(f"❌ Image not found: {args.image_path}")
        return

    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("Run train.py first to train and save the model.")
        return

    predict(args.image_path, args.checkpoint)


if __name__ == "__main__":
    main()