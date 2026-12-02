#!/usr/bin/env python
"""
Evaluation script: load the best trained model and report test metrics.
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torchvision.models as models_vis
import numpy as np
import matplotlib.pyplot as plt
import argparse
import os

# CIFAR-10 class names
CLASS_NAMES = ("airplane", "car", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def build_model(num_classes: int, checkpoint_path: str, device: torch.device):
    """Instantiate ResNet18 and load saved state-dict weights."""
    model = models_vis.resnet18(weights=None)  # we'll load weights manually
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def get_test_loader(data_dir: str = "./data", batch_size: int = 64):
    """Return a DataLoader for the CIFAR-10 test set (no augmentation)."""
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
            ),
        ]
    )
    test_set = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=test_transform
    )
    return DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2), CLASS_NAMES


def evaluate(model, loader, criterion, device):
    """Run one full evaluation epoch; return loss and accuracy."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    loss = running_loss / len(loader)
    acc = 100.0 * correct / total
    return loss, acc, all_preds, all_targets


def plot_confusion_matrix(cm, classes, normalize=False, title="Confusion Matrix", cmap=plt.cm.Blues):
    """Plot a (possibly normalized) confusion matrix."""
    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print("Raw confusion matrix")

    plt.figure(figsize=(8, 6))
    im = plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar(im)
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Threshold for text color
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d" if not normalize else ".2f"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained ResNet18 on CIFAR-10")
    parser.add_argument(
        "--checkpoint", type=str, default="best_resnet18_cifar10.pth", help="path to model checkpoint"
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data", help="directory for CIFAR-10 data"
    )
    parser.add_argument(
        "--normalize", action="store_true", help="normalize confusion matrix"
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load model
    if not os.path.exists(args.checkpoint):
        print(f"❌ Checkpoint not found: {args.checkpoint}")
        print("Run train.py first to generate the model.")
        return

    checkpoint_path = args.checkpoint
    # CIFAR-10 has 10 classes (hard-coded for this project)
    num_classes = 10

    model = build_model(num_classes, checkpoint_path, device)

    # Data
    test_loader, class_names = get_test_loader(data_dir=args.data_dir)
    # Ensure class_names match (CIFAR-10 order is fixed)
    criterion = nn.CrossEntropyLoss()

    # Evaluate
    test_loss, test_acc, all_preds, all_targets = evaluate(model, test_loader, criterion, device)

    print(f"\n📊 Test Set Results:")
    print(f"  Accuracy: {test_acc:.2f}%")
    print(f"  Loss: {test_loss:.4f}")

    # Per-class accuracy
    print("\nPer-class accuracy:")
    for i, cls in enumerate(class_names):
        mask = [j == i for j in all_targets]
        n_total = mask.count(True)
        n_correct = sum(1 for p, t in zip(all_preds, all_targets) if p == t and mask.count(True) > 0 and t == i)
        if n_total > 0:
            print(f"  {cls:12s}: {100.0 * n_correct / n_total:.1f}% ({n_correct}/{n_total})")

    # Confusion matrix
    cm = np.zeros((len(class_names), len(class_names)), dtype=int)
    for t, p in zip(all_targets, all_preds):
        cm[t][p] += 1

    plot_confusion_matrix(
        cm,
        classes=class_names,
        normalize=args.normalize,
        title="CIFAR-10 Confusion Matrix",
    )


if __name__ == "__main__":
    main()