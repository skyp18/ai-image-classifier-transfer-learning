# Image Classification with Transfer Learning

## Project Overview
Complete end-to-end project for classifying images using transfer learning with pretrained ResNet18. Demonstrates full ML pipeline from data preprocessing to deployment.

## 📋 What's Included
- `train.py` - Train ResNet18 on CIFAR-10 (generates model file)
- `evaluate.py` - Evaluate model performance
- `predict.py` - Predict single image class from CLI
- `app.py` - Streamlit web interface (upload image → get prediction)
- `requirements.txt` - Python dependencies

## 🏋️ Why This Repo Is Small (~5MB)

The trained model file `best_resnet18_cifar10.pth` (~45MB) is **not included** in this repository. This keeps the repo lightweight and fast to clone, while still providing a complete, functional project.

**How to get the model:** Run the training script (see below).

## 🏋️ Training the Model

To train the model and generate `best_resnet18_cifar10.pth`:

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train the model (5-10 epochs, ~2-5 minutes on CPU, faster on GPU)
python train.py --epochs 5

# 3. Model saved as: best_resnet18_cifar10.pth
```

**Training details:**
- Uses transfer learning: ResNet18 pretrained on ImageNet, frozen backbone, new classifier head
- Dataset: CIFAR-10 (60,000 32x32 color images in 10 classes)
- Auto-downloads CIFAR-10 on first run
- Saves only the best model based on validation accuracy

## 🚀 Running the App (After Training)

After training generates the model:

```bash
streamlit run app.py
```

Then open your browser and upload any JPG/PNG image to get a prediction:
- Classes: airplane, car, bird, cat, deer, dog, frog, horse, ship, truck
- Shows confidence bar chart for all 10 classes

## 📊 Project Demonstrates
- **Transfer Learning**: ResNet18 pretrained on ImageNet, frozen backbone, trained new FC head
- **Full ML Pipeline**: Data loading → training with validation → evaluation → deployment
- **Efficient Training**: Only ~5K trainable parameters (just the classification layer)
- **Data Augmentation**: Random horizontal flip + random crop prevents overfitting
- **Deployment**: Streamlit web app with file upload interface
- **Model Persistence**: `torch.save(state_dict)` + `load_state_dict()`

## 🛠️ Tech Stack
- Python 3.8+
- PyTorch 2.0+ / torchvision
- Streamlit for web interface
- CIFAR-10 standard dataset
- ResNet18 architecture

## 🎯 Interview Talking Points
1. **Why transfer learning?** (Feature reuse, faster convergence, less data-hungry)
2. **Why freeze the backbone?** (Prevents catastrophic forgetting, faster training)
3. **Why exclude the model from Git?** (Keeps repo small ~5MB vs 45MB, standard ML practice)
4. **How would you retrain for your own classes?** (Replace CIFAR-10 with your dataset, change `num_classes` in model definition)
5. **What would you improve given more time?** (Learning rate scheduling, hyperparameter search, larger model, more epochs)

## 📦 Local Development

```bash
# Clone repo
git clone https://github.com/YOURUSERNAME/REPO_NAME.git
cd REPO_NAME

# Install dependencies
pip install -r requirements.txt

# Train model (generates best_resnet18_cifar10.pth)
python train.py --epochs 5

# Run app
streamlit run app.py