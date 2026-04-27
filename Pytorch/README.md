# 🔥 PyTorch Revision Kit — Focused Deep Dive
> Based on [mrdbourke/pytorch-deep-learning](https://github.com/mrdbourke/pytorch-deep-learning)  
> Tailored for: **Backpropagation · Model Building · Training Loops · Transfer Learning · Architecture Understanding**

---

## 📌 What This Kit Is

This isn't a full course rehash. It's a **targeted revision system** built around the 4 things you said you need to re-solidify:

| # | Topic | Source Chapters | Practice File |
|---|-------|----------------|---------------|
| 1 | **Backpropagation & Autograd** | Ch 00, 01 | `01_backprop_autograd.ipynb` |
| 2 | **Model Building & Architecture** | Ch 01, 02, 03, 08 | `02_model_building_architecture.ipynb` |
| 3 | **Training Loops** | Ch 01, 02, 03 | `03_training_loops.ipynb` |
| 4 | **Transfer Learning** | Ch 06 | `04_transfer_learning.ipynb` |

Each practice file has three layers:
- 🧠 **Concept recap** — the mental model in plain English
- 💻 **Fill-in-the-blank exercises** — skeleton code you complete
- 🔨 **Build-from-scratch challenge** — no scaffolding, just a spec

---

## 🗺️ Course Map (Full Picture)

```
00 - Fundamentals         → Tensors, ops, GPU basics
01 - Workflow             → THE blueprint: data → model → loss → optimizer → train loop
02 - Classification       → Binary/multi-class, activation fns, metrics
03 - Computer Vision      → CNNs, Conv2d, MaxPool, FashionMNIST
04 - Custom Datasets      → ImageFolder, DataLoader, transforms
05 - Going Modular        → Scripts: engine.py, model_builder.py, train.py
06 - Transfer Learning    ★ → EfficientNet, feature extraction vs fine-tuning
07 - Experiment Tracking  → TensorBoard, MLflow patterns
08 - Paper Replicating    ★ → ViT from scratch (architecture deep dive)
09 - Model Deployment     → TorchScript, ONNX, Gradio/FastAPI serving
```

★ = critical for your focus areas

---

## 🧠 Core Mental Models You Must Own

### 1. The Autograd Graph
```
forward pass  → builds computation graph
loss.backward() → walks graph backward, computes ∂loss/∂param for each leaf
optimizer.step() → nudges each param by -lr * grad
optimizer.zero_grad() → clears grads (MUST happen before next forward)
```
**The one thing people forget:** `zero_grad()` must come BEFORE the forward pass in the loop,
or gradients accumulate across batches and your loss goes haywire.

### 2. Every Model Is Just `nn.Module`
```python
class MyModel(nn.Module):
    def __init__(self):         # define layers here (they get registered)
        super().__init__()
        self.layer = nn.Linear(10, 5)
    
    def forward(self, x):      # define the computation here
        return self.layer(x)
```
`parameters()` walks the registered layers and returns their weights.
`state_dict()` / `load_state_dict()` is how you save/load.

### 3. The Canonical Training Loop (burn this in)
```python
model.train()
for batch, (X, y) in enumerate(train_loader):
    X, y = X.to(device), y.to(device)
    
    y_pred = model(X)           # 1. forward
    loss = loss_fn(y_pred, y)   # 2. loss
    
    optimizer.zero_grad()       # 3. zero grads
    loss.backward()             # 4. backward
    optimizer.step()            # 5. update
```

### 4. Transfer Learning: Feature Extract vs Fine-Tune
```
Feature Extraction:
  - freeze ALL pretrained weights (requires_grad=False)
  - only train the new classifier head
  - use when: small dataset, similar domain

Fine-Tuning:
  - unfreeze SOME or ALL layers after initial training
  - use smaller lr for pretrained layers
  - use when: enough data, need domain adaptation
```

### 5. Architecture Reading Cheatsheet
| Layer | What it does | Key params |
|-------|-------------|------------|
| `nn.Linear(in, out)` | Fully connected | in_features, out_features |
| `nn.Conv2d(in_ch, out_ch, k)` | 2D convolution | in_channels, out_channels, kernel_size |
| `nn.MaxPool2d(k)` | Spatial downsampling | kernel_size, stride |
| `nn.BatchNorm2d(ch)` | Normalize per channel | num_features |
| `nn.Dropout(p)` | Regularization | p (drop probability) |
| `nn.ReLU()` | Non-linearity | - |
| `nn.Sequential(...)` | Stack layers in order | layers |

---

## 📅 Revision Plan (5-Day Sprint)

| Day | Focus | Time | Target |
|-----|-------|------|--------|
| 1 | Autograd + backprop mechanics | 2h | Complete `01_backprop_autograd.ipynb` |
| 2 | `nn.Module` + building custom architectures | 2h | Complete `02_model_building_architecture.ipynb` |
| 3 | Training loops — classification + regression | 2h | Complete `03_training_loops.ipynb` |
| 4 | Transfer learning: EfficientNet / ResNet | 2h | Complete `04_transfer_learning.ipynb` |
| 5 | **Integration day** | 2h | Build a mini end-to-end pipeline from memory |

---

## 🔗 Key References (Direct Links)

| Resource | Link |
|----------|------|
| Book: Chapter 01 (Workflow) | https://www.learnpytorch.io/01_pytorch_workflow/ |
| Book: Chapter 06 (Transfer Learning) | https://www.learnpytorch.io/06_pytorch_transfer_learning/ |
| Book: Chapter 08 (ViT / Paper Replicating) | https://www.learnpytorch.io/08_pytorch_paper_replicating/ |
| PyTorch `autograd` docs | https://pytorch.org/docs/stable/autograd.html |
| PyTorch `nn.Module` docs | https://pytorch.org/docs/stable/generated/torch.nn.Module.html |
| `torchvision.models` (pretrained) | https://pytorch.org/vision/stable/models.html |

---

## ⚡ Quick-Fire Recall Questions

Test yourself before each session. If you can't answer these cold, that's the gap to fix.

**Backprop:**
- What does `requires_grad=True` do?
- What is `loss.backward()` actually computing?
- Why do we call `optimizer.zero_grad()` every iteration?
- What's the difference between `.detach()` and `torch.no_grad()`?

**Model Building:**
- How do you check the total number of trainable parameters?
- What's the difference between `model.eval()` and `torch.no_grad()`?
- How do you freeze all layers in a model?
- What does `super().__init__()` do in `nn.Module`?

**Training Loops:**
- What's the right order: zero_grad → forward → loss → backward → step?
- When do you call `model.train()` vs `model.eval()`?
- How do you move a batch to GPU correctly?
- What does `loss_fn(logits, y)` vs `loss_fn(probs, y)` mean for CrossEntropyLoss?

**Transfer Learning:**
- How do you load a pretrained EfficientNet-B0?
- How do you replace the classifier head?
- What's `model.features` vs `model.classifier`?
- How do you freeze weights? How do you check what's frozen?

---

## 🛠️ Setup

```bash
pip install torch torchvision torchaudio
pip install matplotlib scikit-learn torchinfo
pip install torchmetrics  # for clean metric tracking
```

Check GPU:
```python
import torch
print(torch.cuda.is_available())  # True if CUDA
print(torch.backends.mps.is_available())  # True if Apple Silicon
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
```
