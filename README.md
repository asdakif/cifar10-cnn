# CIFAR-10 Image Classification with CNN

A convolutional neural network trained from scratch on the CIFAR-10 dataset, achieving **90.81% test accuracy**.

## Dataset

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 32×32 colour images across 10 classes:

| Label | Class      |
|-------|------------|
| 0     | airplane   |
| 1     | automobile |
| 2     | bird       |
| 3     | cat        |
| 4     | deer       |
| 5     | dog        |
| 6     | frog       |
| 7     | horse      |
| 8     | ship       |
| 9     | truck      |

**Split:** 45,000 train / 5,000 validation / 10,000 test

---

## Model Architecture

```
Input (3 × 32 × 32)
  └─ ConvBlock(3 → 64)    [Conv-BN-ReLU × 2 + MaxPool + Dropout2d]
  └─ ConvBlock(64 → 128)  [Conv-BN-ReLU × 2 + MaxPool + Dropout2d]
  └─ ConvBlock(128 → 256) [Conv-BN-ReLU × 2 + MaxPool + Dropout2d]
  └─ Flatten → Linear(4096 → 512) → BN → ReLU → Dropout(0.5)
  └─ Linear(512 → 10)
```

**Key design choices:**
- Double convolution blocks (VGG-style) for stronger feature extraction
- BatchNorm after every conv layer for training stability
- Cosine annealing LR schedule
- Label smoothing (0.1) to reduce overconfidence
- AdamW optimiser with weight decay

---

## Training

```bash
# Install dependencies
pip install -r requirements.txt

# Train + evaluate (single command)
python scripts/run_all.py

# Or separately
python scripts/train.py
python scripts/evaluate.py
```

**Hyperparameters:**

| Parameter       | Value              |
|-----------------|--------------------|
| Epochs          | 50                 |
| Batch size      | 128                |
| Learning rate   | 0.001 (cosine)     |
| Weight decay    | 1e-4               |
| Label smoothing | 0.1                |
| Optimiser       | AdamW              |

**Data augmentation (train only):** random horizontal flip, random crop (pad=4), colour jitter.

---

## Results

### Test Set Performance

| Metric        | Value      |
|---------------|------------|
| Test Accuracy | **90.81%** |
| Test Loss     | 0.3544     |
| Best Val Acc  | 91.20%     |

### Per-Class Results

| Class      | Precision | Recall | F1-Score | Support |
|------------|-----------|--------|----------|---------|
| airplane   | 0.9236    | 0.9190 | 0.9213   | 1000    |
| automobile | 0.9592    | 0.9640 | 0.9616   | 1000    |
| bird       | 0.8967    | 0.8590 | 0.8774   | 1000    |
| cat        | 0.8580    | 0.7430 | 0.7964   | 1000    |
| deer       | 0.8950    | 0.9210 | 0.9078   | 1000    |
| dog        | 0.8349    | 0.8950 | 0.8639   | 1000    |
| frog       | 0.9127    | 0.9410 | 0.9266   | 1000    |
| horse      | 0.9285    | 0.9350 | 0.9317   | 1000    |
| ship       | 0.9416    | 0.9510 | 0.9463   | 1000    |
| truck      | 0.9279    | 0.9530 | 0.9403   | 1000    |
| **avg**    | **0.9078**| **0.9081**|**0.9073**| 10000 |

> The hardest class is **cat** (F1=0.796), often confused with dog — a well-known CIFAR-10 challenge.

> Full classification report in [`results/classification_report.txt`](results/classification_report.txt)

### Training Curves

![Training curves](results/training_curves.png)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix.png)

---

## Project Structure

```
cifar10-cnn/
├── data/                        # Auto-downloaded by torchvision
├── models/
│   └── cifar10_cnn.pth          # Best checkpoint (saved by val acc)
├── results/
│   ├── training_curves.png
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   ├── history.json
│   └── summary.json
├── scripts/
│   ├── model.py                 # CNN architecture
│   ├── dataset.py               # Data loading & splits
│   ├── train.py                 # Training loop
│   ├── evaluate.py              # Metrics & plots
│   └── run_all.py               # Train + evaluate in one go
├── requirements.txt
└── README.md
```

---

## Environment

- Python 3.14
- PyTorch 2.10 (MPS / CUDA / CPU)
- torchvision 0.25
- scikit-learn, matplotlib, seaborn
