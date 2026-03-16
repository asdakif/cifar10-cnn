"""
CIFAR-10 data loading with train / validation / test splits.

CIFAR-10 original split:
  - 50,000 train images  -> we split into 45,000 train + 5,000 validation
  - 10,000 test  images  -> unchanged test set
"""

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# Training augmentation
TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])

# Evaluation transform (no augmentation)
EVAL_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2023, 0.1994, 0.2010)),
])


def get_loaders(data_dir: str = "./data",
                batch_size: int = 128,
                val_fraction: float = 0.1,
                num_workers: int = 2,
                seed: int = 42):
    """
    Returns (train_loader, val_loader, test_loader).
    """
    full_train = datasets.CIFAR10(data_dir, train=True,
                                  transform=TRAIN_TRANSFORM, download=True)
    full_train_eval = datasets.CIFAR10(data_dir, train=True,
                                       transform=EVAL_TRANSFORM, download=False)
    test_set = datasets.CIFAR10(data_dir, train=False,
                                transform=EVAL_TRANSFORM, download=True)

    n_val = int(len(full_train) * val_fraction)
    n_train = len(full_train) - n_val
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = random_split(
        range(len(full_train)), [n_train, n_val], generator=generator
    )

    train_subset = torch.utils.data.Subset(full_train, train_indices)
    val_subset = torch.utils.data.Subset(full_train_eval, val_indices)

    train_loader = DataLoader(train_subset, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers,
                            pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=batch_size,
                             shuffle=False, num_workers=num_workers,
                             pin_memory=True)

    print(f"Train: {len(train_subset):,}  |  Val: {len(val_subset):,}  |  Test: {len(test_set):,}")
    return train_loader, val_loader, test_loader
