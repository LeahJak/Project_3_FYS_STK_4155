# Convolutional neural network in PyTorch.
# Owner: CNN person.

import copy
import time
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms

from src.data import seed, N_CLASSES, make_batches

# DATA
def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def standardize_images(X_train, X_other):
    mean = float(np.mean(X_train))
    std = float(np.std(X_train))
    return (X_train - mean) / std, (X_other - mean) / std, mean, std

def to_tensors(X, y=None):
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1)
    if y is None:
        return X_t
    y_t = torch.tensor(np.asarray(y), dtype=torch.long)
    return X_t, y_t


# MODEL
def build_cnn(n_filters=(32,64), kernel_size=3, n_dense=1024, dropout=0.5, head="dense", n_classes=N_CLASSES, image_size=28, seed=seed):
    if kernel_size % 2 != 1:
        raise ValueError("kernel_size must be odd for 'same' padding")
    if head not in ("dense", "gap"):
        raise ValueError("head must be 'dense' or 'gap")

    torch.manual_seed(seed)
    layers = []
    c_in, size = 1, image_size
    for k in n_filters:
        layers += [nn.Conv2d(c_in, k, kernel_size, padding=kernel_size // 2), nn.ReLU()]

# Plan (fill in):
# - Input: src.data.load_train_val(flatten=False) gives (n, 28, 28);
#   convert with torch.tensor(X, dtype=torch.float32).unsqueeze(1) -> (n, 1, 28, 28).


# - Model: a few Conv2d -> ReLU -> MaxPool2d blocks, then Linear layers with
#   11 outputs. Use nn.CrossEntropyLoss (it applies the softmax itself, so
#   apply torch.softmax to the outputs before saving probabilities).


# - Training loop with Adam, minibatches, early stopping on the validation set.


# - Do NOT use horizontal flips as augmentation: they turn left organs into
#   right organs (femur, kidney, lung) while keeping the label.


# - Hyperparameters: learning rate, number of filters, kernel size, depth,
#   dropout / weight decay. Heat maps or curves with src.plotting.


# - Number of parameters: sum(p.numel() for p in model.parameters() if p.requires_grad).


# - Final run: probabilities on the full test set -> src.evaluation.save_results(
#       "cnn", proba, y_test, train_time, n_params).


# - Figures: learned filters of the first layer and a few feature maps.
#

# Seeds: torch.manual_seed(seed) and np.random.default_rng(seed), seed from src.data.
