# Convolutional neural network in PyTorch.
#
# The network of the lecture notes (Hjorth-Jensen, Sec. 10.10) and Raschka et al. (ch. 14), with 11 outputs:
#   Conv(32, 3x3, P=1) - ReLU - MaxPool 2x2 - Conv(64, 3x3, P=1) - ReLU - MaxPool 2x2
#   - Flatten - Dense 1024 - ReLU - Dropout 0.5 - Dense 11 (logits),
# trained with Adam on minibatches of 64.
#
# Reused from the shared code: seed, N_CLASSES and make_batches (src/data.py), so the CNN is
# trained on the same kind of shuffled minibatches as NeuralNetwork.train.
#
# LLM-assisted
# ------------
# Tool: Claude (Claude Opus 5.5, claude.ai, December 2026)
# Role: Wrote the functions in this file from the PyTorch programs of the lecture notes
#       (Sec. 10.10) and Raschka et al. (ch. 14); tested in tests/test_cnn.py.

import copy
import time
import numpy as np

import torch
import torch.nn as nn

from src.data import seed, N_CLASSES, make_batches

# DATA
def get_device():
    """An NVIDIA GPU if there is one, otherwise the CPU."""
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def standardize_images(X_train, X_other):
    """
    Standardize with one mean and one standard deviation, computed from the training images only.
    Same interface as scale_data in src/data.py. Returns X_train_scaled, X_other_scaled, mean, std.
    """
    mean = float(np.mean(X_train))
    std = float(np.std(X_train))
    return (X_train - mean) / std, (X_other - mean) / std, mean, std


def to_tensors(X, y=None):
    """Images (n, 28, 28) -> float32 tensor (n, 1, 28, 28); labels -> int64 tensor."""
    X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1)
    if y is None:
        return X_t
    
    y_t = torch.tensor(np.asarray(y), dtype=torch.long)
    return X_t, y_t


# MODEL
def build_cnn(n_filters=(32, 64), kernel_size=3, n_dense=1024, dropout=0.5, n_classes=N_CLASSES, seed=seed):
    """
    Conv2d -> ReLU -> MaxPool2d(2) for every entry in n_filters, then
    Flatten -> Dense(n_dense) -> ReLU -> Dropout -> Dense(n_classes).
    Padding P = F // 2 keeps the size in each convolution; each pooling halves it (28 -> 14 -> 7).
    The output is logits: nn.CrossEntropyLoss applies the softmax itself.
    """
    torch.manual_seed(seed)                                  # reproducible initial weights
    layers, c_in, size = [], 1, 28
    for k in n_filters:                                      # padding - keeping the size in each convlution
        layers += [nn.Conv2d(c_in, k, kernel_size, padding=kernel_size // 2), nn.ReLU(), nn.MaxPool2d(2, 2)]
        c_in, size = k, size // 2                            # depth becomes K, size is halved
    
    layers += [nn.Flatten(), nn.Linear(c_in * size * size, n_dense), nn.ReLU(),
               nn.Dropout(dropout), nn.Linear(n_dense, n_classes)]
    return nn.Sequential(*layers)


def count_params(model):
    """Number of trainable parameters; for one conv layer (F * F * D_in) * K + K."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def layer_summary(model):
    """(layer name, output shape, parameters) for every layer, for the parameter table in the report."""
    x = torch.zeros(1, 1, 28, 28, device=next(model.parameters()).device)
    rows = []
    model.eval()
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            rows.append((layer.__class__.__name__, tuple(x.shape[1:]), sum(p.numel() for p in layer.parameters())))
    return rows



# TRAINING AND PREDICTION

def evaluate(model, X, y, loss_fn, batch_size=1000):
    """Mean loss and accuracy on (X, y), with dropout off and no gradients."""
    device = next(model.parameters()).device
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            x_batch, y_batch = X[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
            logits = model(x_batch)
            total_loss += loss_fn(logits, y_batch).item() * len(x_batch)
            correct += (logits.argmax(1) == y_batch).sum().item()
    return total_loss / len(X), correct / len(X)


def train_cnn(model, X_train, y_train, X_val=None, y_val=None, lr=1e-3, weight_decay=0.0,
              epochs=10, batch_size=64, patience=None, device=None, verbose=True):
    """
    Adam on shuffled minibatches (make_batches from src/data.py) with the softmax cross entropy.

    weight_decay : L2 penalty in Adam, adds weight_decay * w to the gradient
                   (the cost (weight_decay / 2) * sum(w^2); weight_decay = 2 * lambda of Project 2).
    X_val, y_val : if given, the validation loss and accuracy are recorded after every epoch.
    patience     : early stopping: stop when the validation loss has not improved for `patience`
                   epochs and restore the weights of the best epoch. None -> train all epochs.

    Returns history (train_loss, train_acc, val_loss, val_acc per epoch, best_epoch) and the
    training time in seconds. train_loss/train_acc are means over the minibatches, with dropout on.
    """
    device = get_device() if device is None else device
    rng = np.random.default_rng(seed)                         # minibatches
    torch.manual_seed(seed)                                   # dropout masks
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()                           # expects logits, applies the softmax

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "best_epoch": epochs}
    best_loss, best_state, bad_epochs, train_time = np.inf, None, 0, 0.0
    n = len(X_train)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()                                         # dropout on
        run_loss, run_correct = 0.0, 0
        for idx in make_batches(n, batch_size, rng):
            idx = torch.from_numpy(idx)
            x_batch, y_batch = X_train[idx].to(device), y_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward()                                   # backpropagation by automatic differentiation
            optimizer.step()
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == y_batch).sum().item()
        train_time += time.time() - t0
        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(run_correct / n)
        msg = f"epoch {epoch:3d}: train loss {run_loss / n:.4f}, acc {run_correct / n:.4f}"

        if X_val is not None:
            val_loss, val_acc = evaluate(model, X_val, y_val, loss_fn)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += f" | val loss {val_loss:.4f}, acc {val_acc:.4f}"
            if patience is not None:
                if val_loss < best_loss:
                    best_loss, bad_epochs, history["best_epoch"] = val_loss, 0, epoch
                    best_state = copy.deepcopy(model.state_dict())
                else:
                    bad_epochs += 1
        if verbose:
            print(msg + f" ({train_time:.0f} s)")
        if patience is not None and bad_epochs >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)                     # weights of the best validation epoch
    else:
        history["best_epoch"] = len(history["train_loss"])    # no early stopping: the last epoch
    return history, train_time


def predict_prob(model, X, batch_size=1000):
    """Class probabilities (n, 11) as float64, rows summing to 1, dropout off: ready for save_results."""
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        out = [torch.softmax(model(X[i:i + batch_size].to(device)), dim=1).cpu()
               for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy().astype(np.float64)


# WHAT THE NETWORK HAS LEARNED

def first_layer_filters(model):
    """The learned filters of the first convolution layer, as an array (K, F, F)."""
    conv = next(layer for layer in model if isinstance(layer, nn.Conv2d))
    return conv.weight.detach().cpu().numpy()[:, 0]


def feature_maps(model, x):
    """Feature maps of one image x (1, 1, 28, 28) after every conv + ReLU: a list of arrays (K, H, W)."""
    x = x.to(next(model.parameters()).device)
    maps, after_conv = [], False
    model.eval()
    with torch.no_grad():
        for layer in model:
            if isinstance(layer, nn.Flatten):
                break                                         # the dense part: no more feature maps
            x = layer(x)
            if isinstance(layer, nn.ReLU) and after_conv:
                maps.append(x[0].cpu().numpy())
            after_conv = isinstance(layer, nn.Conv2d)
    return maps
