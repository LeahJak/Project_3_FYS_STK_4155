# Convolutional neural network in PyTorch.
# 
#   Conv(32, 3x3, P=1) - ReLU - MaxPool 2x2 - Conv(64, 3x3, P=1) - ReLU - MaxPool 2x2
#   - Flatten - Dense 1024 - ReLU - Dropout 0.5 - Dense 11 (logits),
# trained with Adam (lr 1e-3) on minibatches of 64.
#
# Reused from the shared code:
#   - src.data.seed, N_CLASSES       : same seed and number of classes as everybody else
#   - src.data.make_batches          : the same shuffled minibatches as NeuralNetwork.train (Project 2)
#   - src.data.scale_data            : same interface (X_train, X_other) -> (.., .., mean, std)
#                                      copied by standardize_images below

import copy
import time
import numpy as np

import torch
import torch.nn as nn

from src.data import seed, N_CLASSES, make_batches

# DATA
def get_device():
    # the fastest available device: NVIDIA GPU (cuda) or CPU
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def standardize_images(X_train, X_other):
    # standardize images with 1 mean and 1 standard deviation, computed from the training images only

    mean = float(np.mean(X_train))
    std = float(np.std(X_train))
    return (X_train - mean) / std, (X_other - mean) / std, mean, std


# - Input: src.data.load_train_val(flatten=False) gives (n, 28, 28);
#   convert with torch.tensor(X, dtype=torch.float32).unsqueeze(1) -> (n, 1, 28, 28).
def to_tensors(X, y=None):
    # NumPy images (n ,28, 28) --> float32 tensor (n, 1, 28, 28)

    X_t = torch.tensor(np.asarray(X), dtype=torch.float32).unsqueeze(1)
    if y is None:
        return X_t
    y_t = torch.tensor(np.asarray(y), dtype=torch.long)
    return X_t, y_t


# MODEL - not validated

# - Model: a few Conv2d -> ReLU -> MaxPool2d blocks, then Linear layers with 11 outputs. 

def build_cnn(n_filters=(32,64), kernel_size=3, n_dense=1024, dropout=0.5, head="dense", n_classes=N_CLASSES, image_size=28, seed=seed):
    # A stack of convolutional blocks Conv2d --> ReLU --> MaxPool2d(2), followed by a head
    # params:
    # n_filters - number of filters K in conv block
    # kernel_size - filter size F (odd)
    # n_dense - nodes in the hidden dense layer
    # dropout - dropout probability before the output layer
    # head - "dense" --> flatten - Dense(n_dense) - ReLU - Dropout - Dense(n_classes)
    #      - "gap" --> global avg pooling of every feature map - Dense(n_classes)
    #         GAP removes where in the picture the feature was found
    # seed - seed for the initial weights
    
    if kernel_size % 2 != 1: 
        raise ValueError("kernel_size must be odd for 'same' padding")
    if head not in ("dense", "gap"):
        raise ValueError("head must be 'dense' or 'gap")

    torch.manual_seed(seed) # reproducible initial weights
    layers = []
    c_in, size = 1, image_size

    for k in n_filters:
        # padding - keeping the size in each convlution
        layers += [nn.Conv2d(c_in, k, kernel_size, padding= kernel_size//2), nn.ReLU(), nn.MaxPool2d(2, 2)]
        c_in, size =  k, size//2 # depth becomes K, size is halved
    
    if head == "gap":
        layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, n_classes)]
    elif n_dense:
        layers += [nn.Flatten(), nn.Linear(c_in * size * size, n_dense), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_dense, n_classes)]
    else:
        layers += [nn.Flatten(), nn.Linear(c_in * size * size, n_classes)]
    return nn.Sequential(*layers)


# - Number of parameters: sum(p.numel() for p in model.parameters() if p.requires_grad).
def count_params(model):
    # nymber of trainable params
    # for a layer: (F * F * D_in) * K + K
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# - Hyperparameters: learning rate, number of filters, kernel size, depth, dropout / weight decay. 
def layer_summary(model, image_size=28):
    # output shape and number of params of every layer
    # for the parameter table in the report (compare with the formula W2 = (W1 - F + 2P) / S + 1 by hand). 
    # Returns a list of (layer name, output shape, parameters).
    
    device = next(model.parameters()).device
    x = torch.zeros(1, 1, image_size, image_size, device=device)
    rows = []
    model.eval()
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            n = sum(p.numel() for p in layer.parameters())
            rows.append((layer.__class__.__name__, tuple(x.shape[1:]), n))
    
    return rows


# TRAINING AND PREDICTION
def evaluate(model, X, y, loss_fn, batch_size=1000):
    # mean loss and accuracy on (X, y) with dropout off and no gradients
    device = next(model.parameters()).device
    model.eval()
    total_loss, accuracy = 0.0, 0

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            x_batch, y_batch = X[i:i + batch_size].to(device), y[i:i + batch_size].to(device)
            logits = model(x_batch)
            total_loss += loss_fn(logits, y_batch).item() * len(x_batch)
            accuracy += (logits.argmax(1) == y_batch).sum().item()
    return total_loss / len(X), accuracy / len(X)


# - Training loop with Adam, minibatches, early stopping on the validation set.
def train_cnn(model, X_train, y_train, X_val=None, y_val=None, lr=1e-3, weight_decay=0.0, epochs=10, batch_size=64, patience=None, rng=None, device=None, verbose=True, seed=seed):
    # train with Adam on shuffled minibatches and the softmax cross entropy
    # params:
    # lr - Adam learning rate
    # weight decay - L2 penalty in Adam
    # It equals "true" weight decay only for plain SGD
    # patience - early stopping
    # rng - NumPy generator for the minibatches 
    # train_time - training time in sec (without the validation passes)

    device = get_device() if device is None else device
    rng = np.random.default_rng(seed) if rng is None else rng
    torch.manual_seed(seed)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr = lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss() # expects logits and applies the softmax

    use_val = X_val is not None
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "epoch_time":[], "best_epoch": epochs}
    best_loss, best_state, bad_epochs = np.inf, None, 0
    train_time = 0.0
    n = len(X_train)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train() # dropout --> on
        run_loss, run_correct = 0.0, 0

        for idx in make_batches(n, batch_size, rng):
            idx = torch.from_numpy(idx)
            x_batch, y_batch = X_train[idx].to(device), y_train[idx].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x_batch)
            loss = loss_fn(logits, y_batch)
            loss.backward() # backpropagation by automatic differentiation
            optimizer.step()
            run_loss += loss.item() * len(idx)
            run_correct += (logits.argmax(1) == y_batch).sum().item()

        epoch_time = time.time() - t0
        train_time += epoch_time
        history["epoch_time"].append(epoch_time)
        history["train_loss"].append(run_loss / n)
        history["train_acc"].append(run_correct / n)

        msg = f"epoch {epoch:3d}: train loss {run_loss / n :.4f}, acc {run_correct / n :.4f}"

        if use_val:
            val_loss, val_acc = evaluate(model, X_val, y_val, loss_fn)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            msg += f"| val loss {val_loss :.4f}, acc {val_acc :.4f}"

            if patience is not None:
                if val_loss < best_loss:
                    best_loss, bad_epochs = val_loss, 0
                    best_state = copy.deepcopy(model.state_dict())
                    history["best_epoch"] = epoch
                else:
                    bad_epochs += 1

        if verbose:
            print(msg + f"({train_time:.0f}s)")
        if use_val and patience is not None and bad_epochs >= patience:
            if verbose:
                print(f'early stopping: best epoch {history["best_epoch"]}')
            break

    if best_state is not None:
        model.load_state_dict(best_state) # weights of the best validation epoch
    else:
        # no early stopping, or the validation loss was never finite (diverged run)
        # the last epoch that was actually trained
        history["best_epoch"] = len(history["train_loss"])
            
    return history, train_time
        
        
#   Use nn.CrossEntropyLoss (it applies the softmax itself, so
#   apply torch.softmax to the outputs before saving probabilities).

def predict_prob(model, X, batch_size=1000):
    # class probabilities
    # # rows summing to 1
    # dropout --> off
    device = next(model.parameters()).device
    model.eval()
    out = []

    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            out.append(torch.softmax(model(X[i:i + batch_size].to(device)), dim=1).cpu())
    
    return torch.cat(out).numpy().astype(np.float64)


# WHAT THE NETWORK HAS LEARNED - not validated
def first_layer_filters(model):
    # the learned filters of the 1st convolution layer, as NumPy array (K, F, F)
    conv = next(layer for layer in model if isinstance(layer, nn.Conv2d))
    return conv.weight.detach().cpu().numpy()[:, 0]


def feature_maps(model, x):
    # feature maps of one image after every convolution + ReLU (before the pooling)
    # x - tensor (1, 1, 28, 28)
    # Returns a list with one NumPy array (K, H, W) per conv block
    device = next(model.parameters()).device
    x = x.to(device)
    maps, after_conv = [], False
    model.eval()

    with torch.no_grad():
        for layer in model:
            if isinstance(layer, (nn.Flatten, nn.AdaptiveAvgPool2d)):
                break # the head: no more feature

            x = layer(x)
            if isinstance(layer, nn.ReLU) and after_conv:
                maps.append(x[0].cpu().numpy())

            after_conv = isinstance(layer, nn.Conv2d)
    return maps






