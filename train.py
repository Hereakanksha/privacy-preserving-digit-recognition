"""
train.py
========
STEP 1 of the pipeline: train the CNN on MNIST and export weights.

What it does
------------
1. Downloads MNIST (60k train / 10k test images) via torchvision.
2. Trains `MnistCNN` (from model.py) with Adam + cross-entropy loss.
3. Evaluates accuracy on the test set after every epoch.
4. Saves two artifacts:
      artifacts/mnist_cnn.pth        -> full model weights (for the CLIENT)
      artifacts/server_weights.npz   -> only fc2 weight + bias (for the SERVER)

Why two files?
    The server should only ever see what it needs: the final linear layer.
    The client keeps the convolutional feature extractor. Exporting the
    server's part as plain NumPy arrays also means server.py does not even
    need PyTorch installed.

Run:
    python train.py
    python train.py --epochs 5
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config
from model import MnistCNN


def get_data_loaders(batch_size: int, test_batch_size: int):
    """
    Build PyTorch DataLoaders for the MNIST train and test splits.

    transforms.ToTensor()   : PIL image (0..255) -> float tensor (0..1), shape (1, 28, 28)
    transforms.Normalize()  : (x - mean) / std, so inputs are roughly zero-centred,
                              which makes training faster and more stable.
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)),
    ])

    train_set = datasets.MNIST(config.DATA_DIR, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(config.DATA_DIR, train=False, download=True, transform=transform)

    # shuffle=True for training so every epoch sees batches in a new order.
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=test_batch_size, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, criterion, device, epoch):
    """Standard supervised training loop for a single epoch."""
    model.train()  # enable dropout
    running_loss = 0.0

    for batch_idx, (images, labels) in enumerate(loader):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()              # 1. clear gradients from previous step
        logits = model(images)             # 2. forward pass -> (B, 10)
        loss = criterion(logits, labels)   # 3. cross-entropy between logits and true digits
        loss.backward()                    # 4. back-propagate
        optimizer.step()                   # 5. update weights

        running_loss += loss.item()
        if (batch_idx + 1) % 200 == 0:
            print(f"  epoch {epoch} | batch {batch_idx + 1:4d}/{len(loader)} "
                  f"| avg loss {running_loss / 200:.4f}")
            running_loss = 0.0


@torch.no_grad()  # no gradients needed for evaluation -> faster, less memory
def evaluate(model, loader, device):
    """Return test accuracy (in %)."""
    model.eval()  # disable dropout
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)   # class with the largest logit
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def export_server_weights(model: MnistCNN, path: str):
    """
    Save ONLY the final layer (fc2) as NumPy arrays for the server.

    nn.Linear stores its weight with shape (out_features, in_features) = (10, 64)
    and computes y = x @ W^T + b.

    TenSEAL's CKKSVector.matmul(M) computes  x @ M  for a plaintext matrix M,
    so we store the TRANSPOSE W^T with shape (64, 10). The server can then
    call enc_x.matmul(weight) directly without reshaping anything.
    """
    weight_t = model.fc2.weight.detach().cpu().numpy().T   # (64, 10)
    bias = model.fc2.bias.detach().cpu().numpy()           # (10,)
    np.savez(path, weight=weight_t, bias=bias)
    print(f"Saved server weights  -> {path}  (weight {weight_t.shape}, bias {bias.shape})")


def main():
    parser = argparse.ArgumentParser(description="Train the MNIST CNN.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    args = parser.parse_args()

    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    train_loader, test_loader = get_data_loaders(args.batch_size, config.TEST_BATCH_SIZE)

    model = MnistCNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()  # combines log-softmax + negative log-likelihood

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model, train_loader, optimizer, criterion, device, epoch)
        acc = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}: test accuracy = {acc:.2f}%")

    # ---- Save artifacts ----
    torch.save(model.state_dict(), config.MODEL_PATH)
    print(f"Saved full model      -> {config.MODEL_PATH}")
    export_server_weights(model, config.SERVER_WEIGHTS_PATH)


if __name__ == "__main__":
    main()
