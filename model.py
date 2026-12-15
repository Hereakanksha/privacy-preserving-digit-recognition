"""
model.py
========
Defines the CNN used for MNIST digit classification.

Design idea: a SPLIT model
--------------------------
The network is deliberately split into two parts so it can be used for
privacy-preserving inference:

    image (1x28x28)
        |
        v
    +---------------------------+
    |  feature_extractor        |   runs on the CLIENT, in plaintext
    |  conv -> relu -> pool     |   (needs non-linear ops: ReLU and max-pool,
    |  conv -> relu -> pool     |    which CKKS cannot evaluate exactly)
    |  flatten -> fc -> relu    |
    +---------------------------+
        |
        v   64-dim feature vector  --> ENCRYPTED with CKKS by the client
        |
    +---------------------------+
    |  classifier (fc 64 -> 10) |   runs on the SERVER, on ENCRYPTED data
    |  y = W x + b              |   (purely linear = dot products, which CKKS
    +---------------------------+    supports natively)
        |
        v   10 encrypted logits  --> DECRYPTED by the client, argmax = digit

Why split here?
    * CKKS supports addition and multiplication, i.e. linear algebra.
    * ReLU and max-pooling are non-polynomial -> they can only be
      approximated under encryption (expensive and inaccurate).
    * The last layer is a pure matrix-vector product, which is exactly the
      "encrypted dot-product computation" the server performs.

Used by:
    train.py    -> builds and trains MnistCNN
    client.py   -> loads trained weights, calls .extract_features()
    validate.py -> loads trained weights, computes plaintext reference logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Size of the feature vector that the client encrypts and sends.
# Kept small (64) so the encrypted matrix multiplication on the server is fast.
FEATURE_DIM = 64
NUM_CLASSES = 10


class MnistCNN(nn.Module):
    """A small LeNet-style CNN for 28x28 grayscale digits."""

    def __init__(self):
        super().__init__()

        # ---------------- Convolutional block 1 ----------------
        # Input : 1 x 28 x 28
        # Conv  : 16 filters of 5x5, padding=2 keeps spatial size -> 16 x 28 x 28
        # Pool  : 2x2 max-pool halves spatial size                -> 16 x 14 x 14
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=5, padding=2)

        # ---------------- Convolutional block 2 ----------------
        # Conv  : 32 filters of 5x5, padding=2                    -> 32 x 14 x 14
        # Pool  : 2x2 max-pool                                    -> 32 x 7 x 7
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=5, padding=2)

        # Shared pooling layer (it has no weights, so it can be reused).
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Dropout reduces over-fitting during training (disabled in eval mode).
        self.dropout = nn.Dropout(p=0.25)

        # ---------------- Fully connected layers ----------------
        # fc1: flattened conv output (32*7*7 = 1568) -> 64 features  (CLIENT side)
        self.fc1 = nn.Linear(32 * 7 * 7, FEATURE_DIM)

        # fc2: 64 features -> 10 class scores (logits)               (SERVER side)
        # This is the ONLY layer evaluated homomorphically.
        self.fc2 = nn.Linear(FEATURE_DIM, NUM_CLASSES)

    # ------------------------------------------------------------------
    # Client part
    # ------------------------------------------------------------------
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run every layer EXCEPT the final classifier.

        Args:
            x: tensor of shape (batch, 1, 28, 28), already normalised.
        Returns:
            tensor of shape (batch, 64) - the vector the client will encrypt.
        """
        x = self.pool(F.relu(self.conv1(x)))   # (B, 16, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))   # (B, 32, 7, 7)
        x = torch.flatten(x, start_dim=1)      # (B, 1568)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))                # (B, 64)  non-linear activation
        return x

    # ------------------------------------------------------------------
    # Server part (plaintext version - used for training and as reference)
    # ------------------------------------------------------------------
    def classify(self, features: torch.Tensor) -> torch.Tensor:
        """
        The final linear layer: logits = features @ W^T + b.

        The server performs exactly this computation, but on an ENCRYPTED
        feature vector (see server.py). Keeping a plaintext version here
        lets validate.py compute the "ground-truth" logits for comparison.
        """
        return self.fc2(features)              # (B, 10)

    # ------------------------------------------------------------------
    # Full forward pass (used during training)
    # ------------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classify(self.extract_features(x))


def load_trained_model(path: str, device: str = "cpu") -> MnistCNN:
    """
    Helper used by client.py and validate.py.

    Builds a fresh MnistCNN, loads the saved weights from `path`, and puts
    the model in evaluation mode (disables dropout so outputs are
    deterministic).
    """
    model = MnistCNN().to(device)
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
