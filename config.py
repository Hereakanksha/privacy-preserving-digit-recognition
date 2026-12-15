"""
config.py
=========
Central configuration for the whole project.

Every other module imports its settings from here, so there is exactly ONE
place to change file paths, CKKS encryption parameters, training
hyper-parameters, or the server address.

    model.py      -> (nothing; architecture is self-contained)
    train.py      -> DATA_DIR, ARTIFACTS_DIR, MODEL_PATH, SERVER_WEIGHTS_PATH, training params
    he_utils.py   -> CKKS_* parameters
    server.py     -> SERVER_WEIGHTS_PATH, SERVER_HOST, SERVER_PORT
    client.py     -> MODEL_PATH, SERVER_URL, DATA_DIR
    validate.py   -> everything above + TOLERANCE
"""

import os

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# Absolute path of the folder that contains this file (the project root).
# Using an absolute path means scripts work no matter which directory you
# launch them from.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Where torchvision downloads / caches the MNIST dataset.
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# Where training outputs are stored (model weights, exported server weights).
ARTIFACTS_DIR = os.path.join(PROJECT_ROOT, "artifacts")

# Full PyTorch state_dict of the trained CNN.
# Used by the CLIENT (it needs the convolutional feature extractor).
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "mnist_cnn.pth")

# Only the weights of the final fully-connected layer, as NumPy arrays.
# Used by the SERVER (it never needs the rest of the network).
SERVER_WEIGHTS_PATH = os.path.join(ARTIFACTS_DIR, "server_weights.npz")

# --------------------------------------------------------------------------
# Training hyper-parameters (used by train.py)
# --------------------------------------------------------------------------
BATCH_SIZE = 64          # images per gradient step
TEST_BATCH_SIZE = 1000   # images per evaluation step (no gradients -> can be larger)
EPOCHS = 3               # full passes over the 60,000 training images
LEARNING_RATE = 1e-3     # Adam step size
SEED = 42                # for reproducible results

# MNIST normalisation constants (mean / std of all training pixels).
# Both train.py and client.py MUST use the same values, otherwise the
# client would feed the network differently-scaled inputs.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# --------------------------------------------------------------------------
# CKKS homomorphic-encryption parameters (used by he_utils.py)
# --------------------------------------------------------------------------
# poly_modulus_degree (N):
#   * Ring dimension of the scheme. Must be a power of two.
#   * A ciphertext can pack N/2 real numbers ("slots") -> 4096 slots here,
#     far more than the 64 features we encrypt.
#   * Larger N = more security and more multiplicative depth, but slower.
CKKS_POLY_MODULUS_DEGREE = 8192

# coeff_mod_bit_sizes:
#   * The ciphertext modulus Q is a product of primes with these bit sizes.
#   * First and last primes (60 bits) are "special" primes that hold the
#     integer part of the result / are used for key switching.
#   * Each middle prime (40 bits) = ONE multiplication level. We need only
#     one level (encrypted vector x plaintext matrix) but keep two for headroom.
#   * Total = 200 bits, which is below the 218-bit limit allowed for
#     N = 8192 at 128-bit security (HomomorphicEncryption.org standard).
CKKS_COEFF_MOD_BIT_SIZES = [60, 40, 40, 60]

# global_scale (Delta):
#   * CKKS encodes a real number x as round(x * Delta).
#   * 2^40 matches the 40-bit middle primes, giving ~ 40 bits of precision
#     before the decimal point is lost -> errors around 1e-6 or smaller.
CKKS_GLOBAL_SCALE = 2 ** 40

# --------------------------------------------------------------------------
# Client / server networking
# --------------------------------------------------------------------------
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 5000
SERVER_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"

# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------
# CKKS is an APPROXIMATE scheme: decrypted results differ from the exact
# plaintext results by a tiny amount of noise. validate.py checks that the
# maximum absolute difference between the two stays below this tolerance.
TOLERANCE = 1e-3
