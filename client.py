"""
client.py
=========
The (trusted) CLIENT - the user who owns the private image.

End-to-end flow for one prediction
----------------------------------
    1. Load image             : MNIST test sample OR your own PNG/JPG
    2. Preprocess             : grayscale, 28x28, normalise (same as training)
    3. Extract features       : run the CNN's conv/pool/fc1 layers locally
                                -> 64 real numbers
    4. Encrypt                : CKKS-encrypt the 64 numbers into one ciphertext
    5. Send to server         : POST /predict with the ciphertext
    6. Server computes        : Enc(x) @ W + b  (it never sees x)
    7. Receive & decrypt      : 10 logits, using the SECRET key held only here
    8. argmax                 : predicted digit

The client creates the CKKS keys. Before any prediction it registers a
PUBLIC copy of its context with the server (POST /context). The secret key
never leaves this process.

Connections to other files
--------------------------
    config.py   -> MODEL_PATH, SERVER_URL, DATA_DIR, normalisation constants
    model.py    -> load_trained_model(), MnistCNN.extract_features()
    he_utils.py -> key generation, encryption, decryption, serialization
    server.py   -> the HTTP API this client talks to
    validate.py -> reuses EncryptedInferenceClient for networked validation

Run (server must already be running):
    python client.py                       # classify MNIST test image #0
    python client.py --index 7             # classify MNIST test image #7
    python client.py --image my_digit.png  # classify your own image
"""

import argparse
import os
import sys
import time

import numpy as np
import requests
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import datasets, transforms

import config
import he_utils
from model import load_trained_model

# Same preprocessing as train.py - MUST match, or the features will be wrong.
MNIST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((config.MNIST_MEAN,), (config.MNIST_STD,)),
])


class EncryptedInferenceClient:
    """Bundles the local model, the CKKS keys and the server connection."""

    def __init__(self, server_url: str = config.SERVER_URL,
                 model_path: str = config.MODEL_PATH):
        self.server_url = server_url.rstrip("/")

        # Local feature extractor (plaintext, runs on the client's machine).
        self.model = load_trained_model(model_path)

        # Fresh CKKS keys for this client (includes the SECRET key).
        print("Generating CKKS keys ...")
        self.context = he_utils.create_ckks_context()

        # Register the PUBLIC part of the context with the server once.
        self.session_id = self._register_context()

    # ------------------------------------------------------------------
    # Networking
    # ------------------------------------------------------------------
    def _register_context(self) -> str:
        public_ctx = he_utils.serialize_public_context(self.context)
        print(f"Sending public context to server ({len(public_ctx) / 1e6:.1f} MB, "
              f"no secret key) ...")
        resp = requests.post(f"{self.server_url}/context",
                             json={"context": he_utils.to_b64(public_ctx)},
                             timeout=120)
        resp.raise_for_status()
        session_id = resp.json()["session_id"]
        print(f"Registered session {session_id}")
        return session_id

    # ------------------------------------------------------------------
    # Local, plaintext steps
    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_features(self, image_tensor: torch.Tensor) -> np.ndarray:
        """(1, 28, 28) normalised tensor -> 64-dim NumPy feature vector."""
        features = self.model.extract_features(image_tensor.unsqueeze(0))  # add batch dim
        return features.squeeze(0).numpy()

    # ------------------------------------------------------------------
    # Full encrypted prediction
    # ------------------------------------------------------------------
    def predict_encrypted(self, image_tensor: torch.Tensor) -> dict:
        """
        Classify one image using encrypted inference.

        Returns a dict with the decrypted logits, predicted digit, the
        plaintext features (useful for validation) and timing info.
        """
        t0 = time.perf_counter()

        # Step 3: local feature extraction
        features = self.extract_features(image_tensor)

        # Step 4: encrypt
        enc_features = he_utils.encrypt_vector(self.context, features.tolist())
        ct_bytes = he_utils.serialize_ckks_vector(enc_features)

        # Step 5-6: send ciphertext, server computes encrypted dot products
        resp = requests.post(f"{self.server_url}/predict",
                             json={"session_id": self.session_id,
                                   "ciphertext": he_utils.to_b64(ct_bytes)},
                             timeout=120)
        resp.raise_for_status()
        body = resp.json()

        # Step 7: link returned bytes to OUR context (has secret key) and decrypt
        enc_logits = he_utils.deserialize_ckks_vector(
            self.context, he_utils.from_b64(body["ciphertext"]))
        logits = np.array(he_utils.decrypt_vector(enc_logits))

        # Step 8: predicted class = index of the largest logit
        return {
            "features": features,
            "logits": logits,
            "prediction": int(np.argmax(logits)),
            "ciphertext_kb": len(ct_bytes) / 1024,
            "server_time_ms": body["server_time_ms"],
            "total_time_ms": (time.perf_counter() - t0) * 1000,
        }

    @torch.no_grad()
    def predict_plaintext(self, image_tensor: torch.Tensor) -> np.ndarray:
        """Reference: full CNN in plaintext (what an unencrypted service would do)."""
        return self.model(image_tensor.unsqueeze(0)).squeeze(0).numpy()


# ----------------------------------------------------------------------
# Image loading helpers
# ----------------------------------------------------------------------
def load_mnist_test_image(index: int):
    """Return (normalised tensor, true label) for MNIST test image `index`."""
    test_set = datasets.MNIST(config.DATA_DIR, train=False, download=True,
                              transform=MNIST_TRANSFORM)
    return test_set[index]


def _open_image(path: str) -> Image.Image:
    """
    Open an image file with clear error messages.

    Common reasons Pillow fails ("cannot identify image file"):
        * an iPhone photo in HEIC format that was simply RENAMED to .png
          (renaming does not convert the file),
        * a WebP/AVIF image saved from a browser,
        * an empty or partially downloaded file.
    HEIC files are supported if the optional package `pillow-heif` is installed.
    """
    if not os.path.isfile(path):
        sys.exit(f"Error: file not found: {path}")
    if os.path.getsize(path) == 0:
        sys.exit(f"Error: {path} is empty (0 bytes). Re-save or re-download the image.")

    # Optional HEIC/HEIF support (iPhone photos). Silently skipped if missing.
    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass

    try:
        img = Image.open(path)
        img.load()  # force decoding now so errors surface here
        return img
    except UnidentifiedImageError:
        with open(path, "rb") as f:
            header = f.read(16)
        hint = ""
        if b"ftypheic" in header or b"ftypheix" in header or b"ftypmif1" in header:
            hint = ("It is actually a HEIC (iPhone) image. Either run "
                    "`pip install pillow-heif`, or convert it on macOS with:\n"
                    f"    sips -s format png \"{path}\" --out digit_converted.png")
        elif header.startswith(b"RIFF") and b"WEBP" in header:
            hint = "It is actually a WebP image. Re-save it as PNG (e.g. open in Preview -> Export -> PNG)."
        elif header.lstrip().startswith((b"<", b"{")):
            hint = "It looks like a text/HTML file, not an image (did a download save a web page?)."
        else:
            hint = "Re-save it as PNG/JPG (e.g. open in Preview -> File -> Export -> PNG)."
        sys.exit(f"Error: Pillow cannot read '{path}' as an image.\n{hint}")


def load_custom_image(path: str) -> torch.Tensor:
    """
    Load your own digit image and make it look like an MNIST sample.

    MNIST digits are: white on black, size-normalised to fit a 20x20 box,
    and centred in a 28x28 image. A raw photo/drawing usually is not, and a
    naive resize gives poor predictions, so we reproduce those steps:
        1. grayscale
        2. invert if background is bright (dark ink on white paper)
        3. remove faint background noise
        4. crop to the digit's bounding box
        5. scale so the longest side is 20 px (keep aspect ratio)
        6. paste into the centre of a black 28x28 canvas
        7. normalise with the training mean/std
    """
    img = ImageOps.exif_transpose(_open_image(path)).convert("L")    # 1 (+ fix phone rotation)

    arr = np.asarray(img, dtype=np.float32)
    if arr.mean() > 127:                                              # 2
        arr = 255.0 - arr
    arr[arr < 0.3 * arr.max()] = 0                                    # 3

    ys, xs = np.nonzero(arr)                                          # 4
    if len(xs) == 0:
        sys.exit("Error: no digit found in the image (it looks blank).")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    digit = Image.fromarray(arr.astype(np.uint8))                     # 5
    scale = 20.0 / max(digit.size)
    new_size = (max(1, round(digit.width * scale)), max(1, round(digit.height * scale)))
    digit = digit.resize(new_size, Image.LANCZOS)

    canvas = Image.new("L", (28, 28), 0)                              # 6
    canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
    return MNIST_TRANSFORM(canvas)                                    # 7


def main():
    parser = argparse.ArgumentParser(description="Privacy-preserving digit recognition client.")
    parser.add_argument("--index", type=int, default=0, help="MNIST test-set index to classify")
    parser.add_argument("--image", type=str, default=None, help="path to your own digit image")
    parser.add_argument("--server", type=str, default=config.SERVER_URL)
    args = parser.parse_args()

    # Load the image FIRST: if the file is bad we fail immediately,
    # before spending time on key generation and the 35 MB context upload.
    if args.image:
        image, label = load_custom_image(args.image), None
    else:
        image, label = load_mnist_test_image(args.index)

    client = EncryptedInferenceClient(server_url=args.server)

    result = client.predict_encrypted(image)
    plain_logits = client.predict_plaintext(image)

    print("\n================ RESULT ================")
    if label is not None:
        print(f"True label            : {label}")
    print(f"Encrypted prediction  : {result['prediction']}")
    print(f"Plaintext prediction  : {int(np.argmax(plain_logits))}")
    print(f"Decrypted logits      : {np.round(result['logits'], 4)}")
    print(f"Plaintext logits      : {np.round(plain_logits, 4)}")
    print(f"Max |difference|      : {np.max(np.abs(result['logits'] - plain_logits)):.2e}")
    print(f"Ciphertext size       : {result['ciphertext_kb']:.1f} KB")
    print(f"Server compute time   : {result['server_time_ms']:.1f} ms")
    print(f"End-to-end time       : {result['total_time_ms']:.1f} ms")


if __name__ == "__main__":
    main()