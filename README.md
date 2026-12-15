# Privacy-Preserving Digit Recognition

**Machine Learning · Cryptography** — CNN digit classifier on MNIST with **CKKS homomorphic encryption** (TenSEAL), so a server can classify your digit **without ever seeing the image, the features, or the answer**.

- Trained a **CNN-based digit classifier** on MNIST using **convolutional layers, pooling, and non-linear activations** (~98.8–99% test accuracy).
- Implemented client-side **CKKS encryption** and **encrypted dot-product computation** on the server using **TenSEAL**.
- Validated encrypted inference by comparing **decrypted predictions** with **plaintext results** — 100% prediction agreement, max logit error ≈ 5×10⁻⁶ (well within CKKS approximation error).

---

## Table of contents
1. [The idea in one picture](#1-the-idea-in-one-picture)
2. [Project structure](#2-project-structure)
3. [Setup & how to run](#3-setup--how-to-run)
4. [File-by-file explanation](#4-file-by-file-explanation)
5. [How the files connect](#5-how-the-files-connect)
6. [The cryptography, explained](#6-the-cryptography-explained)
7. [Results](#7-results)
8. [Limitations & extensions](#8-limitations--extensions)

---

## 1. The idea in one picture

```
            CLIENT (trusted, owns the image + SECRET key)                       SERVER (untrusted, owns fc2 weights)
 ┌──────────────────────────────────────────────────────────┐          ┌──────────────────────────────────────┐
 │ image 28x28                                              │          │                                      │
 │   │  conv1(16,5x5) → ReLU → maxpool 2x2                  │          │                                      │
 │   │  conv2(32,5x5) → ReLU → maxpool 2x2                  │          │                                      │
 │   │  flatten(1568) → fc1 → ReLU                          │          │                                      │
 │   ▼                                                      │          │                                      │
 │ x = 64 real numbers                                      │          │                                      │
 │   │  CKKS encrypt (public key)                           │  Enc(x)  │  Enc(y) = Enc(x) @ W + b             │
 │   └──────────────────────────────────────────────────────┼─────────►│  (10 encrypted dot products)         │
 │                                                          │  Enc(y)  │  W: 64x10, b: 10 (plaintext)         │
 │ y = decrypt(Enc(y))  (SECRET key)  ◄─────────────────────┼──────────┤                                      │
 │ digit = argmax(y)                                        │          │  never sees x, y, or the digit       │
 └──────────────────────────────────────────────────────────┘          └──────────────────────────────────────┘
```

**Why split the CNN this way?** CKKS can only do **additions and multiplications** (i.e. linear algebra). ReLU and max-pooling are non-linear, so they would need costly polynomial approximations under encryption. The final layer is a pure matrix-vector product — exactly what CKKS does well — so that is the part evaluated on encrypted data.

---

## 2. Project structure

```
privacy-preserving-digit-recognition/
├── config.py          # all settings: paths, CKKS params, training params, server address
├── model.py           # the CNN (split into client feature-extractor + server classifier)
├── train.py           # STEP 1: train on MNIST, save weights for client & server
├── he_utils.py        # CKKS helpers: keys, encrypt/decrypt, (de)serialization
├── server.py          # STEP 2a: Flask server doing encrypted dot products
├── client.py          # STEP 2b: encrypts features, calls server, decrypts result
├── validate.py        # STEP 3: compares encrypted vs plaintext on many images
├── requirements.txt
├── data/              # (created) MNIST download cache
└── artifacts/         # (created) trained weights + validation report
    ├── mnist_cnn.pth           # full CNN weights        → used by client.py / validate.py
    ├── server_weights.npz      # only fc2 (W^T, b)       → used by server.py
    └── validation_report.json  # output of validate.py
```

---

## 3. Setup & how to run

```bash
# 0) Environment (Python 3.9+; TenSEAL ships wheels for Linux, macOS, Windows)
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 1) Train the CNN (downloads MNIST automatically into ./data)
python train.py                     # default 3 epochs, ~2-4 min on CPU

# 2) Quick correctness check — no server needed (client & server in one process)
python validate.py -n 200

# 3) Real client/server over HTTP
python server.py                    # terminal 1: starts http://127.0.0.1:5000
python client.py --index 7          # terminal 2: classify MNIST test image #7
python client.py --image digit.png  # ... or your own image
python validate.py --mode http -n 50
```

The order matters: `train.py` must run first because both `server.py` and `client.py` load the files it writes into `artifacts/`.

---

## 4. File-by-file explanation

### `config.py` — single source of truth
No logic, only constants. Every other file imports from it, so changing something (e.g. the port or the CKKS scale) happens in one place.

| Setting | Value | Used by | Meaning |
|---|---|---|---|
| `MODEL_PATH` | `artifacts/mnist_cnn.pth` | train, client, validate | full CNN weights |
| `SERVER_WEIGHTS_PATH` | `artifacts/server_weights.npz` | train, server | only the last layer |
| `MNIST_MEAN/STD` | 0.1307 / 0.3081 | train, client | normalisation — must be identical at train & inference |
| `CKKS_POLY_MODULUS_DEGREE` | 8192 | he_utils | ring size; 4096 slots per ciphertext |
| `CKKS_COEFF_MOD_BIT_SIZES` | [60, 40, 40, 60] | he_utils | modulus chain; each 40 = one multiplication level |
| `CKKS_GLOBAL_SCALE` | 2⁴⁰ | he_utils | precision of encoded reals |
| `SERVER_URL` | `http://127.0.0.1:5000` | server, client | where the API lives |
| `TOLERANCE` | 1e-3 | validate | max allowed encrypted-vs-plaintext error |

### `model.py` — the split CNN
Class `MnistCNN` with three methods:

| Method | Runs on | What it does |
|---|---|---|
| `extract_features(x)` | **client** | conv1→ReLU→pool → conv2→ReLU→pool → flatten → fc1→ReLU → **64-dim vector** |
| `classify(features)` | **server** (encrypted version in `server.py`) | `fc2`: 64 → 10 logits, `y = xWᵀ + b` |
| `forward(x)` | training | `classify(extract_features(x))` |

Shape walk-through: `1×28×28 → 16×28×28 → 16×14×14 → 32×14×14 → 32×7×7 → 1568 → 64 → 10`.

Helper `load_trained_model(path)` builds the model, loads weights and calls `.eval()` (turns dropout off so outputs are deterministic) — used by `client.py` and `validate.py`.

### `train.py` — STEP 1
1. `get_data_loaders()` — downloads MNIST, applies `ToTensor` + `Normalize`.
2. `train_one_epoch()` — classic loop: zero grads → forward → cross-entropy → backward → Adam step.
3. `evaluate()` — test accuracy using `argmax` of logits.
4. Saves `mnist_cnn.pth` (whole model) **and** calls `export_server_weights()`, which stores **only `fc2`** as NumPy, **transposed** to shape `(64, 10)`.
   *Why transpose?* PyTorch stores `nn.Linear` weights as `(out, in)` and computes `x @ Wᵀ`. TenSEAL's `enc_x.matmul(M)` computes `x @ M`, so we hand the server `M = Wᵀ` directly.

### `he_utils.py` — the cryptographic glue
Shared by client and server so both serialize data the same way.

| Function | Side | Purpose |
|---|---|---|
| `create_ckks_context()` | client | creates CKKS context with **secret, public, Galois and relin keys** |
| `serialize_public_context(ctx)` | client | bytes of the context **with `save_secret_key=False`** |
| `deserialize_context(bytes)` | server | rebuild the public context |
| `encrypt_vector(ctx, list)` | client | 64 floats → **one** ciphertext (packed into slots) |
| `decrypt_vector(enc)` | client | ciphertext → floats (needs secret key) |
| `serialize_ckks_vector / deserialize_ckks_vector` | both | ciphertext ↔ bytes; deserializing links it to a context |
| `to_b64 / from_b64` | both | bytes ↔ text, so binary data fits in JSON |

### `server.py` — STEP 2a, the untrusted server
- **`EncryptedLinearLayer`** — loads `server_weights.npz`; `forward(enc_x)` returns `enc_x.matmul(W) + b`. This is the **encrypted dot-product computation**: slot *j* of the result holds `Σᵢ xᵢ·W[i][j] + bⱼ`. It's kept independent of Flask so `validate.py` can import it.
- **`create_app()`** — Flask app with three endpoints:

| Endpoint | Request JSON | Response JSON |
|---|---|---|
| `GET /health` | – | `{status, feature_dim, num_classes}` |
| `POST /context` | `{context: b64}` | `{session_id}` — rejects contexts containing a secret key |
| `POST /predict` | `{session_id, ciphertext: b64}` | `{ciphertext: b64, server_time_ms}` |

The context is registered **once per client** because it's large (~35 MB, mostly Galois keys); each prediction then only sends a ~320 KB ciphertext.

### `client.py` — STEP 2b, the trusted client
- **`EncryptedInferenceClient`**
  - `__init__`: loads the CNN, generates keys, registers the public context (`POST /context`).
  - `extract_features(img)`: local plaintext CNN → 64 numbers.
  - `predict_encrypted(img)`: features → encrypt → `POST /predict` → deserialize with the **secret** context → decrypt → `argmax`.
  - `predict_plaintext(img)`: full CNN in plaintext, for comparison.
- `load_mnist_test_image(i)` / `load_custom_image(path)` — the custom loader converts to grayscale 28×28 and inverts dark-on-white images to match MNIST's white-on-black style.

### `validate.py` — STEP 3, correctness proof
Runs N test images through both paths and reports prediction agreement, accuracy of each path, max/mean absolute logit error, whether all errors are below `TOLERANCE`, and average server time. Saves `artifacts/validation_report.json`.
- `--mode local`: no network. The "server" half is built **only from serialized bytes** (public context + ciphertexts), and it `assert`s the server context has no secret key — so the protocol is faithfully simulated.
- `--mode http`: reuses `EncryptedInferenceClient` against a running `server.py`.

---

## 5. How the files connect

### Import graph
```
                config.py  ◄───────────── imported by everyone
                    ▲
     ┌──────────────┼───────────────┬─────────────────┐
  model.py      he_utils.py      (constants)          │
     ▲   ▲        ▲     ▲                             │
     │   │        │     │                             │
  train.py  client.py ──┘   server.py ────────────────┘
              ▲  ▲            ▲  (uses he_utils too)
              │  └────────────┼─────────┐
              └─────── validate.py ─────┘
                (imports client.MNIST_TRANSFORM, EncryptedInferenceClient,
                 server.EncryptedLinearLayer, model.load_trained_model)
```

### Data / file flow
```
train.py ──writes──► artifacts/mnist_cnn.pth ──read by──► client.py, validate.py
         └─writes──► artifacts/server_weights.npz ──read by──► server.py (EncryptedLinearLayer)

client.py ──HTTP POST /context (public ctx)──► server.py   (once)
client.py ──HTTP POST /predict (Enc(x))─────► server.py
client.py ◄─────────────── Enc(logits) ────── server.py

validate.py ──writes──► artifacts/validation_report.json
```

### One prediction, step by step (with the function responsible)
| # | Step | Where |
|---|---|---|
| 1 | Load & normalise image | `client.load_mnist_test_image` / `load_custom_image` |
| 2 | CNN feature extraction → 64 floats | `model.MnistCNN.extract_features` |
| 3 | Encrypt | `he_utils.encrypt_vector` |
| 4 | Serialize + base64 + POST | `he_utils.serialize_ckks_vector`, `to_b64`, `requests.post` |
| 5 | Deserialize with **public** context | `server.predict` → `he_utils.deserialize_ckks_vector` |
| 6 | **Encrypted dot products** `Enc(x)@W + b` | `server.EncryptedLinearLayer.forward` |
| 7 | Serialize result, respond | `server.predict` |
| 8 | Deserialize with **secret** context, decrypt | `he_utils.deserialize_ckks_vector`, `decrypt_vector` |
| 9 | `argmax` → digit | `client.predict_encrypted` |

---

## 6. The cryptography, explained

**CKKS** (Cheon–Kim–Kim–Song, 2017) is a homomorphic encryption scheme for **approximate arithmetic on real numbers**:

```
Enc(a) + Enc(b) = Enc(a + b)        Enc(a) · p = Enc(a · p)   (p plaintext)
```

- **Encoding:** a real number *x* is scaled to `round(x · Δ)` with `Δ = 2⁴⁰`, then encoded into a polynomial. Rounding + encryption noise is why results are *approximate*.
- **Packing (SIMD):** one ciphertext has `N/2 = 4096` slots, so our whole 64-dim feature vector is a single ciphertext.
- **Levels:** every multiplication consumes one prime from the modulus chain `[60, 40, 40, 60]`. We do just **one** multiplication (ciphertext × plaintext matrix), so we have spare depth.
- **Matrix-vector product:** `matmul` uses the diagonal method — multiply by plaintext diagonals and sum **rotated** copies of the ciphertext. Rotations need **Galois keys**, which is why the client generates and sends them.
- **Security:** `N = 8192` with a 200-bit modulus (≤ 218-bit limit) gives ~128-bit security per the HomomorphicEncryption.org standard.
- **Who holds what:**

| Key | Client | Server |
|---|---|---|
| Secret key (decrypt) | ✅ | ❌ never sent |
| Public key (encrypt) | ✅ | ✅ |
| Galois keys (rotate) | ✅ | ✅ |
| Relinearization keys | ✅ | ✅ |

---

## 7. Results

Measured on CPU, 2 training epochs:

| Metric | Value |
|---|---|
| Plaintext test accuracy (10k images) | 98.83% |
| Encrypted vs plaintext prediction agreement | **100%** (200/200 local, 30/30 HTTP) |
| Encrypted accuracy (first 200 test images) | 99.5% (same as plaintext) |
| Max absolute logit error | ~4.8 × 10⁻⁶ |
| Mean absolute logit error | ~7 × 10⁻⁷ |
| Server time per encrypted prediction | ~280 ms |
| Ciphertext size (per request) | ~324 KB |
| Public context size (once per session) | ~35 MB |

Example `client.py --index 7` output:
```
True label            : 9
Encrypted prediction  : 9
Plaintext prediction  : 9
Max |difference|      : 1.55e-06
Server compute time   : 362.7 ms
```

---

## 8. Limitations & extensions

- **The client runs most of the CNN.** Only the last layer is encrypted. That protects the *input* and *output*, but the server shares part of its model with the client. A fully-encrypted variant would replace ReLU with `x²` (a polynomial activation) and run conv layers under encryption too, needing deeper modulus chains (e.g. `[60, 40, 40, 40, 40, 60]`) and much more compute.
- **Features may leak some information** if a client ever sent them in plaintext — here they're always encrypted, so the server sees only ciphertexts.
- **Sessions are in-memory**; restarting the server loses them. A production system would add expiry and authentication.
- **Possible extensions:** encrypt a batch of images per ciphertext, add a two-layer encrypted head with square activation, use `CKKSTensor`, or containerize client/server separately.

## References
- Cheon, Kim, Kim, Song — *Homomorphic Encryption for Arithmetic of Approximate Numbers* (ASIACRYPT 2017)
- TenSEAL — https://github.com/OpenMined/TenSEAL
- Microsoft SEAL — https://github.com/microsoft/SEAL
- MNIST — LeCun, Cortes, Burges
