"""
validate.py
===========
STEP 3 of the pipeline: prove that encrypted inference is CORRECT.

For each of N MNIST test images we compute the logits TWO ways:

    plaintext : model(image)                         (exact, float32)
    encrypted : decrypt( server( encrypt(features) ) )  (CKKS, approximate)

and then report:
    * prediction agreement   - % of images where argmax is identical
    * accuracy of each path  - vs. the true labels
    * max / mean |error|     - absolute logit difference (CKKS noise)
    * within tolerance       - whether every error < config.TOLERANCE

Two modes
---------
--mode local (default)
    Client and server logic run in ONE process, no network. Still faithful
    to the protocol: the server side only receives the serialized PUBLIC
    context and serialized ciphertexts, exactly as over HTTP.
    Fast and needs no running server.

--mode http
    Uses the real client (client.py) talking to the real server
    (server.py) over HTTP. Start `python server.py` first.

Connections to other files
--------------------------
    config.py   -> paths, TOLERANCE
    model.py    -> load_trained_model (plaintext reference)
    he_utils.py -> encryption / serialization
    server.py   -> EncryptedLinearLayer (local mode)
    client.py   -> EncryptedInferenceClient, MNIST_TRANSFORM (http mode)

Run:
    python validate.py                  # 200 images, local mode
    python validate.py -n 1000
    python validate.py --mode http      # needs server.py running
"""

import argparse
import json
import os
import time

import numpy as np
import torch
from torchvision import datasets

import config
import he_utils
from client import MNIST_TRANSFORM, EncryptedInferenceClient
from model import load_trained_model
from server import EncryptedLinearLayer


def run_local(model, dataset, n):
    """
    Simulate client and server inside one process.

    The "server" objects (public_ctx, layer) are built ONLY from bytes the
    client would send, so the server side truly has no secret key.
    """
    # ---- client: keys ----
    secret_ctx = he_utils.create_ckks_context()

    # ---- server: receives the public context ----
    public_ctx = he_utils.deserialize_context(
        he_utils.serialize_public_context(secret_ctx))
    assert not public_ctx.has_secret_key(), "server must not hold the secret key"
    layer = EncryptedLinearLayer()

    enc_logits_all, plain_logits_all, labels, server_ms = [], [], [], []
    for i in range(n):
        image, label = dataset[i]
        with torch.no_grad():
            x = image.unsqueeze(0)
            features = model.extract_features(x).squeeze(0).numpy()
            plain_logits = model(x).squeeze(0).numpy()

        # client: encrypt + serialize
        ct = he_utils.serialize_ckks_vector(
            he_utils.encrypt_vector(secret_ctx, features.tolist()))

        # server: deserialize with PUBLIC context, compute, serialize
        t0 = time.perf_counter()
        enc_x = he_utils.deserialize_ckks_vector(public_ctx, ct)
        result_ct = he_utils.serialize_ckks_vector(layer.forward(enc_x))
        server_ms.append((time.perf_counter() - t0) * 1000)

        # client: deserialize with SECRET context, decrypt
        enc_logits = he_utils.decrypt_vector(
            he_utils.deserialize_ckks_vector(secret_ctx, result_ct))

        enc_logits_all.append(enc_logits)
        plain_logits_all.append(plain_logits)
        labels.append(label)
        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{n}")

    return np.array(enc_logits_all), np.array(plain_logits_all), np.array(labels), server_ms


def run_http(dataset, n, server_url):
    """Use the real HTTP client against a running server.py."""
    client = EncryptedInferenceClient(server_url=server_url)
    enc_logits_all, plain_logits_all, labels, server_ms = [], [], [], []
    for i in range(n):
        image, label = dataset[i]
        result = client.predict_encrypted(image)
        enc_logits_all.append(result["logits"])
        plain_logits_all.append(client.predict_plaintext(image))
        labels.append(label)
        server_ms.append(result["server_time_ms"])
        if (i + 1) % 50 == 0:
            print(f"  processed {i + 1}/{n}")
    return np.array(enc_logits_all), np.array(plain_logits_all), np.array(labels), server_ms


def main():
    parser = argparse.ArgumentParser(description="Validate encrypted vs plaintext inference.")
    parser.add_argument("-n", "--num-samples", type=int, default=200)
    parser.add_argument("--mode", choices=["local", "http"], default="local")
    parser.add_argument("--server", type=str, default=config.SERVER_URL)
    args = parser.parse_args()

    dataset = datasets.MNIST(config.DATA_DIR, train=False, download=True,
                             transform=MNIST_TRANSFORM)
    n = min(args.num_samples, len(dataset))
    print(f"Validating {n} MNIST test images in '{args.mode}' mode ...")

    if args.mode == "local":
        model = load_trained_model(config.MODEL_PATH)
        enc, plain, labels, server_ms = run_local(model, dataset, n)
    else:
        enc, plain, labels, server_ms = run_http(dataset, n, args.server)

    # ---------------- Metrics ----------------
    enc_pred = enc.argmax(axis=1)
    plain_pred = plain.argmax(axis=1)
    abs_err = np.abs(enc - plain)          # shape (n, 10)

    report = {
        "mode": args.mode,
        "num_samples": int(n),
        "prediction_agreement_pct": float(100 * np.mean(enc_pred == plain_pred)),
        "encrypted_accuracy_pct": float(100 * np.mean(enc_pred == labels)),
        "plaintext_accuracy_pct": float(100 * np.mean(plain_pred == labels)),
        "max_abs_error": float(abs_err.max()),
        "mean_abs_error": float(abs_err.mean()),
        "tolerance": config.TOLERANCE,
        "all_within_tolerance": bool(abs_err.max() < config.TOLERANCE),
        "avg_server_time_ms": float(np.mean(server_ms)),
    }

    print("\n=========== VALIDATION REPORT ===========")
    for key, value in report.items():
        print(f"{key:28s}: {value}")

    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
    out_path = os.path.join(config.ARTIFACTS_DIR, "validation_report.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report -> {out_path}")

    if report["all_within_tolerance"] and report["prediction_agreement_pct"] == 100.0:
        print("PASS: encrypted inference matches plaintext within CKKS approximation error.")
    else:
        print("WARNING: some results fall outside tolerance - check CKKS parameters.")


if __name__ == "__main__":
    main()
