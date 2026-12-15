"""
server.py
=========
The (untrusted) inference SERVER.

Role in the system
------------------
The server owns the final classification layer (fc2) of the CNN and offers
"prediction as a service". It receives ENCRYPTED feature vectors, computes
the encrypted logits

        Enc(logits) = Enc(x) @ W + b          (10 encrypted dot products)

and sends the encrypted result back. It never sees:
    * the user's image,
    * the feature vector x,
    * the predicted logits or the predicted digit.
because it never has the secret key.

HTTP API (Flask)
----------------
GET  /health
        -> {"status": "ok", "feature_dim": 64, "num_classes": 10}

POST /context
        body : {"context": <base64 public TenSEAL context>}
        -> {"session_id": "<uuid>"}
        The client registers its public context ONCE (it is large because it
        contains the Galois keys, so we do not want to resend it with every
        prediction). The server stores it in memory under a session id.

POST /predict
        body : {"session_id": "<uuid>", "ciphertext": <base64 CKKS vector>}
        -> {"ciphertext": <base64 CKKS vector of 10 encrypted logits>,
            "server_time_ms": <float>}

Connections to other files
--------------------------
    config.py   -> SERVER_WEIGHTS_PATH, SERVER_HOST, SERVER_PORT
    he_utils.py -> (de)serializing contexts and ciphertexts
    train.py    -> produces artifacts/server_weights.npz that we load here
    client.py   -> the program that calls this API
    validate.py -> imports EncryptedLinearLayer directly (no HTTP) for fast tests

Run:
    python server.py
"""

import time
import uuid

import numpy as np
from flask import Flask, jsonify, request

import config
import he_utils


# ==========================================================================
# Core homomorphic computation (independent of Flask, so it can be reused)
# ==========================================================================
class EncryptedLinearLayer:
    """
    Evaluates a fully-connected layer y = x @ W + b on a CKKS-encrypted x.

    W has shape (in_features, out_features) = (64, 10) and b has shape (10,).
    Both are PLAINTEXT on the server - they are the server's own model
    parameters. Only x (the client's data) is encrypted.
    """

    def __init__(self, weights_path: str = config.SERVER_WEIGHTS_PATH):
        data = np.load(weights_path)
        # TenSEAL expects plain Python lists, not NumPy arrays.
        self.weight = data["weight"].tolist()   # (64, 10) list of lists
        self.bias = data["bias"].tolist()       # (10,)   list
        self.in_features = len(self.weight)
        self.out_features = len(self.bias)

    def forward(self, enc_x):
        """
        Homomorphic forward pass.

        enc_x.matmul(W):
            Computes the vector-matrix product x @ W. Internally TenSEAL
            uses the "diagonal method": it multiplies the ciphertext by
            plaintext diagonals of W and adds ROTATED copies of the
            ciphertext (rotations use the Galois keys). The result is one
            ciphertext holding 10 slots: slot j = sum_i x_i * W[i][j],
            i.e. the j-th encrypted DOT PRODUCT.

            Cost: 1 multiplicative level (ciphertext x plaintext).

        + self.bias:
            Adding a plaintext vector to a ciphertext is cheap and consumes
            no multiplicative level.
        """
        enc_logits = enc_x.matmul(self.weight)
        enc_logits = enc_logits + self.bias
        return enc_logits


# ==========================================================================
# Flask application
# ==========================================================================
def create_app(weights_path: str = config.SERVER_WEIGHTS_PATH) -> Flask:
    """
    Application factory. Building the app inside a function (instead of at
    import time) lets tests create an app with different weights.
    """
    app = Flask(__name__)
    layer = EncryptedLinearLayer(weights_path)

    # In-memory session store: session_id -> public TenSEAL context.
    # (A production system would use a database / cache with expiry.)
    sessions = {}

    @app.get("/health")
    def health():
        return jsonify(status="ok",
                       feature_dim=layer.in_features,
                       num_classes=layer.out_features)

    @app.post("/context")
    def register_context():
        payload = request.get_json(force=True)
        ctx_bytes = he_utils.from_b64(payload["context"])
        context = he_utils.deserialize_context(ctx_bytes)

        # Sanity check: a well-behaved client never sends its secret key.
        # If it did, refuse - the server must not be able to decrypt.
        if context.has_secret_key():
            return jsonify(error="Context contains a secret key; refusing it."), 400

        session_id = str(uuid.uuid4())
        sessions[session_id] = context
        app.logger.info("Registered context %s (%.1f MB)",
                        session_id, len(ctx_bytes) / 1e6)
        return jsonify(session_id=session_id)

    @app.post("/predict")
    def predict():
        payload = request.get_json(force=True)
        session_id = payload.get("session_id")
        if session_id not in sessions:
            return jsonify(error="Unknown session_id. POST /context first."), 400
        context = sessions[session_id]

        start = time.perf_counter()

        # 1. bytes -> encrypted vector, linked to the client's PUBLIC context
        enc_x = he_utils.deserialize_ckks_vector(
            context, he_utils.from_b64(payload["ciphertext"]))

        # 2. encrypted dot products: Enc(x) @ W + b
        enc_logits = layer.forward(enc_x)

        # 3. encrypted result -> bytes -> base64
        result_b64 = he_utils.to_b64(he_utils.serialize_ckks_vector(enc_logits))

        elapsed_ms = (time.perf_counter() - start) * 1000
        return jsonify(ciphertext=result_b64, server_time_ms=elapsed_ms)

    return app


if __name__ == "__main__":
    app = create_app()
    print(f"Encrypted inference server listening on {config.SERVER_URL}")
    # threaded=False: TenSEAL objects are not guaranteed thread-safe, and a
    # single-threaded dev server is enough for this demo.
    app.run(host=config.SERVER_HOST, port=config.SERVER_PORT, threaded=False)
