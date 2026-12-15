"""
he_utils.py
===========
Homomorphic-Encryption (HE) utilities shared by the client and the server.

This module is the "glue" between the two sides: it defines
    * how the CKKS context (keys + parameters) is created,
    * how contexts and ciphertexts are turned into bytes / text so they
      can travel over HTTP as JSON,
    * how those bytes are turned back into TenSEAL objects.

A 2-minute CKKS primer
----------------------
CKKS (Cheon-Kim-Kim-Song, 2017) is a homomorphic encryption scheme for
APPROXIMATE arithmetic on real numbers:

    Enc(a) + Enc(b)   = Enc(a + b)
    Enc(a) * b        = Enc(a * b)      (b can be plaintext or encrypted)

So a server holding only Enc(x) can compute Enc(W x + b) without ever
learning x. The result is approximate: decrypt(Enc(W x + b)) = W x + b + e
where e is tiny noise (~1e-6 with our parameters).

Key material in a TenSEAL context:
    secret key      -> decrypts. NEVER leaves the client.
    public key      -> encrypts.
    relin keys      -> needed after ciphertext x ciphertext multiplication.
    galois keys     -> needed for slot ROTATIONS, which TenSEAL uses
                       internally to compute vector-matrix products (matmul).

The client creates the full context, then sends the server a copy with the
secret key REMOVED ("public context"). The server can compute on
ciphertexts but cannot decrypt them.

Used by:
    client.py   -> create_ckks_context, serialize_public_context,
                   encrypt_vector, serialize/deserialize ciphertexts, decrypt
    server.py   -> deserialize_context, deserialize_ckks_vector,
                   serialize_ckks_vector
    validate.py -> everything (it runs client + server logic in one process)
"""

import base64
from typing import List

import tenseal as ts

import config


# --------------------------------------------------------------------------
# Context creation (CLIENT ONLY)
# --------------------------------------------------------------------------
def create_ckks_context() -> ts.Context:
    """
    Create a fresh CKKS context holding ALL keys, including the secret key.

    Only the client calls this. The returned context can encrypt AND decrypt.
    """
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=config.CKKS_POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes=config.CKKS_COEFF_MOD_BIT_SIZES,
    )
    # Scale used when encoding real numbers into polynomials.
    context.global_scale = config.CKKS_GLOBAL_SCALE

    # Galois keys allow rotating the slots of a ciphertext. TenSEAL's
    # CKKSVector.matmul() is implemented with rotations, so the server
    # cannot compute the encrypted dot products without these.
    context.generate_galois_keys()

    # Relinearization keys keep ciphertext size constant after
    # ciphertext-ciphertext multiplications. We only do
    # ciphertext x plaintext here, but generating them is cheap and makes
    # the context ready for deeper models later.
    context.generate_relin_keys()
    return context


# --------------------------------------------------------------------------
# Context (de)serialization
# --------------------------------------------------------------------------
def serialize_public_context(context: ts.Context) -> bytes:
    """
    Serialize the context WITHOUT the secret key.

    This is what the client sends to the server. With it the server can:
        - interpret the ciphertexts it receives,
        - perform additions / multiplications / rotations on them,
    but it can NOT decrypt anything.
    """
    return context.serialize(
        save_public_key=True,
        save_secret_key=False,   # <-- the crucial privacy guarantee
        save_galois_keys=True,
        save_relin_keys=True,
    )


def deserialize_context(data: bytes) -> ts.Context:
    """Rebuild a TenSEAL context from bytes (used by the server)."""
    return ts.context_from(data)


# --------------------------------------------------------------------------
# Encryption / decryption of vectors
# --------------------------------------------------------------------------
def encrypt_vector(context: ts.Context, values: List[float]) -> ts.CKKSVector:
    """
    Encrypt a list of floats into ONE CKKS ciphertext.

    CKKS packs up to N/2 = 4096 numbers into the "slots" of a single
    ciphertext, so our 64-dim feature vector fits in one ciphertext.
    """
    return ts.ckks_vector(context, list(values))


def decrypt_vector(enc_vector: ts.CKKSVector) -> List[float]:
    """
    Decrypt a CKKS vector. Requires that the vector is linked to a context
    containing the SECRET key, so only the client can call this successfully.
    """
    return enc_vector.decrypt()


# --------------------------------------------------------------------------
# Ciphertext (de)serialization
# --------------------------------------------------------------------------
def serialize_ckks_vector(enc_vector: ts.CKKSVector) -> bytes:
    """Ciphertext -> raw bytes (no keys are included)."""
    return enc_vector.serialize()


def deserialize_ckks_vector(context: ts.Context, data: bytes) -> ts.CKKSVector:
    """
    Raw bytes -> ciphertext, linked to `context`.

    The ciphertext bytes contain only the encrypted polynomials; they must
    be attached to a context so TenSEAL knows the parameters and keys.
        * On the server we link it to the PUBLIC context  -> can compute.
        * On the client we link it to the SECRET context  -> can decrypt.
    """
    return ts.ckks_vector_from(context, data)


# --------------------------------------------------------------------------
# Transport encoding (bytes <-> JSON-safe text)
# --------------------------------------------------------------------------
def to_b64(data: bytes) -> str:
    """Binary -> base64 text, so it can be embedded in a JSON body."""
    return base64.b64encode(data).decode("ascii")


def from_b64(text: str) -> bytes:
    """Base64 text -> binary (inverse of to_b64)."""
    return base64.b64decode(text.encode("ascii"))
