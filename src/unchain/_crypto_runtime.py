"""Offline build/packaged-consumer proof; never reads user credentials."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import sys


def crypto_runtime_proof() -> dict:
    import cryptography
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.backends.openssl.backend import backend
    from cryptography.hazmat.bindings import _rust
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    import unchain
    from unchain.runtime import runtime_protocol

    version = cryptography.__version__
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", version) or tuple(map(int, version.split("."))) < (51, 0, 0):
        raise RuntimeError("cryptography >=51.0.0 is required; legacy fallback is forbidden")

    # Public fixed data generated with cryptography 48.0.1. Covers the actual
    # AES-GCM primitive used by PuPu's persisted MCP credential envelopes.
    cipher = AESGCM(bytes(range(32)))
    nonce = bytes(range(12))
    aad = b"pupu.mcp-credentials.v2.test"
    plaintext = b"public legacy credential compatibility fixture"
    legacy = bytes.fromhex(
        "3777b477ac86e277e826f6e8c8c91b1fe6b2e25a84123e1018048ae86d0874db6"
        "379c295dbb832fe1ddc0b98fae26fb974378aa345b21d32f0356f95db75"
    )
    if cipher.decrypt(nonce, legacy, aad) != plaintext:
        raise RuntimeError("legacy AES-GCM compatibility failed")
    fresh_nonce = os.urandom(12)
    if cipher.decrypt(fresh_nonce, cipher.encrypt(fresh_nonce, plaintext, aad), aad) != plaintext:
        raise RuntimeError("AES-GCM round trip failed")
    try:
        cipher.decrypt(nonce, legacy, aad + b"tampered")
    except InvalidTag:
        pass
    else:
        raise RuntimeError("AES-GCM accepted changed authenticated context")

    native = Path(_rust.__file__).resolve()
    return {
        "schema": "unchain.crypto-runtime-proof.v1",
        "pid": os.getpid(),
        "executable": sys.executable,
        "frozen": bool(getattr(sys, "frozen", False)),
        "architecture": platform.machine(),
        "cryptography_version": version,
        "cryptography_origin": cryptography.__file__,
        "native_extension": str(native),
        "native_extension_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
        "openssl_version": backend.openssl_version_text(),
        "unchain_origin": unchain.__file__,
        "protocol_origin": runtime_protocol.__file__,
        "runtime_manifest": runtime_protocol.runtime_protocol_manifest(),
        "legacy_aes_gcm_decrypt": True,
        "aes_gcm_round_trip": True,
        "tampered_aad_rejected": True,
    }


def main() -> int:
    print(json.dumps(crypto_runtime_proof(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
