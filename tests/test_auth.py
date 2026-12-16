"""Verify RSA-PSS signing matches Kalshi's documented format.

We can't hit the real API in unit tests (and shouldn't), but we can:
    1. Generate a fresh RSA keypair in memory.
    2. Sign a known message with our signer.
    3. Verify the signature with the matching public key + same PSS params.
This proves the signing math is correct end-to-end.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

from src.kalshi_client.auth import KalshiSigner


@pytest.fixture
def keypair(tmp_path: Path) -> tuple[Path, rsa.RSAPublicKey]:
    """Write a fresh RSA-2048 private key to disk and return its path + public key."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    p = tmp_path / "key.pem"
    p.write_bytes(pem)
    return p, key.public_key()


def test_signer_produces_verifiable_signature(keypair: tuple[Path, rsa.RSAPublicKey]) -> None:
    key_path, public_key = keypair
    signer = KalshiSigner(key_path)

    ts = 1_715_000_000_000
    method = "GET"
    path = "/trade-api/v2/portfolio/balance"

    sig_b64 = signer.sign(ts, method, path)

    import base64
    sig = base64.b64decode(sig_b64)
    msg = f"{ts}{method}{path}".encode("utf-8")

    # Should NOT raise
    public_key.verify(
        sig,
        msg,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=hashes.SHA256.digest_size,
        ),
        hashes.SHA256(),
    )


def test_signer_method_is_uppercased(keypair: tuple[Path, rsa.RSAPublicKey]) -> None:
    """Lowercase 'get' must be signed as if it were 'GET'.

    Note: RSA-PSS signatures are non-deterministic (random salt each time), so we
    can't byte-compare two signatures of the same message. Instead we verify that
    a signature produced for 'get' verifies against the message built with 'GET'.
    """
    import base64

    key_path, public_key = keypair
    signer = KalshiSigner(key_path)

    sig_lower = base64.b64decode(signer.sign(1, "get", "/x"))
    msg_upper = b"1GET/x"

    # Should NOT raise: the lowercase-input signature verifies against uppercase msg
    public_key.verify(
        sig_lower,
        msg_upper,
        padding.PSS(
            mgf=padding.MGF1(hashes.SHA256()),
            salt_length=hashes.SHA256.digest_size,
        ),
        hashes.SHA256(),
    )


def test_headers_returns_three_keys(keypair: tuple[Path, rsa.RSAPublicKey]) -> None:
    key_path, _ = keypair
    signer = KalshiSigner(key_path)
    headers = signer.headers("api-key-uuid", "POST", "/trade-api/v2/portfolio/orders")
    assert set(headers) == {
        "KALSHI-ACCESS-KEY",
        "KALSHI-ACCESS-TIMESTAMP",
        "KALSHI-ACCESS-SIGNATURE",
    }
    assert headers["KALSHI-ACCESS-KEY"] == "api-key-uuid"
    assert headers["KALSHI-ACCESS-TIMESTAMP"].isdigit()
    assert len(headers["KALSHI-ACCESS-SIGNATURE"]) > 100  # base64 of 256 bytes
