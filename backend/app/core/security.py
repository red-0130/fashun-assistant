import os
import uuid
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_ph = PasswordHasher()
_NONCE_LEN = 12
_TAG_LEN = 16
_BYOK_HKDF_INFO = b"fashun-byok-aes256gcm-v1"


def hash_password(password: str) -> str:
    return _ph.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return _ph.verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_access_token(user_id: uuid.UUID, secret_key: str, expire_minutes: int) -> str:
    now = datetime.now(UTC)
    payload = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=expire_minutes),
    }
    return jwt.encode(payload, secret_key, algorithm="HS256")


def decode_access_token(token: str, secret_key: str) -> uuid.UUID:
    try:
        payload = jwt.decode(
            token,
            secret_key,
            algorithms=["HS256"],
            options={"require": ["sub", "exp"]},
        )
        return uuid.UUID(payload["sub"])
    except (jwt.PyJWTError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid token") from exc


def _derive_aes_key(secret_key: str) -> bytes:
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=_BYOK_HKDF_INFO,
    )
    return hkdf.derive(secret_key.encode("utf-8"))


def encrypt_secret(plaintext: str, secret_key: str, user_id: uuid.UUID) -> bytes:
    if not plaintext:
        raise ValueError("Secret must not be empty")
    nonce = os.urandom(_NONCE_LEN)
    aesgcm = AESGCM(_derive_aes_key(secret_key))
    # Bind ciphertext to owner via AAD so rows cannot be swapped across users.
    ciphertext = aesgcm.encrypt(nonce, plaintext.encode("utf-8"), user_id.bytes)
    return nonce + ciphertext


def decrypt_secret(blob: bytes, secret_key: str, user_id: uuid.UUID) -> str:
    if len(blob) < _NONCE_LEN + 1 + _TAG_LEN:
        raise ValueError("Invalid encrypted secret")
    nonce, ciphertext = blob[:_NONCE_LEN], blob[_NONCE_LEN:]
    aesgcm = AESGCM(_derive_aes_key(secret_key))
    return aesgcm.decrypt(nonce, ciphertext, user_id.bytes).decode("utf-8")
