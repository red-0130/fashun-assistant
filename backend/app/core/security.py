import asyncio
import ipaddress
import os
import socket
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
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


_NAT64_NETS = (
    ipaddress.ip_network("64:ff9b::/96"),
    ipaddress.ip_network("64:ff9b:1::/48"),
)
_ALLOWED_PORTS = {None, 80, 443}


class SSRFError(ValueError):
    """Raised when a URL scheme, port, credentials, or resolved IP is disallowed."""


def is_public_unicast_ip(raw_ip: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv6Address) and any(ip in net for net in _NAT64_NETS):
        return False
    return (
        ip.is_global
        and not ip.is_multicast
        and not ip.is_loopback
        and not ip.is_private
        and not ip.is_link_local
        and not ip.is_reserved
        and not ip.is_unspecified
    )


async def resolve_pinned_url_target(
    raw_url: str,
    resolver: Callable[..., Any] = socket.getaddrinfo,
) -> tuple[httpx.URL, str, str]:
    """Validate URL & all DNS answers; return (parsed_url, pinned_ip, host_header)."""
    try:
        url = httpx.URL(raw_url)
    except httpx.InvalidURL as exc:
        raise SSRFError("Invalid URL") from exc
    if url.scheme not in {"http", "https"}:
        raise SSRFError("Only http and https URLs are allowed")
    if url.username or url.password:
        raise SSRFError("Credentials in URL are not allowed")
    if url.port not in _ALLOWED_PORTS or not url.host:
        raise SSRFError("Disallowed host or port")

    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        infos = await asyncio.to_thread(resolver, url.host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise SSRFError("Failed to resolve host") from exc
    ips = [info[4][0] for info in infos if info and info[4]]
    if not ips or not all(is_public_unicast_ip(ip) for ip in ips):
        raise SSRFError("Destination IP is not globally routable unicast")

    host = f"[{url.host}]" if ":" in url.host else url.host
    host_hdr = host if url.port is None else f"{host}:{url.port}"
    return url, ips[0], host_hdr
