import json
import socket
from io import BytesIO

import httpx
import pytest
from PIL import Image

from app.core.security import SSRFError, is_public_unicast_ip, resolve_pinned_url_target
from app.vision.ingest import IngestError, fetch_image_from_url


def _fake_resolver(mapping: dict[str, list[str]]):
    def _resolve(host: str, port: int, type: int = socket.SOCK_STREAM):
        ips = mapping.get(host, [host])
        return [
            (socket.AF_INET6 if ":" in ip else socket.AF_INET, type, 0, "", (ip, port))
            for ip in ips
        ]

    return _resolve


def _tiny_webp() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (8, 8), (200, 50, 50)).save(buf, format="WEBP")
    return buf.getvalue()


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "169.254.169.254",
        "10.1.2.3",
        "172.16.0.1",
        "192.168.1.1",
        "100.64.0.1",
        "224.0.0.1",
        "::1",
        "fe80::1",
        "fe80::1%eth0",
        "fc00::1",
        "::ffff:169.254.169.254",
        "64:ff9b::127.0.0.1",
        "64:ff9b:1::10.0.0.1",
    ],
)
def test_is_public_unicast_ip_blocks_non_public(ip: str):
    assert is_public_unicast_ip(ip) is False


def test_is_public_unicast_ip_allows_public():
    assert is_public_unicast_ip("93.184.216.34") is True
    assert is_public_unicast_ip("2606:2800:220:1:248:1893:25c8:1946") is True


@pytest.mark.anyio
@pytest.mark.parametrize(
    "url",
    [
        "ftp://example.com/item.jpg",
        "file:///etc/passwd",
        "http://user:pass@example.com/item.jpg",
        "https://example.com:8080/item.jpg",
    ],
)
async def test_resolve_rejects_bad_scheme_creds_port(url: str):
    with pytest.raises(SSRFError):
        await resolve_pinned_url_target(url, resolver=_fake_resolver({"example.com": ["93.184.216.34"]}))


@pytest.mark.anyio
async def test_redirect_to_metadata_ip_is_blocked():
    resolver = _fake_resolver(
        {
            "shop.example": ["93.184.216.34"],
            "metadata.internal": ["169.254.169.254"],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "93.184.216.34"
        assert request.headers["host"] == "shop.example"
        assert request.extensions.get("sni_hostname") == "shop.example"
        return httpx.Response(302, headers={"Location": "http://metadata.internal/latest"})

    with pytest.raises(IngestError) as exc_info:
        await fetch_image_from_url(
            "https://shop.example/product",
            transport=httpx.MockTransport(handler),
            resolver=resolver,
        )
    assert exc_info.value.code == "URL_NOT_ALLOWED"


@pytest.mark.anyio
async def test_too_many_redirects_blocked():
    resolver = _fake_resolver({"shop.example": ["93.184.216.34"]})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "/next"})

    with pytest.raises(IngestError) as exc_info:
        await fetch_image_from_url(
            "https://shop.example/start",
            transport=httpx.MockTransport(handler),
            resolver=resolver,
        )
    assert exc_info.value.code == "URL_FETCH_BLOCKED"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status,headers,body",
    [
        (403, {"content-type": "text/html"}, b"Forbidden"),
        (429, {"content-type": "text/html"}, b"Rate limited"),
        (200, {"content-type": "text/html"}, b"<html><script src='/challenge-platform/'></script>captcha</html>"),
        (200, {"content-type": "text/html", "cf-mitigated": "challenge"}, b"<html>ok</html>"),
    ],
)
async def test_blocked_responses_raise_url_fetch_blocked(status, headers, body):
    resolver = _fake_resolver({"shop.example": ["93.184.216.34"]})

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, content=body)

    with pytest.raises(IngestError) as exc_info:
        await fetch_image_from_url(
            "https://shop.example/item",
            transport=httpx.MockTransport(handler),
            resolver=resolver,
        )
    assert exc_info.value.code == "URL_FETCH_BLOCKED"


@pytest.mark.anyio
async def test_direct_image_returns_raw_url():
    img_bytes = _tiny_webp()
    resolver = _fake_resolver({"cdn.example": ["93.184.216.34"]})

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "93.184.216.34"
        assert request.headers["host"] == "cdn.example"
        return httpx.Response(200, headers={"content-type": "image/webp"}, content=img_bytes)

    raw_url = "https://cdn.example/shirt.webp"
    data, candidates = await fetch_image_from_url(
        raw_url,
        transport=httpx.MockTransport(handler),
        resolver=resolver,
    )
    assert data == img_bytes
    assert candidates == [raw_url]


@pytest.mark.anyio
async def test_html_json_ld_og_twitter_dedupe_cap_6():
    img_bytes = _tiny_webp()
    ld_payload = {
        "@graph": [
            {
                "@type": "Product",
                "image": [
                    "/img/1.webp",
                    {"url": "https://cdn.example/img/2.webp"},
                    "/img/1.webp",  # duplicate
                    "/img/3.webp",
                ],
            }
        ]
    }
    html = f"""
    <html><head>
      <script type="application/ld+json">{json.dumps(ld_payload)}</script>
      <meta property="og:image" content="/img/4.webp" />
      <meta property="og:image" content="https://cdn.example/img/2.webp" />
      <meta name="twitter:image" content="/img/5.webp" />
      <meta name="twitter:image" content="/img/6.webp" />
      <meta name="twitter:image" content="/img/7.webp" />
    </head><body></body></html>
    """.encode()

    resolver = _fake_resolver(
        {
            "shop.example": ["93.184.216.34"],
            "cdn.example": ["93.184.216.35"],
        }
    )

    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/p/coat":
            return httpx.Response(200, headers={"content-type": "text/html"}, content=html)
        if request.url.path == "/img/1.webp":
            assert request.headers["host"] == "shop.example"
            return httpx.Response(200, headers={"content-type": "image/webp"}, content=img_bytes)
        return httpx.Response(404)

    data, candidates = await fetch_image_from_url(
        "https://shop.example/p/coat",
        transport=httpx.MockTransport(handler),
        resolver=resolver,
    )
    assert data == img_bytes
    assert len(candidates) == 6
    assert candidates == [
        "https://shop.example/img/1.webp",
        "https://cdn.example/img/2.webp",
        "https://shop.example/img/3.webp",
        "https://shop.example/img/4.webp",
        "https://shop.example/img/5.webp",
        "https://shop.example/img/6.webp",
    ]
    assert seen_paths == ["/p/coat", "/img/1.webp"]
