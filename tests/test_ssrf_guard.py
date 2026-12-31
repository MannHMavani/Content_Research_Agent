import socket
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

from backend.services.extractors import web_extractor
from backend.utils import ssrf_guard


def _make_addr_info(ip: str, port: int = 443):
    family = socket.AF_INET6 if ":" in ip else socket.AF_INET
    sockaddr = (ip, port, 0, 0) if family == socket.AF_INET6 else (ip, port)
    return [(family, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", sockaddr)]


class _FakeStreamContext:
    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _FakeStreamResponse:
    def __init__(
        self,
        status_code: int = 200,
        headers: dict | None = None,
        chunks: list[bytes] | None = None,
        encoding: str | None = "utf-8",
    ):
        self.status_code = status_code
        self.headers = httpx.Headers(headers or {})
        self._chunks = chunks if chunks is not None else []
        self.encoding = encoding

    async def aiter_bytes(self):
        for chunk in self._chunks:
            yield chunk


class _FakeAsyncClient:
    def __init__(self, responses: list[_FakeStreamResponse], requested_urls: list[str], init_kwargs: list[dict]):
        self._responses = responses
        self._requested_urls = requested_urls
        self._init_kwargs = init_kwargs

    def __call__(self, *args, **kwargs):
        self._init_kwargs.append(kwargs)
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    def stream(self, method: str, url: str, headers: dict | None = None):
        self._requested_urls.append(url)
        if not self._responses:
            raise AssertionError(f"Unexpected extra HTTP request to {url}")
        return _FakeStreamContext(self._responses.pop(0))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "blocked_ip",
    [
        "127.0.0.1",
        "169.254.169.254",
        "10.0.0.5",
        "::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "0.0.0.0",
    ],
)
async def test_ssrf_blocks_private_metadata_and_ipv4_mapped_ipv6(blocked_ip, monkeypatch):
    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: _make_addr_info(blocked_ip))

    with pytest.raises(HTTPException) as sync_exc:
        ssrf_guard.validate_public_url("https://example.com/article")
    assert sync_exc.value.status_code == 400

    with pytest.raises(HTTPException) as async_exc:
        await ssrf_guard.validate_public_url_async("https://example.com/article")
    assert async_exc.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "ftp://example.com",
        "http://localhost:8000",
        "http://sub.localhost/secret",
        "http://localhost./secret",
        "http://user:pass@example.com/private",
        "http://[fe80::1%25eth0]/",
    ],
)
async def test_ssrf_blocks_non_http_schemes_and_credentials(bad_url):
    with pytest.raises(HTTPException) as sync_exc:
        ssrf_guard.validate_public_url(bad_url)
    assert sync_exc.value.status_code == 400

    with pytest.raises(HTTPException) as async_exc:
        await ssrf_guard.validate_public_url_async(bad_url)
    assert async_exc.value.status_code == 400


@pytest.mark.asyncio
async def test_fetch_html_safely_blocks_redirect_to_internal_ip(monkeypatch):
    def fake_getaddrinfo(host, port, *args, **kwargs):
        if host == "example.com":
            return _make_addr_info("93.184.216.34", port or 443)
        if host == "169.254.169.254":
            return _make_addr_info("169.254.169.254", port or 80)
        raise AssertionError(f"Unexpected DNS lookup for {host}")

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    requested_urls: list[str] = []
    init_kwargs: list[dict] = []
    fake_client = _FakeAsyncClient(
        responses=[
            _FakeStreamResponse(
                status_code=302,
                headers={"Location": "http://169.254.169.254/latest/meta-data/"},
            ),
        ],
        requested_urls=requested_urls,
        init_kwargs=init_kwargs,
    )

    with patch.object(web_extractor.httpx, "AsyncClient", fake_client):
        with pytest.raises(HTTPException) as exc:
            await web_extractor.fetch_html_safely("https://example.com/start", headers={})

    assert exc.value.status_code == 400
    assert requested_urls == ["https://example.com/start"]
    assert init_kwargs and init_kwargs[0].get("follow_redirects") is False


@pytest.mark.asyncio
async def test_fetch_html_safely_blocks_redirect_loop_and_oversized_body(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: _make_addr_info("93.184.216.34", port or 443),
    )

    # 1. Six consecutive 302 redirects -> 400
    loop_urls: list[str] = []
    loop_kwargs: list[dict] = []
    loop_responses = [
        _FakeStreamResponse(status_code=302, headers={"Location": f"/hop-{i}"})
        for i in range(1, 7)
    ]
    with patch.object(
        web_extractor.httpx,
        "AsyncClient",
        _FakeAsyncClient(loop_responses, loop_urls, loop_kwargs),
    ):
        with pytest.raises(HTTPException) as loop_exc:
            await web_extractor.fetch_html_safely("https://example.com/hop-0", headers={})
    assert loop_exc.value.status_code == 400
    assert len(loop_urls) == 6
    assert loop_kwargs and loop_kwargs[0].get("follow_redirects") is False

    # 2. Oversized body (> max_bytes) -> 413
    size_urls: list[str] = []
    size_kwargs: list[dict] = []
    oversized_responses = [
        _FakeStreamResponse(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            chunks=[b"a" * 600, b"b" * 600],
        )
    ]
    with patch.object(
        web_extractor.httpx,
        "AsyncClient",
        _FakeAsyncClient(oversized_responses, size_urls, size_kwargs),
    ):
        with pytest.raises(HTTPException) as size_exc:
            await web_extractor.fetch_html_safely(
                "https://example.com/large",
                headers={},
                max_bytes=1024,
            )
    assert size_exc.value.status_code == 413

    # 3. Disallowed Content-Type -> 400
    ct_urls: list[str] = []
    ct_kwargs: list[dict] = []
    binary_responses = [
        _FakeStreamResponse(
            status_code=200,
            headers={"Content-Type": "application/octet-stream"},
            chunks=[b"\x00\x01\x02"],
        )
    ]
    with patch.object(
        web_extractor.httpx,
        "AsyncClient",
        _FakeAsyncClient(binary_responses, ct_urls, ct_kwargs),
    ):
        with pytest.raises(HTTPException) as ct_exc:
            await web_extractor.fetch_html_safely("https://example.com/file.bin", headers={})
    assert ct_exc.value.status_code == 400


@pytest.mark.asyncio
async def test_fetch_html_safely_allows_safe_relative_redirect(monkeypatch):
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: _make_addr_info("93.184.216.34", port or 443),
    )

    expected_html = "<html><body><h1>Moved</h1><p>Hello world</p></body></html>"
    requested_urls: list[str] = []
    init_kwargs: list[dict] = []
    responses = [
        _FakeStreamResponse(status_code=302, headers={"Location": "/new"}),
        _FakeStreamResponse(
            status_code=200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            chunks=[expected_html[:20].encode("utf-8"), expected_html[20:].encode("utf-8")],
            encoding="utf-8",
        ),
    ]

    with patch.object(
        web_extractor.httpx,
        "AsyncClient",
        _FakeAsyncClient(responses, requested_urls, init_kwargs),
    ):
        final_url, html = await web_extractor.fetch_html_safely("https://example.com/old", headers={})

    assert final_url == "https://example.com/new"
    assert html == expected_html
    assert requested_urls == ["https://example.com/old", "https://example.com/new"]
    assert init_kwargs and init_kwargs[0].get("follow_redirects") is False


@pytest.mark.asyncio
async def test_ssrf_and_fetch_sanitize_internal_errors(monkeypatch):
    secret_detail = "internal-resolver-host-10.9.8.7-boom"

    def failing_getaddrinfo(*args, **kwargs):
        raise RuntimeError(secret_detail)

    monkeypatch.setattr(socket, "getaddrinfo", failing_getaddrinfo)

    with pytest.raises(HTTPException) as sync_dns_exc:
        ssrf_guard.validate_public_url("https://example.com/article")
    assert sync_dns_exc.value.status_code == 400
    assert sync_dns_exc.value.detail == "DNS resolution failed."
    assert secret_detail not in sync_dns_exc.value.detail

    with pytest.raises(HTTPException) as async_dns_exc:
        await ssrf_guard.validate_public_url_async("https://example.com/article")
    assert async_dns_exc.value.status_code == 400
    assert async_dns_exc.value.detail == "DNS resolution failed."
    assert secret_detail not in async_dns_exc.value.detail

    # Fetch error sanitization
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, *args, **kwargs: _make_addr_info("93.184.216.34", port or 443),
    )

    class _ExplodingClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def stream(self, method: str, url: str, headers: dict | None = None):
            raise RuntimeError("sensitive proxy 10.1.2.3:3128 refused")

    with patch.object(web_extractor.httpx, "AsyncClient", _ExplodingClient):
        with pytest.raises(HTTPException) as fetch_exc:
            await web_extractor.fetch_html_safely("https://example.com/article", headers={})
    assert fetch_exc.value.status_code == 400
    assert fetch_exc.value.detail == "Failed to fetch webpage."
    assert "sensitive proxy" not in fetch_exc.value.detail
