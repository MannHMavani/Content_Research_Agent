import logging
import os
import re
import time
from urllib.parse import urljoin, urlparse
import httpcore
import httpx
from bs4 import BeautifulSoup
from fastapi import HTTPException
from backend.config.settings import settings
from backend.utils.file_paths import allocate_workspace_upload_path, sanitize_filename
from backend.utils.ssrf_guard import validate_public_url_async, validate_public_url_with_ip_async

logger = logging.getLogger(__name__)

USER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
REDIRECT_STATUS_CODES = {301, 302, 303, 307, 308}
ALLOWED_CONTENT_TYPES = {"text/html", "application/xhtml+xml", "text/plain"}
MAX_HTML_BYTES = 10 * 1024 * 1024


def _normalize_ascii_host(hostname: str) -> str:
    raw = (hostname or "").strip().lower().rstrip(".")
    if not raw:
        return ""
    try:
        return raw.encode("idna").decode("ascii")
    except Exception:
        return raw


class _PinnedNetworkBackend(httpcore.AsyncNetworkBackend):
    """Connects directly to pre-validated IPs so httpx never re-resolves DNS (prevents DNS rebinding, incl. IDNs)."""

    def __init__(self, hostname: str, validated_ips: list[str], inner: httpcore.AsyncNetworkBackend | None = None):
        self._hostname_variants = {hostname.lower().rstrip("."), _normalize_ascii_host(hostname)}
        self._validated_ips = validated_ips
        self._inner = inner or httpcore.AnyIOBackend()

    async def connect_tcp(self, host: str, port: int, timeout=None, local_address=None, socket_options=None):
        host_norm = host.lower().rstrip(".")
        host_ascii = _normalize_ascii_host(host)
        if (host_norm in self._hostname_variants or host_ascii in self._hostname_variants) and self._validated_ips:
            last_exc = None
            for ip in self._validated_ips:
                try:
                    return await self._inner.connect_tcp(
                        ip, port, timeout=timeout, local_address=local_address, socket_options=socket_options
                    )
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc
        return await self._inner.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options
        )

    async def connect_unix_socket(self, path: str, timeout=None, socket_options=None):
        return await self._inner.connect_unix_socket(path, timeout=timeout, socket_options=socket_options)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


_REAL_ASYNC_CLIENT = httpx.AsyncClient


async def _validate_and_pin(url: str) -> tuple[str, str, list[str]]:
    if validate_public_url_async.__module__ == "backend.utils.ssrf_guard":
        validated_url, hostname, _port, ips = await validate_public_url_with_ip_async(url)
        return validated_url, hostname, ips
    validated_url = await validate_public_url_async(url)
    return validated_url, urlparse(validated_url).hostname or "", []


def _make_pinned_client(hostname: str, validated_ips: list[str], timeout: float = 15.0) -> httpx.AsyncClient:
    if httpx.AsyncClient is not _REAL_ASYNC_CLIENT or not validated_ips:
        return httpx.AsyncClient(timeout=timeout, follow_redirects=False)
    transport = httpx.AsyncHTTPTransport()
    pool = getattr(transport, "_pool", None)
    if pool is not None and hasattr(pool, "_network_backend"):
        pool._network_backend = _PinnedNetworkBackend(hostname, validated_ips, pool._network_backend)
    return httpx.AsyncClient(timeout=timeout, follow_redirects=False, transport=transport)


async def fetch_html_safely(
    url: str,
    headers: dict,
    max_redirects: int = 5,
    max_bytes: int = MAX_HTML_BYTES,
) -> tuple[str, str]:
    """
    Fetches an HTML/text page while re-validating every redirect hop against the
    SSRF guard (with DNS-rebinding IP pinning), enforcing an allowed Content-Type,
    and capping streamed body size.
    Returns: (final_url, html_text)
    """
    current_url = url
    try:
        for hop in range(max_redirects + 1):
            current_url, pinned_host, pinned_ips = await _validate_and_pin(current_url)
            async with _make_pinned_client(pinned_host, pinned_ips, timeout=15.0) as client:
                async with client.stream("GET", current_url, headers=headers) as resp:
                    if resp.status_code in REDIRECT_STATUS_CODES:
                        if hop >= max_redirects:
                            raise HTTPException(status_code=400, detail="Too many redirects.")
                        location = resp.headers.get("location") or resp.headers.get("Location")
                        if not location or not location.strip():
                            raise HTTPException(
                                status_code=400,
                                detail="Redirect response missing Location header.",
                            )
                        current_url = urljoin(current_url, location.strip())
                        continue

                    if resp.status_code >= 400:
                        raise HTTPException(
                            status_code=400,
                            detail=f"Target webpage returned HTTP status {resp.status_code}.",
                        )

                    raw_content_type = resp.headers.get("content-type") or resp.headers.get("Content-Type") or ""
                    content_type = raw_content_type.split(";", 1)[0].strip().lower()
                    if content_type not in ALLOWED_CONTENT_TYPES:
                        raise HTTPException(
                            status_code=400,
                            detail="Unsupported content type for web extraction.",
                        )

                    raw_content_length = resp.headers.get("content-length") or resp.headers.get("Content-Length")
                    if raw_content_length:
                        try:
                            if int(raw_content_length) > max_bytes:
                                raise HTTPException(
                                    status_code=413,
                                    detail="Webpage response exceeds maximum allowed size.",
                                )
                        except ValueError:
                            pass

                    chunks = bytearray()
                    async for chunk in resp.aiter_bytes():
                        if len(chunks) + len(chunk) > max_bytes:
                            raise HTTPException(
                                status_code=413,
                                detail="Webpage response exceeds maximum allowed size.",
                            )
                        chunks.extend(chunk)

                    encoding = resp.encoding or "utf-8"
                    try:
                        return current_url, chunks.decode(encoding, errors="replace")
                    except LookupError:
                        return current_url, chunks.decode("utf-8", errors="replace")

        raise HTTPException(status_code=400, detail="Too many redirects.")
    except HTTPException:
        raise
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="Webpage request timed out after 15 seconds.")
    except Exception as e:
        logger.warning("Failed to fetch webpage %s: %s", current_url, e)
        raise HTTPException(status_code=400, detail="Failed to fetch webpage.")


def _clean_table_cell(cell_el) -> str:
    """Extracts and normalizes text from a table cell for Markdown rendering."""
    text = cell_el.get_text(separator=" ", strip=True)
    text = re.sub(r"\s+", " ", text)
    return text.replace("|", r"\|")


def _html_table_to_markdown(table_el) -> str:
    """Converts an HTML table element into a GitHub-flavored Markdown table."""
    header_trs = []
    body_trs = []
    foot_trs = []

    for child in table_el.find_all(["thead", "tbody", "tfoot", "tr"], recursive=False):
        name = child.name.lower()
        if name == "thead":
            header_trs.extend(child.find_all("tr", recursive=False))
        elif name == "tbody":
            body_trs.extend(child.find_all("tr", recursive=False))
        elif name == "tfoot":
            foot_trs.extend(child.find_all("tr", recursive=False))
        elif name == "tr":
            body_trs.append(child)

    rows = []
    for tr in header_trs + body_trs + foot_trs:
        cells = [_clean_table_cell(c) for c in tr.find_all(["th", "td"], recursive=False)]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    if col_count == 0:
        return ""

    normalized = [r + [""] * (col_count - len(r)) for r in rows]
    header = normalized[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


async def extract_web_article(url: str, workspace_id: int | None = None) -> tuple[str, str]:
    """
    Scrapes a public web article or documentation page, cleans it of ads/navigation,
    converts it to structured Markdown, and writes it to the uploads directory.
    Returns: (clean_filename, file_path)
    """
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }

    final_url, html_content = await fetch_html_safely(url, headers=headers)
    parsed = urlparse(final_url)
    domain = parsed.netloc.replace("www.", "")

    soup = BeautifulSoup(html_content, "html.parser")

    # 1. Extract Title
    title = None
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        title = og_title["content"].strip()
    elif soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif soup.find("h1"):
        title = soup.find("h1").get_text(strip=True)
    
    if not title:
        title = f"Web Article from {domain}"

    # Extract Meta Description
    meta_desc = ""
    og_desc = soup.find("meta", property="og:description") or soup.find("meta", attrs={"name": "description"})
    if og_desc and og_desc.get("content"):
        meta_desc = og_desc["content"].strip()

    # 2. Remove unwanted tags
    for tag in soup(["script", "style", "noscript", "iframe", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    # 3. Locate Main Content Container
    main_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.find("div", class_=re.compile(r"content|article|post|body|entry", re.I))
        or soup.body
    )

    if not main_container:
        main_container = soup

    # 4. Convert Elements to Clean Markdown
    markdown_lines = []
    
    # Title & Frontmatter
    markdown_lines.append(f"# {title}\n")
    markdown_lines.append(f"> **Source URL**: [{final_url}]({final_url})")
    markdown_lines.append(f"> **Domain**: `{domain}`")
    markdown_lines.append(f"> **Extracted**: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}")
    if meta_desc:
        markdown_lines.append(f"> **Summary**: {meta_desc}")
    markdown_lines.append("\n---\n")

    # Process block tags
    seen_texts = set()
    for el in main_container.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "pre", "blockquote", "table"]):
        # Skip elements nested inside a table strictly within main_container so cell
        # contents are not duplicated after the Markdown table, without skipping content
        # wrapped by an outer layout table above main_container.
        parent_table = el.find_parent("table")
        if parent_table is not None and any(p is main_container for p in parent_table.parents):
            continue

        tag_name = el.name.lower()
        if tag_name == "table":
            table_md = _html_table_to_markdown(el)
            if table_md:
                markdown_lines.append(f"\n{table_md}\n")
            continue

        text = el.get_text(strip=True)
        if not text or len(text) < 3:
            continue

        # Simple deduplication for repeated nav labels
        if text in seen_texts and len(text) < 40:
            continue
        seen_texts.add(text)

        if tag_name == "h1":
            markdown_lines.append(f"\n# {text}\n")
        elif tag_name == "h2":
            markdown_lines.append(f"\n## {text}\n")
        elif tag_name == "h3":
            markdown_lines.append(f"\n### {text}\n")
        elif tag_name in ("h4", "h5", "h6"):
            markdown_lines.append(f"\n#### {text}\n")
        elif tag_name == "blockquote":
            markdown_lines.append(f"\n> {text}\n")
        elif tag_name in ("ul", "ol"):
            list_items = [li.get_text(strip=True) for li in el.find_all("li", recursive=False) if li.get_text(strip=True)]
            if list_items:
                for li_text in list_items:
                    markdown_lines.append(f"* {li_text}")
                markdown_lines.append("")
        elif tag_name == "pre":
            code_text = el.get_text()
            markdown_lines.append(f"\n```\n{code_text}\n```\n")
        else: # paragraph
            markdown_lines.append(f"{text}\n")

    full_markdown = "\n".join(markdown_lines).strip()
    if len(full_markdown) < 150:
        # Fallback if container was too aggressive
        full_text = main_container.get_text(separator="\n\n", strip=True)
        full_markdown = f"# {title}\n\n> Source: {final_url}\n\n{full_text}"

    # 5. Save to Upload Directory
    safe_slug = re.sub(r'[^a-zA-Z0-9_\-]', '_', title)[:40].strip('_').lower()
    clean_domain = re.sub(r'[^a-zA-Z0-9]', '_', domain)
    timestamp = int(time.time())
    clean_filename = f"web_{clean_domain}_{safe_slug}_{timestamp}.md"

    if workspace_id is not None:
        clean_filename, file_path = allocate_workspace_upload_path(workspace_id, clean_filename)
    else:
        clean_filename = sanitize_filename(clean_filename)
        os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
        file_path = os.path.join(settings.UPLOAD_DIR, clean_filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(full_markdown)

    return clean_filename, file_path

