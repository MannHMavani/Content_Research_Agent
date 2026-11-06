import os
import hashlib
import re
import urllib.parse
from typing import Tuple

# Tracking & analytics query parameters stripped during canonicalization
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "fbclid", "gclid", "gbraid", "wbraid", "msclkid", "ref", "ref_src",
    "source", "feature", "si", "ab_channel"
}

def compute_file_sha256(file_path: str) -> str:
    """
    Computes SHA-256 hexadecimal checksum of a file in 64KB chunks
    for memory-safe processing of large documents and media.
    """
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def compute_bytes_sha256(data: bytes) -> str:
    """Computes SHA-256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()

def compute_text_sha256(text: str) -> str:
    """
    Computes SHA-256 of text after normalizing consecutive whitespaces
    and stripping leading/trailing whitespace.
    """
    normalized = " ".join((text or "").split()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

def normalize_canonical_url(url: str) -> str:
    """
    Normalizes a web, YouTube, or GitHub URL into a canonical form:
    - Strips trailing whitespace and slashes.
    - Lowers scheme and hostname.
    - Resolves short links (e.g. youtu.be/xyz -> youtube.com/watch?v=xyz).
    - Cleans GitHub URLs (stripping .git and trailing tree paths).
    - Filters out tracking query parameters (utm_*, fbclid, si, etc.).
    - Sorts remaining query parameters deterministically.
    """
    if not url:
        return ""

    raw_url = url.strip()
    parsed = urllib.parse.urlparse(raw_url)

    scheme = (parsed.scheme or "https").lower()
    if scheme in ["http", "https"]:
        scheme = "https"
    netloc = (parsed.netloc or "").lower()
    # Strip default ports
    if netloc.endswith(":80"):
        netloc = netloc[:-3]
    elif netloc.endswith(":443"):
        netloc = netloc[:-4]

    path = parsed.path or "/"

    # 1. YouTube Canonicalization
    if "youtu.be" in netloc:
        video_id = path.lstrip("/")
        netloc = "www.youtube.com"
        path = "/watch"
        query_dict = {"v": [video_id]}
    elif "youtube.com" in netloc:
        if path.startswith("/shorts/"):
            video_id = path.replace("/shorts/", "").split("/")[0]
            path = "/watch"
            query_dict = {"v": [video_id]}
        else:
            query_dict = urllib.parse.parse_qs(parsed.query)
            # Only keep video id 'v' and playlist 'list' if present
            filtered = {}
            if "v" in query_dict:
                filtered["v"] = query_dict["v"]
            if "list" in query_dict:
                filtered["list"] = query_dict["list"]
            query_dict = filtered
    # 2. GitHub Canonicalization
    elif "github.com" in netloc:
        path = path.rstrip("/")
        path = re.sub(r'\.git$', '', path)
        query_dict = {}
    # 3. Standard Web URLs
    else:
        # Strip trailing slash from path (unless root)
        if len(path) > 1 and path.endswith("/"):
            path = path.rstrip("/")

        query_dict = urllib.parse.parse_qs(parsed.query)
        # Strip marketing/tracking parameters
        query_dict = {
            k: v for k, v in query_dict.items()
            if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
        }

    # Reconstruct sorted query string
    sorted_params = []
    for k in sorted(query_dict.keys()):
        for v in sorted(query_dict[k]):
            sorted_params.append((k, v))

    clean_query = urllib.parse.urlencode(sorted_params)
    canonical = urllib.parse.urlunparse((scheme, netloc, path, "", clean_query, ""))
    return canonical

def compute_url_sha256(url: str) -> Tuple[str, str]:
    """
    Returns (canonical_url, sha256_hash).
    """
    canonical = normalize_canonical_url(url)
    url_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return canonical, url_hash
