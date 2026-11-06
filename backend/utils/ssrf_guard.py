import socket
import ipaddress
from urllib.parse import urlparse
from fastapi import HTTPException

# Explicitly blocked internal domains & hostnames
BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata.google.internal",
    "169.254.169.254", # AWS / GCP / Azure metadata service
    "100.100.100.200", # Alibaba Cloud metadata service
}

def validate_public_url(url: str) -> str:
    """
    Validates that a URL is well-formed, uses http/https, and does not resolve
    to a private, loopback, link-local, multicast, or cloud-metadata IP address (SSRF guard).
    Raises HTTPException(400) if unsafe or invalid.
    """
    if not url or not isinstance(url, str):
        raise HTTPException(status_code=400, detail="A valid URL is required.")

    url = url.strip()
    try:
        parsed = urlparse(url)
    except Exception:
        raise HTTPException(status_code=400, detail="Malformed URL.")

    # 1. Scheme check
    if parsed.scheme.lower() not in ("http", "https"):
        raise HTTPException(status_code=400, detail="Only HTTP and HTTPS URLs are supported.")

    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(status_code=400, detail="URL must contain a valid domain name or host.")

    hostname_lower = hostname.lower()

    # 2. Block known sensitive hostnames
    if hostname_lower in BLOCKED_HOSTNAMES or hostname_lower.endswith(".local") or hostname_lower.endswith(".internal"):
        raise HTTPException(status_code=400, detail="Access to internal or local network targets is forbidden.")

    # 3. DNS resolution & IP subnet safety checks
    try:
        # Resolve all addresses associated with the hostname
        addr_info = socket.getaddrinfo(hostname, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
        resolved_ips = {item[4][0] for item in addr_info}
    except socket.gaierror:
        raise HTTPException(status_code=400, detail=f"Could not resolve domain name: {hostname}")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"DNS resolution failed: {str(e)}")

    if not resolved_ips:
        raise HTTPException(status_code=400, detail="No IP address found for domain.")

    for ip_str in resolved_ips:
        try:
            ip = ipaddress.ip_address(ip_str)
            if (
                ip.is_private
                or ip.is_loopback
                or ip.is_link_local
                or ip.is_multicast
                or ip.is_reserved
                or ip.is_unspecified
            ):
                raise HTTPException(
                    status_code=400,
                    detail="Access to internal, loopback, or private IP networks is forbidden."
                )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid IP address detected.")

    return url

