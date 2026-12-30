import asyncio
import ipaddress
import logging
import socket
from urllib.parse import urlparse
from fastapi import HTTPException

logger = logging.getLogger(__name__)

# Explicitly blocked internal domains & hostnames
BLOCKED_HOSTNAMES = {
    "localhost",
    "metadata.google.internal",
    "169.254.169.254", # AWS / GCP / Azure metadata service
    "100.100.100.200", # Alibaba Cloud metadata service
}


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_disallowed_ip(ip_obj.ipv4_mapped)
    return False


def _parse_and_validate_url_target(url: str) -> tuple[str, str, int]:
    if not url or not isinstance(url, str):
        raise HTTPException(status_code=400, detail="A valid URL is required.")

    url = url.strip()
    try:
        parsed = urlparse(url)
    except Exception:
        raise HTTPException(status_code=400, detail="Malformed URL.")

    # 1. Scheme & credentials check
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise HTTPException(status_code=400, detail="Only HTTP and HTTPS URLs are supported.")

    if parsed.username is not None or parsed.password is not None:
        raise HTTPException(status_code=400, detail="URLs with embedded credentials are not allowed.")

    hostname = parsed.hostname
    if not hostname:
        raise HTTPException(status_code=400, detail="URL must contain a valid domain name or host.")

    try:
        parsed_port = parsed.port
    except ValueError:
        raise HTTPException(status_code=400, detail="Malformed URL port.")
    if parsed_port == 0:
        raise HTTPException(status_code=400, detail="Invalid URL port.")
    port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)

    hostname_lower = hostname.lower()
    normalized_host = hostname_lower.rstrip(".")

    # 2. Block known sensitive hostnames and IPv6 link-local zone suffixes
    if (
        "%" in hostname_lower
        or normalized_host in BLOCKED_HOSTNAMES
        or normalized_host.endswith(".localhost")
        or normalized_host.endswith(".local")
        or normalized_host.endswith(".internal")
    ):
        raise HTTPException(status_code=400, detail="Access to internal or local network targets is forbidden.")

    # Reject disallowed IP literals before DNS lookup
    try:
        literal_ip = ipaddress.ip_address(normalized_host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None and _is_disallowed_ip(literal_ip):
        raise HTTPException(
            status_code=400,
            detail="Access to internal, loopback, or private IP networks is forbidden.",
        )

    return url, hostname, port


def _resolve_addr_info(hostname: str, port: int):
    return socket.getaddrinfo(hostname, port, proto=socket.IPPROTO_TCP)


def _validate_resolved_ips(addr_info) -> list[str]:
    resolved_ips = list(dict.fromkeys(item[4][0] for item in addr_info))
    if not resolved_ips:
        raise HTTPException(status_code=400, detail="No IP address found for domain.")

    for ip_str in resolved_ips:
        if "%" in ip_str:
            raise HTTPException(
                status_code=400,
                detail="Access to internal, loopback, or private IP networks is forbidden.",
            )
        try:
            ip = ipaddress.ip_address(ip_str)
            if _is_disallowed_ip(ip):
                raise HTTPException(
                    status_code=400,
                    detail="Access to internal, loopback, or private IP networks is forbidden.",
                )
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid IP address detected.")
    return resolved_ips


def validate_public_url(url: str) -> str:
    """
    Validates that a URL is well-formed, uses http/https, and does not resolve
    to a private, loopback, link-local, multicast, or cloud-metadata IP address (SSRF guard).
    Raises HTTPException(400) if unsafe or invalid.
    """
    normalized_url, hostname, port = _parse_and_validate_url_target(url)

    # 3. DNS resolution & IP subnet safety checks
    try:
        addr_info = _resolve_addr_info(hostname, port)
    except socket.gaierror:
        raise HTTPException(status_code=400, detail=f"Could not resolve domain name: {hostname}")
    except Exception as e:
        logger.warning("DNS resolution failed for %s: %s", hostname, e)
        raise HTTPException(status_code=400, detail="DNS resolution failed.")

    _validate_resolved_ips(addr_info)
    return normalized_url


async def validate_public_url_with_ip_async(url: str) -> tuple[str, str, int, list[str]]:
    """
    Non-blocking async validator returning `(normalized_url, hostname, port, validated_ips)`.
    Allows HTTP clients to pin connections to the already-validated IP to prevent DNS rebinding.
    """
    normalized_url, hostname, port = _parse_and_validate_url_target(url)

    try:
        addr_info = await asyncio.to_thread(_resolve_addr_info, hostname, port)
    except socket.gaierror:
        raise HTTPException(status_code=400, detail=f"Could not resolve domain name: {hostname}")
    except Exception as e:
        logger.warning("DNS resolution failed for %s: %s", hostname, e)
        raise HTTPException(status_code=400, detail="DNS resolution failed.")

    resolved_ips = _validate_resolved_ips(addr_info)
    return normalized_url, hostname, port, resolved_ips


async def validate_public_url_async(url: str) -> str:
    """
    Non-blocking async variant of validate_public_url that runs DNS resolution
    in a worker thread so FastAPI's event loop is never blocked.
    """
    normalized_url, _hostname, _port, _ips = await validate_public_url_with_ip_async(url)
    return normalized_url

