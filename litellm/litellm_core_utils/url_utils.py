"""
URL validation for user-controlled URLs.

Use validate_url() before fetching any URL that originates from user
input (image_url, file_url, spec_path, etc.) to prevent SSRF attacks.

validate_url() resolves DNS once, validates all IPs, and rewrites the
URL to connect to the validated IP directly — no TOCTOU gap, no DNS
rebinding. Redirects are followed manually with validation at each hop.

Admins can opt out via two ``litellm`` globals (wired from proxy config):

- ``litellm.user_url_validation`` (bool, default True): master switch.
  When False, ``safe_get``/``async_safe_get``/``async_safe_post`` perform a
  plain fetch with no DNS check, no block list, and no rewrite. The bypass
  is logged loudly (once per process) and never follows redirects, so a
  bypassed fetch stays pinned to its requested destination.
- ``litellm.user_url_allowed_hosts`` (List[str], default []): per-host
  allowlist. Entries are ``hostname`` or ``hostname:port`` (IPv6 hosts as
  ``[addr]`` / ``[addr]:port``). Matching hosts skip the blocked-networks
  check but still resolve DNS and still rewrite HTTP to the resolved IP.
"""

import asyncio
import functools
import socket
from ipaddress import ip_address, ip_network
from typing import Any, List, Optional, Set, Tuple
from urllib.parse import quote, urlparse, urlunparse

import httpx

import litellm

# Globally-routable IPs that are cloud-internal. Everything else
# non-public is caught by ``not ip.is_global`` (RFC 6890, as implemented by
# Python's ``ipaddress`` module). This list only holds IPs that are
# publicly routable *and* point to cloud-fabric services reachable from
# inside a VM via special in-fabric routing.
_CLOUD_METADATA_EXCEPTIONS = [
    ip_network("168.63.129.16/32"),  # Azure Wire Server
]

_ALLOWED_SCHEMES = ("http", "https")


class SSRFError(ValueError):
    """Raised when a URL targets a blocked network."""

    pass


def encode_url_path_segment(value: Any, *, field_name: str = "path parameter") -> str:
    """Percent-encode one user-controlled URL path segment.

    ``urllib.parse.quote(..., safe="")`` intentionally leaves RFC 3986
    unreserved characters such as ``.`` unescaped, so reject standalone dot
    segments before they can be appended to an upstream URL and normalized by
    the HTTP client.
    """
    if value is None:
        raise ValueError(f"{field_name} is required")

    value_str = str(value)
    if value_str == "":
        raise ValueError(f"{field_name} is required")
    if value_str in {".", ".."}:
        raise ValueError(f"{field_name} cannot be a dot path segment")

    return quote(value_str, safe="")


def encode_url_path_segments(value: Any, *, field_name: str = "path") -> str:
    """Percent-encode a user-controlled URL path made of multiple segments.

    Empty segments are rejected, so leading, trailing, or consecutive slashes
    fail closed instead of being normalized by the HTTP client.
    """
    if value is None:
        raise ValueError(f"{field_name} is required")

    value_str = str(value)
    if value_str == "":
        raise ValueError(f"{field_name} is required")

    encoded_segments = []
    for segment in value_str.split("/"):
        encoded_segments.append(encode_url_path_segment(segment, field_name=field_name))

    return "/".join(encoded_segments)


def _is_blocked_ip(addr: str) -> bool:
    """Return True for any IP not safe to reach from a user-supplied URL.

    Policy: default-deny via ``ip.is_global`` (RFC 6890), plus an explicit
    exception list for globally-routable cloud-fabric IPs that are still
    dangerous from inside a cloud VM (currently just Azure Wire Server).
    Unparseable addresses fail closed.
    """
    try:
        ip = ip_address(addr)
    except ValueError:
        return True  # fail-closed: unparseable addresses are blocked
    if ip.version == 6:
        if hasattr(ip, "ipv4_mapped") and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        elif ip in ip_network("64:ff9b::/96"):
            ip = ip_address(ip.packed[-4:])
    if not ip.is_global or ip.is_multicast or ip.is_reserved:
        return True
    return any(ip in net for net in _CLOUD_METADATA_EXCEPTIONS)


def _normalize_host(host: str) -> str:
    """Lowercase and strip a trailing dot from a hostname."""
    return host.lower().rstrip(".")


def _default_port_for_scheme(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def _parse_url_destination_allowlist_entry(
    entry: str,
) -> Optional[Tuple[str, Optional[str], Optional[int]]]:
    """Parse an admin allowlist entry into host, optional scheme, optional port.

    Entries may be bare hosts (``api.example.com``), host+port
    (``api.example.com:8443``), or origins (``https://api.example.com``).
    URL paths are intentionally ignored so admins can paste an api_base value.
    """
    entry = entry.strip()
    if not entry:
        return None

    has_scheme = "://" in entry
    parsed = urlparse(entry if has_scheme else f"//{entry}")
    if has_scheme and parsed.scheme not in _ALLOWED_SCHEMES:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if not parsed.hostname:
        return None

    try:
        port = parsed.port
    except ValueError:
        return None

    scheme: Optional[str] = parsed.scheme if has_scheme else None
    if scheme is not None and port is None:
        port = _default_port_for_scheme(scheme)

    return _normalize_host(parsed.hostname), scheme, port


def provider_url_destination_candidates(value: str) -> Tuple[str, ...]:
    return tuple(
        candidate
        for part in value.split(",")
        for candidate in (part.strip(), part.strip().split("/", 1)[1] if "/" in part.strip() else "")
        if candidate
    )


def is_url_destination_allowed_by_host(url: str, allowed_hosts: List[str]) -> bool:
    """Return True when a credential-bearing provider URL is admin-allowlisted.

    This does not fetch, resolve, or rewrite URLs. It only answers whether the
    destination origin is explicitly trusted by configuration. Use ``safe_get``
    for user-controlled content fetches that require SSRF protection.
    """
    parsed = urlparse(url)
    if parsed.scheme not in _ALLOWED_SCHEMES:
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if not parsed.hostname:
        return False

    try:
        effective_port = parsed.port or _default_port_for_scheme(parsed.scheme)
    except ValueError:
        return False

    normalized_host = _normalize_host(parsed.hostname)
    configured_entries = [allowed_hosts] if isinstance(allowed_hosts, str) else allowed_hosts
    for entry in configured_entries or []:
        if not isinstance(entry, str):
            continue
        parsed_entry = _parse_url_destination_allowlist_entry(entry)
        if parsed_entry is None:
            continue
        allowed_host, allowed_scheme, allowed_port = parsed_entry
        if allowed_host != normalized_host:
            continue
        if allowed_scheme is not None and allowed_scheme != parsed.scheme:
            continue
        if allowed_port is not None and allowed_port != effective_port:
            continue
        return True
    return False


def validate_credential_destination(url: str) -> None:
    """Guard a credential-bearing outbound request against unvetted hosts.

    When ``litellm.provider_url_destination_allowed_hosts`` is configured,
    any endpoint that will receive provider credentials (API keys, Azure
    tokens) must point at an allowlisted host. With no allowlist configured,
    this is a no-op so existing deployments keep working; the deployment's
    ``api_base`` is admin-controlled configuration either way.
    """
    allowed_hosts = getattr(litellm, "provider_url_destination_allowed_hosts", []) or []
    if not allowed_hosts:
        return
    if is_url_destination_allowed_by_host(url, allowed_hosts):
        return
    raise SSRFError(
        f"Rejected Request: credential destination '{url}' is not in "
        "provider_url_destination_allowed_hosts. Add the destination host to "
        "`provider_url_destination_allowed_hosts` in litellm_settings."
    )


def _format_host_header(hostname: str, port: int, default_port: int) -> str:
    """Build an RFC 7230 Host header value, bracketing IPv6 literals."""
    bracketed = f"[{hostname}]" if ":" in hostname else hostname
    if port == default_port:
        return bracketed
    return f"{bracketed}:{port}"


def _sockaddr_host(sockaddr: Any) -> str:
    """Return the host element of a ``getaddrinfo`` sockaddr as ``str``.

    ``getaddrinfo`` with ``IPPROTO_TCP`` returns AF_INET / AF_INET6 sockaddrs
    whose first element is always a host string. mypy types it as
    ``str | int`` (since sockaddrs for other families can hold ints), so we
    narrow at the boundary. Fail closed if the stdlib ever returns something
    unexpected — a non-string here would mean we have no IP to check against
    the SSRF blocklist.
    """
    host = sockaddr[0]
    if not isinstance(host, str):
        raise SSRFError(f"getaddrinfo returned non-string host: {host!r}")
    return host


def _is_host_allowlisted(hostname: str, effective_port: int) -> bool:
    """Check whether a host is in the admin-configured allowlist.

    Admin entries may be ``hostname`` (any port) or ``hostname:port``. IPv6
    literals are written bracketed (``[::1]`` / ``[::1]:8080``). Matching
    is case-insensitive on the hostname.
    """
    configured: List[str] = getattr(litellm, "user_url_allowed_hosts", []) or []
    if not configured:
        return False
    normalized_host = _normalize_host(hostname)
    host_repr = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    candidates: Set[str] = {host_repr, f"{host_repr}:{effective_port}"}
    allowlist: Set[str] = {_normalize_host(entry) for entry in configured if entry}
    return bool(candidates & allowlist)


def validate_url(url: str) -> Tuple[str, str]:
    """
    Validate a user-supplied URL and rewrite it to connect to a validated IP.

    Resolves the hostname, checks all resolved IPs against blocked networks,
    then returns a rewritten URL that points to the validated IP along with
    the original hostname (for use in the Host header).

    This eliminates DNS rebinding because the caller connects to the IP we
    validated, not the hostname that could rebind. Callers should also disable
    follow_redirects to prevent redirect-based SSRF bypasses.

    Args:
        url: The user-supplied URL to validate.

    Returns:
        Tuple of (rewritten_url, host_header).
        The rewritten URL has the hostname replaced with the validated IP.
        The host_header value should be sent as the Host header.

    Raises:
        SSRFError: If the URL scheme is invalid or the hostname resolves
            to a private/internal IP address.
    """
    parsed = urlparse(url)

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"URL scheme '{parsed.scheme}' is not allowed")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("URL has no hostname")

    port = parsed.port
    default_port = _default_port_for_scheme(parsed.scheme)
    effective_port = port if port is not None else default_port
    host_header = _format_host_header(hostname, effective_port, default_port)

    is_allowlisted = _is_host_allowlisted(hostname, effective_port)

    # Resolve hostname and validate ALL addresses
    try:
        addrinfo = socket.getaddrinfo(hostname, effective_port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise SSRFError(f"DNS resolution failed for '{hostname}': {e}")

    if not addrinfo:
        raise SSRFError(f"No addresses found for '{hostname}'")

    if not is_allowlisted:
        for family, type_, proto, canonname, sockaddr in addrinfo:
            resolved_ip = _sockaddr_host(sockaddr)
            if _is_blocked_ip(resolved_ip):
                raise SSRFError(
                    f"URL targets a blocked address ({resolved_ip}). "
                    "If this is a legitimate internal service, add the host "
                    "to `user_url_allowed_hosts` in general_settings."
                )

    # For HTTPS with SSL verification enabled, TLS certificate validation
    # binds the connection to the hostname — DNS rebinding can't redirect
    # to a different server because the cert wouldn't match.
    # When SSL verification is disabled, this defense doesn't apply, so
    # we rewrite to the validated IP like HTTP.
    ssl_verify = getattr(litellm, "ssl_verify", True)
    if parsed.scheme == "https" and ssl_verify is not False:
        return url, host_header

    # For HTTP, rewrite URL to connect to the validated IP directly
    # to prevent DNS rebinding (no TLS to bind the connection).
    validated_ip = _sockaddr_host(addrinfo[0][4])
    is_ipv6 = addrinfo[0][0] == socket.AF_INET6
    ip_host = f"[{validated_ip}]" if is_ipv6 else validated_ip

    if port is not None:
        new_netloc = f"{ip_host}:{port}"
    else:
        new_netloc = ip_host

    rewritten = urlunparse((parsed.scheme, new_netloc, parsed.path, parsed.params, parsed.query, ""))

    return rewritten, host_header


_DEFAULT_PORTS = {"http": 80, "https": 443}


def validate_outbound_url(url: str) -> tuple[str, ...]:
    """Validate a discovered outbound URL (e.g. an OAuth endpoint from an MCP
    discovery document) against SSRF without rewriting or fetching it.

    Enforces ``http``/``https`` scheme, non-empty hostname, no embedded
    userinfo, and rejects DNS results targeting blocked addresses. Respects
    ``litellm.user_url_validation`` and ``litellm.user_url_allowed_hosts``.

    Returns the deduplicated tuple of validated resolved IP addresses, or
    ``()`` when validation is skipped via ``user_url_validation=False`` or
    the host is allowlisted.
    """
    if not getattr(litellm, "user_url_validation", True):
        return ()

    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError as e:
        raise SSRFError(f"Invalid URL: {e}")

    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(f"URL scheme '{parsed.scheme}' is not allowed")

    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URL must not contain embedded credentials")

    hostname = parsed.hostname
    if not hostname:
        raise SSRFError("URL has no hostname")

    effective_port = port if port is not None else _default_port_for_scheme(parsed.scheme)
    if _is_host_allowlisted(hostname, effective_port):
        return ()

    try:
        addrinfo = socket.getaddrinfo(hostname, effective_port, proto=socket.IPPROTO_TCP)
    except socket.gaierror as e:
        raise SSRFError(f"DNS resolution failed for '{hostname}': {e}")

    if not addrinfo:
        raise SSRFError(f"No addresses found for '{hostname}'")

    resolved = tuple(dict.fromkeys(_sockaddr_host(entry[4]) for entry in addrinfo))
    for resolved_ip in resolved:
        if _is_blocked_ip(resolved_ip):
            raise SSRFError(
                f"URL targets a blocked address ({resolved_ip}). "
                "If this is a legitimate internal service, add the host "
                "to `user_url_allowed_hosts` in general_settings."
            )
    return resolved


async def async_validate_outbound_url(url: str) -> tuple[str, ...]:
    """Async wrapper around ``validate_outbound_url``."""
    return await asyncio.to_thread(validate_outbound_url, url)


def _origin_of(url: str, allow_userinfo: bool = False) -> tuple[str, str, int] | None:
    try:
        parsed = httpx.URL(url)
        host = parsed.host
    except (httpx.InvalidURL, TypeError, ValueError):
        return None
    if parsed.scheme not in _DEFAULT_PORTS or not host or parsed.port == 0:
        return None
    if not allow_userinfo and parsed.userinfo:
        return None
    return parsed.scheme, host, parsed.port if parsed.port is not None else _DEFAULT_PORTS[parsed.scheme]


def assert_same_origin(candidate_url: str, expected_url: str) -> None:
    """Verify ``candidate_url`` shares scheme, host, and port with ``expected_url``.

    Use when an upstream API returns a URL meant for follow-up requests
    (e.g. an async-job polling URL that will be hit with the operator's
    API key in the headers). The upstream is trusted because the operator
    configured ``api_base``, but the URL it hands back must actually point
    back at the same origin or we'd be blindly forwarding credentials
    wherever the upstream told us to.

    Hostnames are compared case-insensitively. Default ports are made
    explicit (HTTP→80, HTTPS→443) so ``https://api.example.com:443/...``
    and ``https://api.example.com/...`` are treated as the same origin.

    Error messages identify *which* component mismatched but never echo
    the operator's ``expected`` host or the candidate's hostname back to
    the caller — in the SSRF threat model the caller is the attacker,
    and reflecting host info would be a secondary leak of operator
    infrastructure details.
    """
    candidate = urlparse(candidate_url)
    expected = urlparse(expected_url)

    if candidate.scheme not in _ALLOWED_SCHEMES:
        raise SSRFError("URL scheme is not allowed")

    if candidate.scheme != expected.scheme:
        raise SSRFError("Origin mismatch on scheme")

    candidate_host = _normalize_host(candidate.hostname or "")
    expected_host = _normalize_host(expected.hostname or "")
    if not candidate_host or candidate_host != expected_host:
        raise SSRFError("Origin mismatch on host")

    default_port = 443 if candidate.scheme == "https" else 80
    candidate_port = candidate.port if candidate.port is not None else default_port
    expected_port = expected.port if expected.port is not None else default_port
    if candidate_port != expected_port:
        raise SSRFError("Origin mismatch on port")


_MAX_REDIRECTS = 10


@functools.cache
def _warn_validation_bypass_once() -> None:
    """Loud one-time warning when the SSRF validation bypass is active.

    ``litellm.user_url_validation = False`` turns every safe-fetch helper
    into an unrestricted fetch. That is an operator decision, but it must
    never be silent: any process where the bypass fires logs this once so
    the posture is visible in the logs of the deployment that opted out.
    """
    from litellm._logging import verbose_proxy_logger

    verbose_proxy_logger.warning(
        "litellm.user_url_validation is False: safe_get/async_safe_get/async_safe_post "
        "are fetching user-supplied URLs WITHOUT SSRF destination checks. Any "
        "request-influenced URL (including redirect targets) can reach internal "
        "services and cloud metadata endpoints. Re-enable validation unless this "
        "was an explicit operator decision."
    )


def _extract_redirect_url(response: Any, request_url: str) -> str:
    """Extract and resolve the redirect target from a response's Location header."""
    location = response.headers.get("location")
    if not isinstance(location, str) or not location:
        raise SSRFError("Redirect response has no Location header")
    # Resolve relative URLs against the request URL
    return str(httpx.URL(request_url).join(location))


def safe_get(client: Any, url: str, **kwargs: Any) -> Any:
    """
    Fetch a user-supplied URL with SSRF protection on every redirect hop.

    Validates the initial URL and each redirect target before making the
    request. No DNS rebinding (resolve-and-rewrite). No redirect bypass
    (each hop validated). No breaking change for legitimate CDN redirects.

    When ``litellm.user_url_validation`` is False, validation is bypassed:
    the fetch goes straight to the client with no destination checks. The
    bypass is an explicit operator decision and is logged loudly (once per
    process); redirects are NOT followed through it, so a bypassed fetch
    cannot be turned into an internal-destination fetch by a redirect.

    Args:
        client: An httpx.Client (sync).
        url: The user-supplied URL.
        **kwargs: Additional kwargs passed to client.get().

    Returns:
        The final httpx.Response.
    """
    if not getattr(litellm, "user_url_validation", True):
        _warn_validation_bypass_once()
        kwargs.pop("follow_redirects", None)
        return client.get(url, follow_redirects=False, **kwargs)
    kwargs.pop("follow_redirects", None)
    caller_headers = kwargs.pop("headers", {})
    for _ in range(_MAX_REDIRECTS):
        validated_url, original_host = validate_url(url)
        response = client.get(
            validated_url,
            headers={**caller_headers, "Host": original_host},
            follow_redirects=False,
            **kwargs,
        )
        if not response.is_redirect:
            return response
        # Resolve the next hop against the ORIGINAL (pre-rewrite) URL so
        # relative Location headers keep the original hostname.
        url = _extract_redirect_url(response, url)
    raise SSRFError("Too many redirects")


async def async_safe_post(client: Any, url: str, **kwargs: Any) -> Any:
    """POST a caller-influenced URL with the same SSRF validation as safe_get.

    Resolves the hostname once, checks it against the blocked networks, and
    connects to the validated IP with the original hostname in the Host
    header. Redirects are not followed: a token or registration endpoint that
    answers with a redirect is surfaced to the caller instead of being
    auto-followed, so every hop the proxy talks to has been validated.

    Accepts either an httpx.AsyncClient or a LiteLLM AsyncHTTPHandler (whose
    ``post`` method does not accept ``follow_redirects``); a handler is
    unwrapped to its underlying httpx.AsyncClient so the no-redirect policy
    is always enforced.

    Args:
        client: An httpx.AsyncClient or AsyncHTTPHandler.
        url: The URL to POST to.
        **kwargs: Additional kwargs passed to client.post().

    Returns:
        The httpx.Response.
    """
    http_client = getattr(client, "client", client)
    if not getattr(litellm, "user_url_validation", True):
        _warn_validation_bypass_once()
        kwargs.pop("follow_redirects", None)
        return await http_client.post(url, follow_redirects=False, **kwargs)
    kwargs.pop("follow_redirects", None)
    caller_headers = kwargs.pop("headers", {})
    validated_url, original_host = await asyncio.to_thread(validate_url, url)
    return await http_client.post(
        validated_url,
        headers={**caller_headers, "Host": original_host},
        follow_redirects=False,
        **kwargs,
    )


async def async_safe_get(client: Any, url: str, **kwargs: Any) -> Any:
    """Async version of safe_get."""
    if not getattr(litellm, "user_url_validation", True):
        _warn_validation_bypass_once()
        kwargs.pop("follow_redirects", None)
        return await client.get(url, follow_redirects=False, **kwargs)
    kwargs.pop("follow_redirects", None)
    caller_headers = kwargs.pop("headers", {})
    for _ in range(_MAX_REDIRECTS):
        validated_url, original_host = await asyncio.to_thread(validate_url, url)
        response = await client.get(
            validated_url,
            headers={**caller_headers, "Host": original_host},
            follow_redirects=False,
            **kwargs,
        )
        if not response.is_redirect:
            return response
        # Resolve the next hop against the ORIGINAL (pre-rewrite) URL so
        # relative Location headers keep the original hostname.
        url = _extract_redirect_url(response, url)
    raise SSRFError("Too many redirects")
