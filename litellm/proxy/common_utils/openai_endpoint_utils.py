"""
Contains utils used by OpenAI compatible endpoints
"""

from typing import Final
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import Request
from pydantic import TypeAdapter

from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)

SENSITIVE_DATA_MASKER: Final = SensitiveDataMasker()
_REQUEST_BODY_ADAPTER: Final = TypeAdapter(dict[str, object])

# Dropped from every model/info payload, for every caller.
_CREDENTIAL_KEYS: Final = frozenset(
    {
        "api_key",
        "client_secret",
        "vertex_credentials",
        "vertex_ai_credentials",
        "aws_access_key_id",
        "aws_secret_access_key",
        "azure_ad_token",
        "configurable_clientside_auth_params",
    }
)

# Not credentials, but they reveal deployment topology (internal endpoints, cloud identities, buckets, router
# config). Dropped unless the caller may see topology (see keep_infra_metadata).
_INFRA_METADATA_KEYS: Final = frozenset(
    {
        "api_base",
        "base_url",
        "aws_role_name",
        "aws_bedrock_runtime_endpoint",
        "aws_bedrock_project_id",
        "vertex_project",
        "use_vertex_project_id",
        "s3_bucket_name",
        "s3_encryption_key_id",
        "gcs_bucket_name",
        "auto_router_config_path",
        "auto_router_config",
        "complexity_router_config",
        "adaptive_router_config",
        "quality_router_config",
        "configurable_clients",
    }
)

_URL_VALUED_INFRA_KEYS: Final = frozenset({"api_base", "base_url", "aws_bedrock_runtime_endpoint"})

# A query parameter whose lowercased name contains any of these carries a credential.
_CREDENTIAL_QUERY_PARAM_TOKENS: Final = ("key", "token", "password", "secret", "signature", "sig", "sas")


def sanitize_url_credentials(url: str) -> str:
    """The URL without userinfo (user:password@) and without credential-valued query parameters. A value that is
    not an absolute URL is returned as it is."""
    try:
        parts: Final = urlsplit(url)
        port: Final = parts.port
    except ValueError:
        return url
    if not parts.scheme or not parts.netloc:
        return url
    host: Final = parts.hostname or ""
    bracketed: Final = f"[{host}]" if ":" in host else host
    netloc: Final = bracketed if port is None else f"{bracketed}:{port}"
    query: Final = urlencode(
        [
            (name, value)
            for name, value in parse_qsl(parts.query, keep_blank_values=True)
            if not any(token in name.lower() for token in _CREDENTIAL_QUERY_PARAM_TOKENS)
        ]
    )
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def remove_sensitive_info_from_deployment(
    deployment_dict: dict,
    excluded_keys: set[str] | None = None,
    keep_infra_metadata: bool = False,
) -> dict[str, object]:
    """
    Removes sensitive information from a deployment dictionary.

    Credential keys are dropped for every caller, and other values that look sensitive are masked. Infra
    metadata keys (endpoint URLs, cloud role/project ids, bucket names, router config) are dropped too, unless
    keep_infra_metadata is set. Kept URL-valued fields lose embedded userinfo and credential query parameters.

    Args:
        deployment_dict (dict): The deployment dictionary to remove sensitive information from.
        excluded_keys (Optional[Set[str]]): Set of keys that should not be masked (exact match).
        keep_infra_metadata: Keep the infra metadata keys. The caller must have checked that the requester may
            see deployment topology; this function does not.

    Returns:
        dict: The modified deployment dictionary with sensitive information removed.
    """
    params: Final = deployment_dict["litellm_params"]
    for key in _CREDENTIAL_KEYS if keep_infra_metadata else _CREDENTIAL_KEYS | _INFRA_METADATA_KEYS:
        params.pop(key, None)
    if keep_infra_metadata:
        for key in _URL_VALUED_INFRA_KEYS & params.keys():
            if isinstance(value := params[key], str):
                params[key] = sanitize_url_credentials(value)

    # Rate-limit config fields must never be masked — they are integers, not credentials.
    # The field names contain "key" which matches the masker's sensitive pattern, so we
    # explicitly exclude them here rather than widening the global non_sensitive_overrides.
    _rate_limit_config_keys: Final = {
        "default_api_key_tpm_limit",
        "default_api_key_rpm_limit",
    }
    _excluded: Final = (excluded_keys or set()) | _rate_limit_config_keys

    deployment_dict["litellm_params"] = SENSITIVE_DATA_MASKER.mask_dict(
        deployment_dict["litellm_params"], excluded_keys=_excluded
    )

    return deployment_dict


async def get_custom_llm_provider_from_request_body(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request body

    Safely reads the request body
    """
    request_body: Final = _REQUEST_BODY_ADAPTER.validate_python(await read_request_body(request=request) or {})
    if "custom_llm_provider" in request_body:
        provider: Final = request_body["custom_llm_provider"]
        return None if provider is None else str(provider)
    return None


def get_custom_llm_provider_from_request_query(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request query parameters

    Safely reads the request query parameters
    """
    if "custom_llm_provider" in request.query_params:
        return request.query_params["custom_llm_provider"]
    return None


def get_custom_llm_provider_from_request_headers(request: Request) -> str | None:
    """
    Get the `custom_llm_provider` from the request header `custom-llm-provider`
    """
    if "custom-llm-provider" in request.headers:
        return request.headers["custom-llm-provider"]
    return None
