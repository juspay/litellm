import itertools
import re
from collections.abc import Collection, Iterable, Mapping
from typing import Final, cast

from fastapi import HTTPException, Request, status

from litellm._logging import verbose_proxy_logger
from litellm.proxy._types import (
    MODEL_LIST_ROUTES,
    UI_TEAM_ID,
    CommonProxyErrors,
    KeyManagementRoutes,
    LiteLLM_UserTable,
    LiteLLMRoutes,
    LitellmUserRoles,
    ProxyErrorTypes,
    ProxyException,
    UserAPIKeyAuth,
)
from litellm.rust_bridge._native import (
    auth_allowed_routes_grant,
    auth_first_denied_route,
    auth_jwt_team_routes_grant,
    auth_route_matches_denied,
    auth_route_matches_prefix,
    auth_route_matches_wildcard,
)
from litellm.types.proxy.auth.user_roles import INTERNAL_USER_VIEW_ONLY_ROLES

from .auth_checks_organization import (  # noqa: F401  # legacy module exports
    _user_is_org_admin,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    user_is_org_admin,
)

# Management write routes denied to PROXY_ADMIN_VIEW_ONLY. Adding a new write
# endpoint to a management router REQUIRES adding it here too — the surrounding
# check falls through to "allow" if the route is not matched, which previously
# let view-only admins call /team/block, /team/unblock, /key/bulk_update, etc.
_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES: Final = frozenset(
    [
        # user
        "/user/new",
        "/management/v1/users/bulk",
        "/management/v1/users/bulk_delete",
        "/user/bulk_update",
        "/user/update/batch",
        "/concurrent_request_logs/reset_mpr",
        # team
        "/team/new",
        "/management/v1/teams/{team_id}/members/bulk_delete",
        "/management/v1/teams/{team_id}/members/bulk_update",
        "/team/update",
        "/team/delete",
        "/team/block",
        "/team/unblock",
        "/team/permissions_update",
        "/team/permissions_bulk_update",
        # model
        "/model/new",
        "/model/update",
        "/model/delete",
        # JWT key mapping
        "/jwt/key/mapping/new",
        "/jwt/key/mapping/update",
        "/jwt/key/mapping/delete",
        "/model/block",
        "/model/unblock",
        "/team/model/add",
        "/team/model/delete",
        # key management — keep in sync with KeyManagementRoutes write entries
        KeyManagementRoutes.KEY_GENERATE.value,
        KeyManagementRoutes.KEY_UPDATE.value,
        KeyManagementRoutes.KEY_DELETE.value,
        KeyManagementRoutes.KEY_REGENERATE.value,
        KeyManagementRoutes.KEY_GENERATE_SERVICE_ACCOUNT.value,
        KeyManagementRoutes.KEY_BLOCK.value,
        KeyManagementRoutes.KEY_UNBLOCK.value,
        KeyManagementRoutes.KEY_BULK_UPDATE.value,
        KeyManagementRoutes.TEAM_KEY_BULK_UPDATE.value,
    ]
)

# Suffixes for `/key/{key_id}/...` path-parameterized write routes that the
# enum templates with `{key_id}`. The blocklist above can't match templated
# paths directly because the request route carries the resolved key id.
_PROXY_ADMIN_VIEW_ONLY_BLOCKED_KEY_SUFFIXES: Final = ("/regenerate", "/reset_spend")
# Write routes whose path ends in a parameter-free action, blocked for PROXY_ADMIN_VIEW_ONLY on any method (fork #280).
_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTE_SUFFIXES: Final = (
    "/service-account/request-rotation",
    "/service-account/approve",
    "/service-account/reject",
    "/token",
    "/register",
)

_LLM_API_ROUTE_GROUPS: Final = frozenset(("llm_api_routes", "llm_api_routes_without_mcp"))
_EU_JEV_DECISION_ROUTE: Final = "/eu_jev/v1/systemone"
_AUTH_ENFORCED_PASS_THROUGH_ROUTE_GROUPS: Final = frozenset(("openai_routes", *_LLM_API_ROUTE_GROUPS))

# Writes that only touch the caller's own credential row (BYOK connections and
# per-user MCP credentials). Method-scoped because the generic credential CRUD
# handlers share these paths: the route check cannot admit PATCH/DELETE on a
# name like "user_connections" without also opening the admin CRUD handlers.
_SELF_SCOPED_CREDENTIAL_ROUTES: Final = (
    ("GET", "/credentials/user_connections"),
    ("POST", "/credentials/{credential_name:path}/user_connection/start"),
    ("POST", "/credentials/{credential_name:path}/user_connection/poll"),
    ("DELETE", "/credentials/{credential_name:path}/user_connection"),
    ("POST", "/v1/mcp/server/oauth/{server_id}/register"),
    ("POST", "/v1/mcp/server/{server_id}/oauth-user-credential"),
    ("DELETE", "/v1/mcp/server/{server_id}/oauth-user-credential"),
    ("POST", "/v1/mcp/server/{server_id}/user-credential"),
    ("DELETE", "/v1/mcp/server/{server_id}/user-credential"),
    ("POST", "/v1/mcp/server/{server_id}/user-env-vars"),
    ("DELETE", "/v1/mcp/server/{server_id}/user-env-vars"),
)


_QUEUED_INFERENCE_ROUTES: Final = frozenset({"/queue/chat/completions"})

_UNBILLED_ROUTES: Final[frozenset[str]] = frozenset(
    {
        *MODEL_LIST_ROUTES,
        "/utils/token_counter",
        "/utils/transform_request",
        "/responses/input_tokens",
        "/v1/responses/input_tokens",
        "/openai/v1/responses/input_tokens",
    }
)
_TOKEN_COUNTING_SEGMENTS: Final[frozenset[str]] = frozenset({"count_tokens", "count-tokens"})
_TOKEN_COUNTING_ACTION: Final = "countTokens"


_PROXY_CREDENTIAL_PASS_THROUGH_ROUTES: Final = ("/watsonx", "/langfuse")


def is_proxy_credential_pass_through_route(route: str) -> bool:
    return any(route == prefix or route.startswith(prefix + "/") for prefix in _PROXY_CREDENTIAL_PASS_THROUGH_ROUTES)


def _allowed_passthrough_routes(metadata: Mapping[str, object] | None) -> object:
    return (metadata or {}).get("allowed_passthrough_routes")


class RouteChecks:
    @staticmethod
    def check_route_enabled(route: str) -> None:
        try:
            from litellm_enterprise.proxy.auth.route_checks import EnterpriseRouteChecks

            EnterpriseRouteChecks.should_call_route(route=route)
        except HTTPException as e:
            raise e
        except Exception:
            pass

    @staticmethod
    def should_call_route(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ):
        """
        Check if management route is disabled and raise exception
        """
        RouteChecks.check_route_enabled(route)
        # Check if Virtual Key is allowed to call the route - Applies to all Roles
        RouteChecks.is_virtual_key_allowed_to_call_route(route=route, valid_token=valid_token, request=request)
        return True

    @staticmethod
    def is_virtual_key_allowed_to_call_route(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> bool:
        """
        Raises Exception if Virtual Key is not allowed to call the route
        """
        if route in LiteLLMRoutes.own_spend_log_routes.value and not RouteChecks._password_reset_required(valid_token):
            return True
        return RouteChecks.assert_key_allowed_routes_grant(route=route, valid_token=valid_token, request=request)

    @staticmethod
    def _password_reset_required(valid_token: UserAPIKeyAuth) -> bool:
        return valid_token.metadata.get("password_reset_required") is True

    @staticmethod
    def key_allowed_routes_grant(route: str, valid_token: UserAPIKeyAuth) -> bool:
        try:
            return RouteChecks.assert_key_allowed_routes_grant(route=route, valid_token=valid_token)
        except HTTPException:
            return False

    @staticmethod
    def assert_key_allowed_routes_grant(
        route: str,
        valid_token: UserAPIKeyAuth,
        request: Request | None = None,
    ) -> bool:

        # Only check if valid_token.allowed_routes is set and is a list with at least one item
        if valid_token.allowed_routes is None:
            return True
        if not isinstance(valid_token.allowed_routes, list):
            return True
        if len(valid_token.allowed_routes) == 0:
            return True

        denied_auth_enforced_pass_through_route = False

        # explicit check for allowed routes (exact match or prefix match)
        for allowed_route in valid_token.allowed_routes:
            if RouteChecks._route_matches_allowed_route(route=route, allowed_route=allowed_route):
                return True

        ## check if 'allowed_route' is a field name in LiteLLMRoutes
        if any(allowed_route in LiteLLMRoutes._member_names_ for allowed_route in valid_token.allowed_routes):
            for allowed_route in valid_token.allowed_routes:
                if allowed_route in LiteLLMRoutes._member_names_:
                    if RouteChecks.check_route_access(
                        route=route,
                        allowed_routes=LiteLLMRoutes[allowed_route].value,
                    ):
                        if (
                            allowed_route in _AUTH_ENFORCED_PASS_THROUGH_ROUTE_GROUPS
                            and RouteChecks.is_auth_enforced_pass_through_route(
                                route=route,
                                method=RouteChecks.get_request_method(request=request),
                            )
                        ):
                            if RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token):
                                return True
                            denied_auth_enforced_pass_through_route = True
                        else:
                            return True

                    ################################################
                    #  For llm_api_routes, also check registered pass-through endpoints
                    ################################################
                    if allowed_route in _LLM_API_ROUTE_GROUPS:
                        if route == "/auto_router/session" and RouteChecks.get_request_method(request) == "GET":
                            return True

                        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
                            InitPassThroughEndpointHelpers,
                        )

                        if InitPassThroughEndpointHelpers.is_registered_pass_through_route(route=route):
                            if RouteChecks.is_auth_enforced_pass_through_route(
                                route=route,
                                method=RouteChecks.get_request_method(request=request),
                            ):
                                if RouteChecks.check_passthrough_route_access(
                                    route=route, user_api_key_dict=valid_token
                                ):
                                    return True
                                denied_auth_enforced_pass_through_route = True
                            else:
                                return True

                        # Method-aware carve-out: allow GET on the two
                        # read-only MCP-server discovery endpoints
                        # (`/v1/mcp/server` and `/v1/mcp/server/{server_id}`)
                        # so virtual keys with allowed_routes=["llm_api_routes"]
                        # can list/inspect MCP servers. The GET handlers in
                        # mcp_management_endpoints.py sanitize the response
                        # for restricted virtual keys (stripping url,
                        # headers, env, credentials). POST/PUT/DELETE on
                        # these paths are admin-only management writes and
                        # are intentionally not covered.
                        if allowed_route == "llm_api_routes" and RouteChecks._is_get_mcp_server_discovery_route(
                            route=route, request=request
                        ):
                            return True

                        # Agent registry CRUD moved from llm_api_routes into
                        # management_routes so DISABLE_LLM_API_ENDPOINTS stops
                        # blocking it. Keys configured with
                        # allowed_routes=["llm_api_routes"] before that split
                        # could reach these paths, so keep them reachable here;
                        # the handlers in agent_endpoints/endpoints.py still
                        # enforce proxy-admin on writes and scope reads by role.
                        if allowed_route == "llm_api_routes" and RouteChecks.check_route_access(
                            route=route,
                            allowed_routes=LiteLLMRoutes.agent_management_routes.value,
                        ):
                            return True

        # check if wildcard pattern is allowed
        for allowed_route in valid_token.allowed_routes:
            if RouteChecks.route_matches_wildcard_pattern(route=route, pattern=allowed_route):
                return True

        if denied_auth_enforced_pass_through_route:
            raise RouteChecks._auth_pass_through_denied_exception(route=route)

        if RouteChecks._password_reset_required(valid_token):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "This account's password must be changed before the session can be used: "
                    "it was either found in a known data breach or set by an admin. "
                    "Change it via POST /user/password/change (UI: /ui/change-password), then log in again."
                ),
            )

        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Virtual key is not allowed to call this route. Only allowed to call routes: {valid_token.allowed_routes}. Tried to call route: {route}",
        )

    @staticmethod
    def _mask_user_id(user_id: str) -> str:
        """
        Mask user_id to prevent leaking sensitive information in error messages

        Args:
            user_id (str): The user_id to mask

        Returns:
            str: Masked user_id showing only first 2 and last 2 characters
        """
        from litellm.litellm_core_utils.sensitive_data_masker import SensitiveDataMasker

        if not user_id or len(user_id) <= 4:
            return "***"

        # Use SensitiveDataMasker with custom configuration for user_id
        masker: Final = SensitiveDataMasker(visible_prefix=6, visible_suffix=2, mask_char="*")

        return masker.mask_value(user_id)

    @staticmethod
    def _raise_admin_only_route_exception(
        user_obj: LiteLLM_UserTable | None,
        route: str,
    ) -> None:
        """
        Raise exception for routes that require proxy admin access

        Args:
            user_obj (Optional[LiteLLM_UserTable]): The user object
            route (str): The route being accessed

        Raises:
            ProxyException: 401 with user role and masked user_id information
        """
        user_role = "unknown"
        user_id = "unknown"
        if user_obj is not None:
            user_role = user_obj.user_role or "unknown"
            user_id = user_obj.user_id or "unknown"

        masked_user_id: Final = RouteChecks._mask_user_id(user_id)
        raise ProxyException(
            message=(
                "Authentication Error, Only proxy admin can be used to generate, delete, update info for new "
                f"keys/users/teams. Route={route}. Your role={user_role}. Your user_id={masked_user_id}"
            ),
            type=ProxyErrorTypes.auth_error,
            param=None,
            code=status.HTTP_401_UNAUTHORIZED,
        )

    @staticmethod
    def non_proxy_admin_allowed_routes_check(
        user_obj: LiteLLM_UserTable | None,
        _user_role: LitellmUserRoles | None,
        route: str,
        request: Request,
        valid_token: UserAPIKeyAuth,
        request_data: Mapping[str, object],
    ):
        """
        Checks if Non Proxy Admin User is allowed to access the route
        """

        # Check user has defined custom admin routes
        RouteChecks.custom_admin_only_route_check(
            route=route,
        )

        if RouteChecks.is_auth_enforced_pass_through_route(
            route=route,
            method=RouteChecks.get_request_method(request=request),
        ):
            RouteChecks._require_auth_pass_through_access(
                route=route,
                valid_token=valid_token,
                jwt_team_allowed_routes=RouteChecks._jwt_team_allowed_routes(valid_token=valid_token),
            )
        elif RouteChecks.is_llm_api_route(route=route):
            pass
        elif RouteChecks.is_info_route(route=route):
            # check if user allowed to call an info route
            if route == "/key/info":
                # handled by function itself
                pass
            elif route == "/user/info":
                # check if user can access this route
                query_params: Final = request.query_params
                user_id: Final = query_params.get("user_id")
                verbose_proxy_logger.debug("user_id: %s & valid_token.user_id: %s", user_id, valid_token.user_id)
                if (
                    user_id
                    and user_id != valid_token.user_id
                    and _user_role != LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value
                ):
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"key not allowed to access this user's info. user_id={user_id}, key's user_id={valid_token.user_id}",
                    )
            elif route == "/v2/user/info":
                # handled by the endpoint itself (full RBAC in handler)
                pass
            elif route == "/model/info":
                # /model/info just shows models user has access to
                pass
            elif route == "/team/info":
                pass  # handled by function itself
        elif (
            route in LiteLLMRoutes.global_spend_tracking_routes.value
            and getattr(valid_token, "permissions", None) is not None
            and "get_spend_routes" in getattr(valid_token, "permissions", [])
        ):
            pass
        elif route == "/lens" or route.startswith("/lens/"):
            pass  # Lens authorizes the delegated role, including its POST-based read endpoints.
        elif _user_role == LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY.value:
            RouteChecks._check_proxy_admin_viewer_access(
                route=route,
                _user_role=_user_role,
                request_data=request_data,
                request=request,
            )
        elif (
            _user_role == LitellmUserRoles.INTERNAL_USER.value
            and (
                RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.internal_user_routes.value)
                or RouteChecks.is_self_scoped_credential_route(route=route, request=request)
            )
            or user_is_org_admin(request_data=request_data, user_object=user_obj)
            and RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.org_admin_allowed_routes.value)
            or _user_role in INTERNAL_USER_VIEW_ONLY_ROLES
            and RouteChecks.check_route_access(
                route=route,
                allowed_routes=LiteLLMRoutes.internal_user_view_only_routes.value,
            )
            or RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.self_managed_routes.value)
        ):
            pass
        elif route.startswith("/v1/mcp/") or route.startswith("/mcp-rest/"):
            pass  # authN/authZ handled by api itself
        elif RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token) or (
            valid_token.is_team_service_account
            and RouteChecks.check_route_access(
                route=route, allowed_routes=LiteLLMRoutes.team_service_account_key_routes.value
            )
        ):
            pass
        elif valid_token.allowed_routes is not None:
            # check if route is in allowed_routes (exact match or prefix match)
            route_allowed = False
            for allowed_route in valid_token.allowed_routes:
                if RouteChecks._route_matches_allowed_route(route=route, allowed_route=allowed_route):
                    route_allowed = True
                    break

                if RouteChecks.route_matches_wildcard_pattern(route=route, pattern=allowed_route):
                    route_allowed = True
                    break

            if not route_allowed:
                RouteChecks._raise_admin_only_route_exception(user_obj=user_obj, route=route)
        else:
            RouteChecks._raise_admin_only_route_exception(user_obj=user_obj, route=route)

    @staticmethod
    def custom_admin_only_route_check(route: str):
        from litellm.proxy.proxy_server import general_settings, premium_user

        if "admin_only_routes" in general_settings:
            if premium_user is not True:
                verbose_proxy_logger.error(
                    "Trying to use 'admin_only_routes' this is an Enterprise only feature. %s",
                    CommonProxyErrors.not_premium_user.value,
                )
                return
            if route in general_settings["admin_only_routes"]:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"user not allowed to access this route. Route={route} is an admin only route",
                )

    @staticmethod
    def is_allowed_on_proxy(route: str) -> bool:
        from litellm.proxy.proxy_server import general_settings, premium_user

        if "allowed_routes" not in general_settings:
            return True
        if premium_user is not True:
            verbose_proxy_logger.error(
                "Trying to set allowed_routes. This is an Enterprise feature. %s",
                CommonProxyErrors.not_premium_user.value,
            )
        return route in general_settings["allowed_routes"]

    @staticmethod
    def is_unbilled_route(route: str) -> bool:
        segment: Final = route.rsplit("/", 1)[-1]
        return (
            route in _UNBILLED_ROUTES
            or segment.partition(":")[0] in _TOKEN_COUNTING_SEGMENTS
            or segment.endswith(f":{_TOKEN_COUNTING_ACTION}")
        )

    @staticmethod
    def runs_inference_checks(route: str) -> bool:
        return route in _QUEUED_INFERENCE_ROUTES or RouteChecks.is_llm_api_route(route=route)

    @staticmethod
    def is_llm_api_route(route: str) -> bool:
        """
        Helper to checks if provided route is an OpenAI route


        Returns:
            - True: if route is an OpenAI route
            - False: if route is not an OpenAI route
        """
        # Ensure route is a string before performing checks
        if not isinstance(route, str):
            return False

        if route in LiteLLMRoutes.openai_routes.value:
            return True

        if route in LiteLLMRoutes.anthropic_routes.value:
            return True

        if route in LiteLLMRoutes.google_routes.value:
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.mcp_inference_routes.value):
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.agent_inference_routes.value):
            return True

        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.litellm_native_routes.value):
            return True

        # fuzzy match routes like "/v1/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        # Check for routes with placeholders or wildcard patterns
        for openai_route in LiteLLMRoutes.openai_routes.value:
            # Replace placeholders with regex pattern
            # placeholders are written as "/threads/{thread_id}"
            if "{" in openai_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=openai_route):
                    return True
            # Check for wildcard patterns like "/containers/*"
            if RouteChecks.is_wildcard_pattern(pattern=openai_route):
                if RouteChecks.route_matches_wildcard_pattern(route=route, pattern=openai_route):
                    return True

        # Check for Google routes with placeholders like "/v1beta/models/{model_name}:generateContent"
        for google_route in LiteLLMRoutes.google_routes.value:
            if "{" in google_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=google_route):
                    return True

        # Check for Anthropic routes with placeholders
        for anthropic_route in LiteLLMRoutes.anthropic_routes.value:
            if "{" in anthropic_route:
                if RouteChecks._route_matches_pattern(route=route, pattern=anthropic_route):
                    return True

        if RouteChecks._is_azure_openai_route(route=route):
            return True

        for _llm_passthrough_route in LiteLLMRoutes.mapped_pass_through_routes.value:
            if route == _llm_passthrough_route or route.startswith(_llm_passthrough_route + "/"):
                return True
        return RouteChecks.is_builtin_eu_jev_decision_route(route=route)

    @staticmethod
    def is_builtin_eu_jev_decision_route(route: str) -> bool:
        if route.rstrip("/") != _EU_JEV_DECISION_ROUTE:
            return False
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass_through_endpoints imports the auth stack
            InitPassThroughEndpointHelpers,
        )

        return not InitPassThroughEndpointHelpers.has_configured_route_ignoring_trailing_slash(
            route=_EU_JEV_DECISION_ROUTE
        )

    @staticmethod
    def _is_get_mcp_server_discovery_route(route: str, request: Request | None) -> bool:
        """
        Returns True if `request` is a GET against one of the two read-only
        MCP-server discovery paths:

        - GET `/v1/mcp/server`               (list)
        - GET `/v1/mcp/server/{server_id}`   (single server, single segment)

        Multi-segment paths (`/v1/mcp/server/{id}/approve`, etc.) and any
        non-GET method return False, so admin-only management writes on the
        same path prefix are not reachable through this carve-out.
        """
        if request is None or request.method.upper() != "GET":
            return False
        if route == "/v1/mcp/server":
            return True
        prefix: Final = "/v1/mcp/server/"
        if not route.startswith(prefix):
            return False
        remainder: Final = route[len(prefix) :]
        return bool(remainder) and "/" not in remainder

    @staticmethod
    def is_management_route(route: str) -> bool:
        """
        Check if route is a management route
        """
        return RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.management_routes.value)

    @staticmethod
    def is_info_route(route: str) -> bool:
        """
        Check if route is an info route
        """
        return route in LiteLLMRoutes.info_routes.value

    @staticmethod
    def is_dashboard_session_info_route(route: str, team_id: str | None) -> bool:
        """
        Check if an Admin UI session key is calling an info route the dashboard polls in the background
        """
        return team_id == UI_TEAM_ID and RouteChecks.is_info_route(route)

    @staticmethod
    def _is_azure_openai_route(route: str) -> bool:
        """
        Check if route is a route from AzureOpenAI SDK client

        eg.
        route='/openai/deployments/vertex_ai/gemini-1.5-flash/chat/completions'
        """
        # Ensure route is a string before attempting regex matching
        if not isinstance(route, str):
            return False
        # Add support for deployment and engine model paths
        deployment_pattern: Final = r"^/openai/deployments/[^/]+/[^/]+/chat/completions$"
        engine_pattern: Final = r"^/engines/[^/]+/chat/completions$"

        if re.match(deployment_pattern, route) or re.match(engine_pattern, route):
            return True
        return False

    @staticmethod
    def _route_matches_pattern(route: str, pattern: str) -> bool:
        """
        Check if route matches the pattern placed in proxy/_types.py

        Example:
        - pattern: "/threads/{thread_id}"
        - route: "/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        - returns: True


        - pattern: "/key/{token_id}/regenerate"
        - route: "/key/regenerate/82akk800000000jjsk"
        - returns: False, pattern is "/key/{token_id}/regenerate"
        """
        # Ensure route is a string before attempting regex matching
        if not isinstance(route, str):
            return False

        def _placeholder_to_regex(match: re.Match[str]) -> str:
            placeholder: Final = match.group(0).strip("{}")
            if not placeholder.endswith(":path"):
                return r"[^/]+"
            # A ":path" placeholder takes whatever the router's own path
            # converter takes, slashes and colons alike, so an id spelled with
            # either (or both) still matches the template it was mounted under.
            #
            # Before a ":" literal of the template's own (the Google routes end
            # in ":generateContent" and friends) the value may also be empty,
            # since those routes then take the model from the body. The "$"
            # anchor below keeps that suffix from matching a different verb.
            #
            # "[\s\S]" rather than ".", because "." stops at a newline and the
            # path converter does not: a %0A anywhere in the value would leave
            # the route unmatched here while still reaching the handler, which
            # turns this gate into a bypass for the lists built on it.
            return r"[\s\S]*" if ":" in match.string[match.end() :] else r"[\s\S]+"

        pattern = re.sub(r"\{[^}]+\}", _placeholder_to_regex, pattern)
        # Anchor the pattern to match the entire string
        pattern = f"^{pattern}$"
        if re.match(pattern, route):
            return True
        return False

    @staticmethod
    def is_wildcard_pattern(pattern: str) -> bool:
        """
        Check if pattern is a wildcard pattern
        """
        return pattern.endswith("*")

    _is_wildcard_pattern = is_wildcard_pattern

    @staticmethod
    def route_matches_wildcard_pattern(route: str, pattern: str) -> bool:
        """A trailing `*` matches by prefix, anything else exactly."""
        return auth_route_matches_wildcard(route, pattern)

    @staticmethod
    def _route_matches_allowed_route(route: str, allowed_route: str) -> bool:
        """The route itself or anything under it, never a sibling that only shares the prefix."""
        return auth_route_matches_prefix(route, allowed_route)

    @staticmethod
    def check_route_access(route: str, allowed_routes: Collection[str]) -> bool:
        """
        Check if a route has access by checking both exact matches and patterns

        Args:
            route (str): The route to check
            allowed_routes (Sequence): Allowed routes/patterns

        Returns:
            bool: True if route is allowed, False otherwise
        """
        #########################################################
        # exact match route is in allowed_routes
        #########################################################
        if route in allowed_routes:
            return True

        #########################################################
        # wildcard match route is in allowed_routes
        # e.g calling /anthropic/v1/messages is allowed if allowed_routes has /anthropic/*
        #########################################################
        if any(
            RouteChecks.route_matches_wildcard_pattern(route=route, pattern=allowed_route)
            for allowed_route in allowed_routes
            if RouteChecks.is_wildcard_pattern(pattern=allowed_route)
        ):
            return True

        #########################################################
        # pattern match route is in allowed_routes
        # pattern: "/threads/{thread_id}"
        # route: "/threads/thread_49EIN5QF32s4mH20M7GFKdlZ"
        # returns: True
        #########################################################
        if any(  # Check pattern match
            RouteChecks._route_matches_pattern(route=route, pattern=allowed_route) for allowed_route in allowed_routes
        ):
            return True

        return False

    @staticmethod
    def get_request_method(request: Request | None) -> str | None:
        if request is None:
            return None

        try:
            method: Final = cast(  # cast-ok: request.method is str at runtime; tests hand a MagicMock
                object, request.method
            )
        except (AttributeError, KeyError):
            return None
        if not isinstance(method, str):
            return None

        return method.upper()

    _get_request_method = get_request_method

    @staticmethod
    def is_self_scoped_credential_route(route: str, request: Request | None) -> bool:
        method: Final = RouteChecks.get_request_method(request)
        if method is None:
            return False
        return any(
            method == expected_method and RouteChecks.check_route_access(route=route, allowed_routes=(pattern,))
            for expected_method, pattern in _SELF_SCOPED_CREDENTIAL_ROUTES
        )

    @staticmethod
    def is_auth_enforced_pass_through_route(route: str, method: str | None = None) -> bool:
        """
        True for config/DB pass-through endpoints registered with auth=true.

        These routes are injected into ``openai_routes`` for spend/budget hooks but
        must not inherit blanket ``openai_routes`` RBAC; access is gated by
        ``allowed_passthrough_routes`` on the key or team.
        """
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
            InitPassThroughEndpointHelpers,
        )

        if is_proxy_credential_pass_through_route(route):
            return True
        served: Final = list(InitPassThroughEndpointHelpers.registered_pass_through_routes(route=route, method=method))
        checked: Final = (
            served
            if served or method is None or method.upper() != "HEAD"
            else list(InitPassThroughEndpointHelpers.registered_pass_through_routes(route=route, method="GET"))
        )
        return any(route_info.get("auth") is True for route_info in checked)

    @staticmethod
    def _auth_pass_through_denied_exception(route: str) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Key/team not allowed to access passthrough route {route}. "
                "Configure `allowed_passthrough_routes` on the team or key."
            ),
        )

    @staticmethod
    def _route_matches_denied_route(route: str, denied_route: str) -> bool:
        """A `/` entry denies every route, since every route sits under the root."""
        return auth_route_matches_denied(route, denied_route)

    @staticmethod
    def forwarded_pass_through_routes(route: str) -> tuple[str, ...]:
        from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (  # noqa: PLC0415  # pass-through endpoints import this module
            InitPassThroughEndpointHelpers,
        )

        return InitPassThroughEndpointHelpers.forwarded_routes(route)

    @staticmethod
    def matching_denied_passthrough_route(
        route: str, metadata_sources: Iterable[Mapping[str, object] | None]
    ) -> str | None:
        """
        First ``denied_passthrough_routes`` entry across ``metadata_sources`` that matches ``route``.
        Unlike the allowlist (key list, else team list), every source's deny list applies.
        """
        denied_sources: Final = [(metadata or {}).get("denied_passthrough_routes") for metadata in metadata_sources]
        if not any(denied_sources):
            return None
        return auth_first_denied_route(list(RouteChecks.forwarded_pass_through_routes(route)), denied_sources)

    @staticmethod
    def passthrough_route_denied_exception(route: str, denied_route: str) -> HTTPException:
        return HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Key/team denied access to passthrough route {route}. "
                f"Matched `{denied_route}` in `denied_passthrough_routes`."
            ),
        )

    @staticmethod
    def _raise_if_passthrough_route_denied(route: str, valid_token: UserAPIKeyAuth) -> None:
        denied_route: Final = RouteChecks.matching_denied_passthrough_route(
            route=route,
            metadata_sources=(valid_token.metadata, valid_token.team_metadata),
        )
        if denied_route is not None:
            raise RouteChecks.passthrough_route_denied_exception(route=route, denied_route=denied_route)

    @staticmethod
    def jwt_team_routes_grant_pass_through(route: str, team_allowed_routes: Collection[str]) -> bool:
        """
        Explicit paths and trailing-wildcard prefixes grant auth=true pass-through. Blanket grants never do:
        a named route group like ``openai_routes`` is only ever compared as a path, and an entry that names
        no path segment (``*``, ``/*``) is skipped.
        """
        return auth_jwt_team_routes_grant(route, team_allowed_routes)

    @staticmethod
    def _jwt_team_allowed_routes(valid_token: UserAPIKeyAuth) -> Collection[str]:
        """``team_allowed_routes`` for team tokens built by JWT auth; JWT-mapped virtual keys stay key-scoped."""
        if valid_token.jwt_claims is None or valid_token.token is not None or valid_token.team_id is None:
            return ()

        from litellm.proxy.proxy_server import litellm_jwtauth

        return litellm_jwtauth.team_allowed_routes

    @staticmethod
    def _require_auth_pass_through_access(
        route: str,
        valid_token: UserAPIKeyAuth,
        jwt_team_allowed_routes: Collection[str] = (),
    ) -> None:
        """
        Require an explicit grant for auth=true pass-through: ``allowed_passthrough_routes`` on the
        key or team, or an explicit JWT ``team_allowed_routes`` entry. A key or team
        ``denied_passthrough_routes`` match blocks the route even when one of those grants it.
        """
        RouteChecks._raise_if_passthrough_route_denied(route=route, valid_token=valid_token)
        if RouteChecks.check_passthrough_route_access(route=route, user_api_key_dict=valid_token):
            return
        if RouteChecks.jwt_team_routes_grant_pass_through(route=route, team_allowed_routes=jwt_team_allowed_routes):
            return
        raise RouteChecks._auth_pass_through_denied_exception(route=route)

    @staticmethod
    def check_passthrough_route_access(route: str, user_api_key_dict: UserAPIKeyAuth) -> bool:
        """The key's ``allowed_passthrough_routes`` when it lists any, otherwise the team's, matched by prefix."""
        return auth_allowed_routes_grant(
            route,
            key=_allowed_passthrough_routes(user_api_key_dict.metadata),
            team=_allowed_passthrough_routes(user_api_key_dict.team_metadata),
        )

    @staticmethod
    def is_assistants_api_request(request: Request) -> bool:
        """
        Returns True if `thread` or `assistant` is in the request path

        Args:
            request (Request): The request object

        Returns:
            bool: True if `thread` or `assistant` is in the request path, False otherwise
        """
        # Inline import — auth_utils participates in a proxy import cycle.
        from .auth_utils import get_request_route  # noqa: PLC0415

        route: Final = get_request_route(request)
        if "thread" in route or "assistant" in route:
            return True
        return False

    _is_assistants_api_request = is_assistants_api_request

    @staticmethod
    def is_generate_content_route(route: str) -> bool:
        """
        Returns True if this is a google generateContent or streamGenerateContent route

        These routes from google allow passing key=api_key in the query params
        """
        if "generateContent" in route:
            return True
        if "streamGenerateContent" in route:
            return True
        return False

    # HTTP methods that are intrinsically read-only and therefore safe to
    # default-allow for PROXY_ADMIN_VIEW_ONLY. Anything else (POST/PUT/PATCH/
    # DELETE) is treated as a write attempt and goes through the explicit
    # write-allowlist below.
    _SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})

    # Explicit allowlist of the GET routes PROXY_ADMIN_VIEW_ONLY may read, as in the fork (#280, C10.10). Read access is
    # NOT derived from the route table: a route is viewer-readable only if listed here (or in admin_viewer_routes /
    # global_spend_tracking_routes), so a new GET endpoint is denied to the read-only admin until deliberately added.
    # Entries may be exact paths, {param} templates or trailing-* wildcards.
    _ADMIN_VIEWER_ALLOWED_GET_ROUTES: Final = frozenset(
        [
            # fork #280 allowlist (production)
            "/health/latest",
            "/health/history",
            "/health/backlog",
            "/health/drain",
            "/health/readiness",
            "/health/readiness/details",
            "/health/license",
            "/health/liveness",
            "/health/liveliness",
            "/health/shared-status",
            "/model/metrics",
            "/model/metrics/exceptions",
            "/model/metrics/slow_responses",
            "/model/streaming_metrics",
            "/model/settings",
            "/models/{model_id}",
            "/v1/models/{model_id}",
            "/debug/asyncio-tasks",
            "/cache/ping",
            "/cache/settings",
            "/cache/redis/info",
            "/test",
            "/routes",
            "/",
            "/docs/oauth2-redirect",
            "/openapi.json",
            "/redoc",
            "/robots.txt",
            "/get_favicon",
            "/get_image",
            "/get_logo_url",
            "/claude-code/marketplace.json",
            "/claude-code/plugins/{plugin_name}",
            "/litellm/.well-known/litellm-ui-config",
            "/.well-known/litellm-ui-config",
            "/.well-known/jwks.json",
            "/.well-known/openid-configuration",
            "/public/*",
            "/user/dau",
            "/user/wau",
            "/user/mau",
            "/user/daily/activity/aggregated",
            "/user/analytics/leaderboard",
            "/agent/daily/activity",
            "/organization/daily/activity",
            "/customer/daily/activity",
            "/end_user/daily/activity",
            "/end_user/info",
            "/end_user/list",
            "/tag/dau",
            "/tag/distinct",
            "/tag/mau",
            "/tag/wau",
            "/tag/summary",
            "/tag/user-agent/per-user-analytics",
            "/spend/logs/error_stats",
            "/spend/logs/failure_logs_analytics_paginated",
            "/global/all_end_users",
            "/global/activity/exceptions",
            "/global/activity/exceptions/deployment",
            "/project/info",
            "/project/list",
            "/organization/info",
            "/access_group/list",
            "/access_group/{access_group}/info",
            "/v1/access_group",
            "/v1/access_group/{access_group_id}",
            "/v1/unified_access_group",
            "/v1/unified_access_group/{access_group_id}",
            "/jwt/key/mapping/info",
            "/jwt/key/mapping/list",
            "/service-account/list",
            "/bench/run/list",
            "/prompts/list",
            "/prompts/{prompt_id}",
            "/prompts/{prompt_id}/info",
            "/prompts/{prompt_id}/versions",
            "/fine_tuning/jobs/{fine_tuning_job_id:path}",
            "/v1/fine_tuning/jobs/{fine_tuning_job_id:path}",
            "/settings",
            "/router/settings",
            "/router/fields",
            "/adaptive_router/state",
            "/cloudzero/settings",
            "/vantage/settings",
            "/email/event_settings",
            "/config/cost_discount_config",
            "/config/cost_margin_config",
            "/get/allowed_ips",
            "/get/default_team_settings",
            "/get/internal_user_settings",
            "/get/sso_settings",
            "/get/ui_settings",
            "/get/ui_theme_settings",
            "/team/filter/ui",
            "/team/permissions_list",
            "/team/{team_id}/members/me",
            "/utils/supported_openai_params",
            "/schedule/anthropic_beta_headers_reload/status",
            "/active/callbacks",
            "/callback",
            "/guardrails/ui/add_guardrail_settings",
            "/guardrails/ui/category_yaml/{category_name}",
            "/guardrails/ui/major_airlines",
            "/guardrails/ui/provider_specific_params",
            "/guardrails/usage/detail/{guardrail_id}",
            "/guardrails/usage/logs",
            "/guardrails/{guardrail_id}",
            "/guardrails/{guardrail_id}/info",
            "/policies/attachments/{attachment_id}",
            "/policies/compare",
            "/policies/list",
            "/policies/name/{policy_name}/versions",
            "/policies/usage/overview",
            "/policies/{policy_id}",
            "/policies/{policy_id}/resolved-guardrails",
            "/policy/info/{policy_name}",
            "/policy/list",
            "/policy/templates",
            "/v1/mcp/access_groups",
            "/v1/mcp/discover",
            "/v1/mcp/network/client-ip",
            "/v1/mcp/openapi-registry",
            "/v1/mcp/registry.json",
            "/v1/mcp/server",
            "/v1/mcp/server/health",
            "/v1/mcp/server/submissions",
            "/v1/mcp/server/{server_id}",
            "/v1/mcp/server/{server_id}/oauth-user-credential/status",
            "/v1/mcp/toolset",
            "/v1/mcp/toolset/{toolset_id}",
            "/v1/mcp/user-credentials",
            "/v1/mcp/user-env-vars/status",
            "/credentials",
            "/credentials/by_model/{model_id}",
            "/credentials/by_name/{credential_name:path}",
            "/credentials/migrate-encryption/check",
            "/provider/budgets",
            "/sso/readiness",
            # branch routes: analytics / activity reads
            "/agent/daily/activity/aggregated",
            "/agent/daily/activity/aggregated/keys",
            "/agent/daily/activity/aggregated/model_top_keys",
            "/agent/daily/activity/aggregated/search",
            "/agent/daily/activity/export",
            "/customer/daily/activity/aggregated",
            "/customer/daily/activity/aggregated/keys",
            "/customer/daily/activity/aggregated/model_top_keys",
            "/customer/daily/activity/aggregated/search",
            "/customer/daily/activity/export",
            "/end_user/daily/activity/aggregated",
            "/end_user/daily/activity/aggregated/keys",
            "/end_user/daily/activity/aggregated/model_top_keys",
            "/end_user/daily/activity/aggregated/search",
            "/end_user/daily/activity/export",
            "/organization/daily/activity/aggregated",
            "/organization/daily/activity/aggregated/keys",
            "/organization/daily/activity/aggregated/model_top_keys",
            "/organization/daily/activity/aggregated/search",
            "/organization/daily/activity/export",
            "/gateway/daily/activity",
            "/gateway/errors/activity",
            "/team/spend/by_user",
            "/subscription_accounts/usage",
            "/auto_router/benchmarks",
            "/auto_router/shadow_eval",
            "/auto_router/shadow_eval/{job_id}",
            "/auto_router/shadow_eval/{job_id}/rubric_results",
            "/telemetry/reports",
            # branch routes: listing / info reads
            "/access_group/{access_group}/budget",
            "/key/aliases",
            "/model/deprecations",
            "/v1/model/deprecations",
            # skill hub listings, versions, download counts and submission scans (mounted when the hub is on)
            "/skill-hub/skills",
            "/skill-hub/skills/{name}",
            "/skill-hub/skills/{name}/versions",
            "/skill-hub/skills/{name}/versions/{version_id}",
            "/skill-hub/skills/{name}/downloads/export",
            "/skill-hub/skills/{plugin_name}/downloads",
            "/skill-hub/submissions",
            "/skill-hub/submissions/{submission_id}",
            "/skill-hub/submissions/{submission_id}/scan",
            # deployment topology, which viewers already see in model/info (fork #308)
            "/model/{model_id}/kubernetes_pods",
            "/alerts",
            "/alerts/monitoring",
            "/alerts/{alert_id}",
            "/management/v1/*",
            # branch routes: settings reads (no secrets)
            "/alerting/model-deprecations/state",
            "/alerting/model-deprecations/tags",
            "/config/block_requests_for_models_without_pricing",
            "/get/background_chat_settings",
            "/get/mcp_tool_search_settings",
            "/get/websearch_interception_settings",
            "/telemetry/settings",
            "/telemetry/ui_events/enabled",
            # branch routes: health
            "/health/deployment_warnings",
            # branch routes: unauthenticated informational surfaces
            "/.well-known/agent-skills/index.json",
            "/.well-known/skills/index.json",
        ]
    )

    # GET routes deliberately denied to PROXY_ADMIN_VIEW_ONLY. Requests deny by default, so this set is not consulted at
    # request time; the classification test requires every GET route the viewer check can see to be in exactly one of
    # the two sets, which forces a new endpoint to be classified on purpose.
    _ADMIN_VIEWER_DENIED_GET_ROUTES: Final = frozenset(
        [
            # fork #280 denylist (production)
            "/config/yaml",
            "/config/pass_through_endpoint",
            "/config/pass_through_endpoint/team/{team_id}",
            "/config_overrides/hashicorp_vault",
            "/api/plugins",
            "/api/plugins/auth-token",
            "/onboarding/get_token",
            "/sso/key/generate",
            "/sso/cli/poll/{key_id}",
            "/scim/v2",
            "/scim/v2/",
            "/scim/v2/Groups",
            "/scim/v2/Groups/{group_id}",
            "/scim/v2/ResourceTypes",
            "/scim/v2/ResourceTypes/{resource_type_id}",
            "/scim/v2/Schemas",
            "/scim/v2/Schemas/{schema_id:path}",
            "/scim/v2/ServiceProviderConfig",
            "/scim/v2/Users",
            "/scim/v2/Users/{user_id}",
            "/debug/memory/details",
            "/debug/memory/summary",
            "/memory-usage-in-mem-cache",
            "/memory-usage-in-mem-cache-items",
            "/otel-spans",
            "/v1/memory",
            "/v1/memory/{key:path}",
            "/spend/logs/ui/report/{log_id}",
            "/fallback/{model}",
            "/team/{team_id:path}/callback",
            "/{provider}/v1/batches",
            "/{provider}/v1/batches/{batch_id:path}",
            "/{provider}/v1/files",
            "/{provider}/v1/files/{file_id:path}",
            "/{provider}/v1/files/{file_id:path}/content",
            "/authorize",
            "/sso/callback",
            "/sso/debug/callback",
            "/sso/debug/login",
            "/fallback/login",
            "/v1/mcp/oauth/authorize",
            "/v1/mcp/server/oauth/{server_id}/authorize",
            "/{mcp_server_name}/authorize",
            "/.well-known/oauth-authorization-server",
            "/.well-known/oauth-authorization-server/mcp/{mcp_server_name}",
            "/.well-known/oauth-authorization-server/{mcp_server_name}",
            "/.well-known/oauth-authorization-server/{mcp_server_name}/mcp",
            "/.well-known/oauth-protected-resource",
            "/.well-known/oauth-protected-resource/mcp/{mcp_server_name}",
            "/.well-known/oauth-protected-resource/{mcp_server_name}/mcp",
            "/a2a/{agent_id}/.well-known/agent.json",
            "/v1/evals",
            "/v1/evals/{eval_id}",
            "/v1/evals/{eval_id}/runs",
            "/v1/evals/{eval_id}/runs/{run_id}",
            "/v1/videos/characters/{character_id}",
            "/videos/characters/{character_id}",
            "/v1/workflows/runs",
            "/v1/workflows/runs/{run_id}",
            "/v1/workflows/runs/{run_id}/events",
            "/v1/workflows/runs/{run_id}/messages",
            "/search_tools/list",
            "/search_tools/ui/available_providers",
            "/search_tools/{search_tool_id}",
            "/v1/tool/list",
            "/v1/tool/policy/options",
            "/v1/tool/{tool_name:path}",
            "/v1/tool/{tool_name:path}/detail",
            "/v1/tool/{tool_name:path}/logs",
            "/v1/mcp/server/{server_id}/user-env-vars",
            # branch routes: credential material
            "/credentials/user_connections",
            "/credentials/{credential_name:path}/jwks",
            # branch routes: auth flows (not viewer surfaces)
            "/login/resume",
            "/sso/saml/login",
            "/sso/saml/metadata",
            "/liteadmin/slack/connect/{token}",
            # branch routes: runtime introspection
            "/debug/report",
            "/coordination_redis/settings",
            # branch routes: request payloads / per-request scoped
            "/cost_optimization/prompt_caching/requests",
            "/auto_router/session",
            "/v1/skills/{skill_id}/archive",
            # skill hub archive and content downloads
            "/skill-hub/skills/{name}/archive",
            "/skill-hub/skills/{name}/content",
            "/skill-hub/skills/{name}/versions/{version_id}/archive",
            "/skill-hub/submissions/{submission_id}/archive",
            # branch routes: proxied or inference-adjacent surfaces
            "/plugin-proxy/{plugin_name}/{path:path}",
            "/toolset/{toolset_name}/mcp",
            "/{mcp_server_name}/mcp",
            # branch routes: routed before the viewer check (/lens is allowed earlier); listed so classification stays exhaustive
            "/lens",
            "/lens/login",
            "/lens/login/",
            "/lens/service",
            "/lens/ui",
            "/lens/ui/{path:path}",
            "/lens/{path:path}",
        ]
    )

    # Explicit write routes that PROXY_ADMIN_VIEW_ONLY must NEVER call. The
    # role-principle is "no writes, ever" — the management_routes list is the
    # authoritative source for which non-llm routes are writes; we just need
    # to filter out the read endpoints (info / list) that share the prefix.
    # A cleaner approach is to denylist by HTTP verb (POST/PUT/PATCH/DELETE);
    # this block stays as a backstop in case a write is implemented as GET.
    _ADMIN_VIEWER_BLOCKED_WRITE_ROUTES = frozenset(
        [
            "/user/new",
            "/management/v1/users/bulk",
            "/management/v1/users/bulk_delete",
            "/user/bulk_update",
            "/user/update/batch",
            "/concurrent_request_logs/reset_mpr",
            "/team/new",
            "/management/v1/teams/{team_id}/members/bulk_delete",
            "/management/v1/teams/{team_id}/members/bulk_update",
            "/team/update",
            "/team/delete",
            "/model/new",
            "/model/update",
            "/model/delete",
            "/key/generate",
            "/key/delete",
            "/key/update",
            "/key/regenerate",
            "/key/service-account/generate",
            "/key/block",
            "/key/unblock",
            "/team/key/bulk_update",
        ]
    )

    # Write routes the Admin Viewer may reach because the endpoint itself authorizes the caller. `/user/delete`
    # requires PROXY_ADMIN, a USER_DELETE_ALLOWED_USER_IDS entry, or a scoped ORG_ADMIN membership, so a plain
    # Admin Viewer still gets a 403 there.
    _ADMIN_VIEWER_ENDPOINT_AUTHORIZED_ROUTES: Final = frozenset(["/user/delete"])

    @staticmethod
    def _is_admin_viewer_blocked_write(route: str, request: Request | None) -> bool:
        """A known write route, refused to Admin Viewer on any HTTP method before reads are considered (fork #280): a
        write exposed on GET, or a method change on an existing write endpoint, must not slip through as a read."""
        if RouteChecks.check_route_access(route=route, allowed_routes=_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES):
            return True
        if RouteChecks.check_route_access(route=route, allowed_routes=RouteChecks._ADMIN_VIEWER_BLOCKED_WRITE_ROUTES):
            return True
        if route.startswith("/key/") and route.endswith(_PROXY_ADMIN_VIEW_ONLY_BLOCKED_KEY_SUFFIXES):
            return True
        # A self-scoped credential route (a user registering their own OAuth client) writes only the caller's row, so
        # it keeps its own check.
        return route.endswith(_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTE_SUFFIXES) and not (
            RouteChecks.is_self_scoped_credential_route(route=route, request=request)
        )

    @staticmethod
    def _check_admin_viewer_read(route: str, user_role: str, request: Request | None) -> None:
        """A GET/HEAD/OPTIONS is allowed to Admin Viewer only on a route in _ADMIN_VIEWER_ALLOWED_GET_ROUTES,
        admin_viewer_routes or global_spend_tracking_routes; anything else is refused, so a new GET endpoint stays
        closed to this role until it is classified on purpose (fork #280, C10.10)."""
        from litellm.proxy.auth.auth_utils import get_request_route_template  # noqa: PLC0415  # import cycle

        route_template: Final = get_request_route_template(request) if request is not None else None
        allowed_reads: Final = (
            list(RouteChecks._ADMIN_VIEWER_ALLOWED_GET_ROUTES),
            LiteLLMRoutes.admin_viewer_routes.value,
            LiteLLMRoutes.global_spend_tracking_routes.value,
        )
        candidates: Final = tuple(candidate for candidate in (route, route_template) if candidate is not None)
        if any(
            RouteChecks.check_route_access(route=candidate, allowed_routes=allowed)
            for allowed, candidate in itertools.product(allowed_reads, candidates)
        ):
            return
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"user not allowed to access this route, role= {user_role}. Trying to access: {route}",
        )

    @staticmethod
    def _check_proxy_admin_viewer_access(
        route: str,
        _user_role: str,
        request_data: Mapping[str, object],
        request: Request | None = None,
    ) -> None:
        """
        Check access for PROXY_ADMIN_VIEW_ONLY role.

        Admin Viewer reads only what has been deliberately classified as a viewer
        read, as in production (fork #280): no cost-incurring inference routes,
        no state-mutating request, and no unclassified GET.

        Implementation:
          1. LLM/inference routes → 403 (cost-incurring).
          2. Known write routes → 403 on any HTTP method (fork #280).
             Safe HTTP method (GET/HEAD/OPTIONS) → allow only routes in
             `_ADMIN_VIEWER_ALLOWED_GET_ROUTES`, admin_viewer_routes or
             global_spend_tracking_routes; else 403. A new GET endpoint is
             closed to Admin Viewer until it is classified (fork #280, C10.10).
          3. Unsafe HTTP method (POST/PUT/PATCH/DELETE):
             - Allow `/user/update` only when restricted to user_email.
             - Allow `/user/password/change` (endpoint only writes the caller's own row).
             - Allow `_ADMIN_VIEWER_ENDPOINT_AUTHORIZED_ROUTES`, whose endpoints authorize the caller.
             - Block all explicit writes in `_ADMIN_VIEWER_BLOCKED_WRITE_ROUTES`.
             - Otherwise allow only if the route is in admin_viewer_routes /
               global_spend_tracking_routes (legacy explicit-allow set).
             - Else 403.
        """
        if RouteChecks.is_llm_api_route(route=route):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"user not allowed to access this OpenAI routes, role= {_user_role}",
            )

        # Check if this is a write operation on management routes
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.management_routes.value):
            # For management routes, only allow read operations or specific allowed updates
            if route == "/user/update":
                # Check the Request params are valid for PROXY_ADMIN_VIEW_ONLY
                if request_data is not None and isinstance(request_data, dict):
                    _params_updated: Final = request_data.keys()
                    for param in _params_updated:
                        if param != "user_email":
                            raise HTTPException(
                                status_code=status.HTTP_403_FORBIDDEN,
                                detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route} and updating invalid param: {param}. only user_email can be updated",
                            )
            elif RouteChecks.check_route_access(route=route, allowed_routes=_PROXY_ADMIN_VIEW_ONLY_BLOCKED_ROUTES) or (
                route.startswith("/key/") and route.endswith(_PROXY_ADMIN_VIEW_ONLY_BLOCKED_KEY_SUFFIXES)
            ):
                # Block write operations for PROXY_ADMIN_VIEW_ONLY
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
                )
            # Allow read operations on management routes (like /user/info, /team/info, /model/info)
        # Known write routes are refused on any HTTP method before reads are considered, as in the fork (#280): a
        # write exposed on GET, or a method change on an existing write endpoint, must not slip through as a read.
        if RouteChecks._is_admin_viewer_blocked_write(route, request):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
            )

        method: Final = request.method.upper() if request is not None else "GET"
        if method in RouteChecks._SAFE_HTTP_METHODS:
            RouteChecks._check_admin_viewer_read(route, _user_role, request)
            return

        # ── Unsafe HTTP method: explicit checks ──────────────────────────
        # Allow `/user/update` for self-service email change.
        if route == "/user/update":
            if request_data is not None and isinstance(request_data, dict):
                for param in request_data:
                    if param != "user_email":
                        raise HTTPException(
                            status_code=status.HTTP_403_FORBIDDEN,
                            detail=(
                                f"user not allowed to access this route, role= {_user_role}. "
                                f"Trying to access: {route} and updating invalid param: {param}. "
                                "only user_email can be updated"
                            ),
                        )
            return

        # Self-service password change; the endpoint only writes the caller's own row.
        if route == "/user/password/change":
            return

        # Self-service logout; the endpoint only revokes the caller's own session key.
        if route == "/session/logout":
            return

        if RouteChecks.is_self_scoped_credential_route(route=route, request=request):
            return

        if route in RouteChecks._ADMIN_VIEWER_ENDPOINT_AUTHORIZED_ROUTES:
            return

        # Hard-block known write routes regardless of HTTP method (defensive
        # — these are POSTs in practice, but pinning them here protects
        # against future GET-shaped writes).
        if RouteChecks.check_route_access(
            route=route, allowed_routes=RouteChecks._ADMIN_VIEWER_BLOCKED_WRITE_ROUTES
        ) or (route.startswith("/key/") and route.endswith("/regenerate")):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
            )

        # Legacy explicit-allow sets (kept for routes that are POST but
        # semantically read-only, e.g. /spend/calculate). Both admin_viewer_routes
        # and global_spend_tracking_routes are reads/listings.
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.admin_viewer_routes.value):
            return
        if RouteChecks.check_route_access(route=route, allowed_routes=LiteLLMRoutes.global_spend_tracking_routes.value):
            return

        # NOTE: We intentionally do NOT fall back to allowing all
        # `management_routes`. That set is a mix of reads (info/list — handled
        # via the safe-method branch above) and writes (`/team/block`,
        # `/team/permissions_update`, `/jwt/key/mapping/{new,update,delete}`,
        # `/key/bulk_update`, `/key/{id}/reset_spend`). A blanket allow would
        # let Admin Viewer POST these write endpoints — violating the
        # "no writes, ever" rule. Default-deny instead.
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"user not allowed to access this route, role= {_user_role}. Trying to access: {route}",
        )
