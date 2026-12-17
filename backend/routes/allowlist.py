"""Path allowlist for the UI backend (control plane) component.

The backend exposes management/admin endpoints consumed by the UI: keys, users,
teams, orgs, customers, budgets, tags, workflows, model management, spend &
analytics, settings (router/cache/cost-tracking/fallbacks), SSO/onboarding,
audit logs, debug, enterprise admin, and UI bootstrap helpers (logo, favicon,
.well-known config).

Anything LLM data-plane is dropped — those run on the gateway component.
"""

BACKEND_PATH_PREFIXES: tuple[str, ...] = (
    # Identity / access
    "/key/",
    "/v2/key/",
    "/user/",
    "/v2/user/",
    "/team/",
    "/v2/team/",
    "/organization/",
    "/customer/",
    "/end_user/",
    "/sso/",
    "/login",
    "/v2/login",
    "/v3/login",
    "/logout",
    "/token",
    "/onboarding/",
    "/audit",
    "/oauth/",
    "/invitation/",
    "/jwt/",
    # Models & routing config
    "/model/",
    "/v1/model/info",
    "/v2/model/",
    "/model_group",
    "/model_access_group/",
    "/model_hub/",
    "/v1/access_group",
    "/access_group/",
    "/router/",
    "/router_settings",
    "/adaptive_router/",
    "/fallback",
    "/fallbacks",
    "/cache_settings",
    "/cost_tracking",
    "/cost/",
    "/credentials",
    "/credential",
    "/provider/budgets",
    # Tools / agents (registry & policy admin)
    "/v1/tool/",
    "/v1/agents",
    # Guardrails admin
    "/v2/guardrails/",
    # MCP server admin + BYOK OAuth flow (UI-initiated)
    "/v1/mcp/",
    # Concrete /test/ routes (broad prefix would silently expose future endpoints)
    "/test/connection",
    "/test/tools/list",
    # Budgets / tags / workflows / memory mgmt
    "/budget/",
    "/tag/",
    "/workflow/",
    "/v1/workflows/",
    "/project/",
    "/memory/",
    "/mcp/",
    # Spend / analytics
    "/spend/",
    "/analytics/",
    "/global/",
    "/user_agent",
    "/usage/",
    "/daily/",
    "/concurrent_request_logs/",
    # CloudZero cost-export admin (init / settings / export / dry-run / delete)
    "/cloudzero/",
    # Caching admin
    "/cache/",
    "/caching/",
    # Callbacks / hooks
    "/active/callbacks",
    "/callbacks",
    "/team_callback",
    # Rust data-plane gateway → proxy control-plane API (logging today, auth later)
    "/v1/rust_control_plane/",
    # Alerting / email / IP allowlist
    "/alerting/",
    "/email/",
    "/add/allowed_ip",
    "/delete/allowed_ip",
    # Concrete /get/ routes (listed individually — a broad /get/ prefix would
    # silently expose any future endpoint registered under it)
    "/get/allowed_ips",
    "/get/config/callbacks",
    "/get/default_team_settings",
    "/get/internal_user_settings",
    "/get/mcp_semantic_filter_settings",
    "/get/sso_settings",
    "/get/ui_settings",
    "/get/ui_theme_settings",
    # Enterprise admin
    "/enterprise/",
    # Debug / config / profiling (concrete /debug/ routes)
    "/debug/asyncio-tasks",
    "/debug/memory/details",
    "/debug/memory/gc/configure",
    "/debug/memory/summary",
    # Concrete /config/ routes
    "/config/callback/delete",
    "/config/cost_discount_config",
    "/config/cost_margin_config",
    "/config/field/delete",
    "/config/field/info",
    "/config/field/update",
    "/config/list",
    "/config/pass_through_endpoint",
    "/config/pass_through_endpoint/team/{team_id}",
    "/config/pass_through_endpoint/{endpoint_id}",
    "/config/pass_through_endpoints/settings",
    "/config/update",
    "/config/yaml",
    "/memory-usage-in-mem-cache",
    "/otel-spans",
    "/lazy/",
    "/in_product_nudges",
    # Admin reload / schedule
    "/reload/",
    "/schedule/",
    "/settings",
    # Concrete /update/ routes
    "/update/default_team_settings",
    "/update/internal_user_settings",
    "/update/mcp_semantic_filter_settings",
    "/update/sso_settings",
    "/update/ui_settings",
    "/update/ui_theme_settings",
    "/upload/logo",
    # Dev / admin utilities
    "/utils/",
    # UI bootstrap helpers (assets the dashboard fetches)
    "/get_logo_url",
    "/get_image",
    "/get_favicon",
    "/.well-known/",
    "/litellm/.well-known/",
    "/ui_discovery/",
    "/ui-config",
    "/sso_settings",
    # Concrete /public/ routes (unauthenticated informational surfaces)
    "/public/agent_hub",
    "/public/agents/fields",
    "/public/endpoints",
    "/public/litellm_blog_posts",
    "/public/litellm_model_cost_map",
    "/public/mcp_hub",
    "/public/model_hub",
    "/public/model_hub/info",
    "/public/providers",
    "/public/providers/fields",
    "/public/skill_hub",
    "/robots.txt",
    # Health (k8s probes)
    "/health",
    # Plugin system
    "/api/plugins",
    "/plugin-proxy/",
)

BACKEND_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "/",
        "/routes",
        "/openapi.json",
        "/docs",
        "/docs/oauth2-redirect",
        "/redoc",
        "/fallback/login",
        "/memory-usage-in-mem-cache-items",
        # Dynamic per-MCP-server route templates (discoverable OAuth flow +
        # MCP-over-HTTP forwarding), enumerated explicitly instead of a
        # catch-all /{mcp_server_name}/ prefix.
        "/{mcp_server_name}/authorize",
        "/{mcp_server_name}/token",
        "/{mcp_server_name}/register",
        "/{mcp_server_name}/mcp",
        # Service-account management (no /service-account/ directory prefix
        # exists yet, so the concrete routes are listed here)
        "/service-account/list",
        "/service-account/approve",
        "/service-account/reject",
        "/service-account/request-rotation",
        "/bench/run/new",
        "/bench/run/list",
        "/bench/run/delete",
        "/concurrent_request_logs",
    }
)

BACKEND_MOUNT_PATHS: frozenset[str] = frozenset(
    {
        "/swagger",  # API documentation static assets belong to the backend
    }
)
