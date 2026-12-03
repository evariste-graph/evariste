"""Inter-service Live URL rewrite — production hosts & dev localhost → Live siblings."""
from __future__ import annotations

from evariste.services import live_urls as lu


def _services() -> list[dict]:
    return lu.plan_services(
        [
            {"repo": "acme/storefront-web", "kind": "angular", "role": "frontend"},
            {"repo": "acme/storefront-admin", "kind": "dotnet", "role": "backend"},
            {"repo": "acme/storefront-api", "kind": "dotnet", "role": "backend"},
        ],
        ports={"acme/storefront-web": 19010, "acme/storefront-admin": 19001, "acme/storefront-api": 19002},
        public_root="https://preview.example.com/p/hash/",
        many_fronts=False,
    )


def _multi_services() -> list[dict]:
    return lu.plan_services(
        [
            {"repo": "acme/backend-login-mvp", "kind": "dotnet", "role": "backend"},
            {"repo": "acme/backend-mvp-new", "kind": "dotnet", "role": "backend"},
            {"repo": "acme/frontend-mvp", "kind": "angular", "role": "frontend"},
            {"repo": "acme/storefront-admin", "kind": "angular", "role": "frontend"},
        ],
        ports={
            "acme/backend-login-mvp": 19431,
            "acme/backend-mvp-new": 19327,
            "acme/frontend-mvp": 19820,
            "acme/storefront-admin": 19184,
        },
        public_root="https://preview.example.com/p/w57UqOuno1o-oxWPcso9mw/",
        many_fronts=True,
    )


def test_rewrite_frontend_api_url_to_admin_loopback() -> None:
    services = _services()
    env = {
        "ApiBaseUrl": "https://admin.storefront.com/api",
        "ConnectionStrings__Login": "Server=db;Database=X",
    }
    lu.attach_hosts(services, {
        **env,
        "PublicUrl": "https://admin.storefront.com",
    })
    links = [{"from_repo": "acme/storefront-web", "to_repo": "acme/storefront-admin", "route": "GET /api"}]
    out = lu.rewrite_env(env, services, for_repo="acme/storefront-web", links=links)
    assert out["ApiBaseUrl"].startswith("http://127.0.0.1:19001")
    assert out["ApiBaseUrl"].endswith("/api")
    assert out["ConnectionStrings__Login"] == env["ConnectionStrings__Login"]


def test_rewrite_backend_to_backend_by_host() -> None:
    services = _services()
    env = {
        "STOREFRONT_API_URL": "https://api.storefront.com/v1/ping",
    }
    lu.attach_hosts(services, {
        "Self": "https://api.storefront.com",
        **env,
    })
    out = lu.rewrite_env(env, services, for_repo="acme/storefront-admin")
    assert out["STOREFRONT_API_URL"] == "http://127.0.0.1:19002/v1/ping"


def test_fixed_localhost_and_prod_urls_rewritten_not_third_party() -> None:
    services = _multi_services()
    bag = {
        "BaseURL__backadmin": "https://backstorefront-prod.example-cloud.net",
        "BaseURL__login": "http://localhost:5100/",
        "BaseURL__webApp": "http://localhost:4300/",
        "BaseURL__externalOauth": "https://oauth.idp-provider.example.com/oauth2/",
        "BaseURL__externalCore": "https://core-prod.external-service.example.com/",
        "BaseURL__payments": "https://api.payments-gateway.example.com/v4/",
        "BaseURL__socket": "https://realtime-events.example.org/",
        "Messaging__ApiUrl": "https://graph.facebook.com/v17.0/100000000000000/messages",
        "API_GENERAL_URL": "http://localhost:5200/",
        "API_LOGIN_URL": "http://localhost:5100/",
        "API_WEBAPP_URL": "http://localhost:4300/",
        "API_ONBOARDING_URL": "http://localhost:4500/onboarding/aggregator/",
    }
    lu.attach_hosts(services, bag)

    # backend-mvp-new: BaseURL__login -> 19431/, BaseURL__webApp -> /p/.../frontend-mvp/
    mvp_env = lu.rewrite_env(bag, services, for_repo="acme/backend-mvp-new")
    assert mvp_env["BaseURL__login"] == "http://127.0.0.1:19431/"
    assert mvp_env["BaseURL__webApp"] == "https://preview.example.com/p/w57UqOuno1o-oxWPcso9mw/frontend-mvp/"
    # Third-party URLs must stay untouched!
    assert mvp_env["BaseURL__externalOauth"] == "https://oauth.idp-provider.example.com/oauth2/"
    assert mvp_env["BaseURL__externalCore"] == "https://core-prod.external-service.example.com/"
    assert mvp_env["BaseURL__payments"] == "https://api.payments-gateway.example.com/v4/"
    assert mvp_env["BaseURL__socket"] == "https://realtime-events.example.org/"
    assert mvp_env["Messaging__ApiUrl"] == "https://graph.facebook.com/v17.0/100000000000000/messages"

    # backend-login-mvp: BaseURL__backadmin -> 19327
    login_env = lu.rewrite_env(bag, services, for_repo="acme/backend-login-mvp")
    assert login_env["BaseURL__backadmin"] == "http://127.0.0.1:19327"

    # storefront-admin frontend: general -> 19327, login -> 19431, webapp -> frontend-mvp, onboarding -> storefront-admin
    admin_env = lu.rewrite_env(bag, services, for_repo="acme/storefront-admin")
    assert admin_env["API_GENERAL_URL"] == "http://127.0.0.1:19327/"
    assert admin_env["API_LOGIN_URL"] == "http://127.0.0.1:19431/"
    assert admin_env["API_WEBAPP_URL"] == "https://preview.example.com/p/w57UqOuno1o-oxWPcso9mw/frontend-mvp/"
    assert (
        admin_env["API_ONBOARDING_URL"]
        == "https://preview.example.com/p/w57UqOuno1o-oxWPcso9mw/storefront-admin/onboarding/aggregator/"
    )


def test_annotate_sets_live_fields() -> None:
    services = _services()
    apps = [
        {
            "repo": "acme/storefront-web",
            "role": "frontend",
            "kind": "angular",
            "vars": [
                {"name": "ApiBaseUrl", "value": "https://…", "source": "env", "is_set": True, "category": "url"},
            ],
        },
        {"repo": "acme/storefront-admin", "role": "backend", "kind": "dotnet", "vars": []},
    ]
    values = {"ApiBaseUrl": "https://admin.storefront.com"}
    lu.attach_hosts(services, {"X": "https://admin.storefront.com", **values})
    links = [{"from_repo": "acme/storefront-web", "to_repo": "acme/storefront-admin", "route": "/"}]
    auto = lu.annotate_vars(apps, values, services, links=links)
    row = apps[0]["vars"][0]
    assert row["live_service"] == "storefront-admin"
    assert row["live_url"].startswith("http://127.0.0.1:19001")
    assert auto == {"ApiBaseUrl": row["live_url"]}
    # Second pass after auto-seal: still highlighted (live_service set), no new auto_sealed.
    auto_again = lu.annotate_vars(apps, {"ApiBaseUrl": row["live_url"]}, services, links=links)
    assert apps[0]["vars"][0]["live_service"] == "storefront-admin"
    assert auto_again == {}


def test_swap_origin_keeps_path() -> None:
    assert lu._swap_origin(  # noqa: SLF001
        "https://admin.storefront.com/Companies/Login",
        "http://127.0.0.1:19001",
    ) == "http://127.0.0.1:19001/Companies/Login"
