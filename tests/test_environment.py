"""Environment map: .env / appsettings import and .NET aliases."""
from __future__ import annotations

from pathlib import Path

import pytest

from evariste.services.environment import (
    _detected_vars,
    _inferred_links,
    parse_appsettings,
    parse_env_text,
    parse_import,
)
from evariste.services.test_database import UnsafeValue, preview_env, with_dotnet_aliases

from test_projects_api import _h, client_and_key  # noqa: F401
from test_test_database import project  # noqa: F401


def test_parse_env_text_skips_comments() -> None:
    got = parse_env_text("# hi\nDATABASE_URL=sqlite:///x\nFOO='bar'\n")
    assert got == {"DATABASE_URL": "sqlite:///x", "FOO": "bar"}


def test_parse_appsettings_flattens_connection_strings() -> None:
    got = parse_appsettings("""
    {
      "ConnectionStrings": {
        "DefaultConnection": "Server=.;Database=App;"
      },
      "Logging": { "Level": "Information" }
    }
    """)
    assert got["ConnectionStrings__DefaultConnection"] == "Server=.;Database=App;"
    assert got["Logging__Level"] == "Information"


def test_parse_import_auto_detects_json() -> None:
    got = parse_import('{"ConnectionStrings":{"Default":"x"}}')
    assert got["ConnectionStrings__Default"] == "x"


def test_dotnet_aliases_from_database_url() -> None:
    out = with_dotnet_aliases({"DATABASE_URL": "sqlite:///t.db"})
    assert out["ConnectionStrings__DefaultConnection"] == "sqlite:///t.db"
    assert out["ConnectionStrings__Default"] == "sqlite:///t.db"


def test_parse_appsettings_rejects_array_root() -> None:
    with pytest.raises(UnsafeValue):
        parse_appsettings("[1,2]")


def test_detected_vars_names_and_source_never_disk_values(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("API_URL=http://secret.internal\n", encoding="utf-8")
    (tmp_path / "appsettings.Development.json").write_text(
        '{"ConnectionStrings":{"DefaultConnection":"Server=prod;Password=leak;"}}',
        encoding="utf-8",
    )
    got = _detected_vars(tmp_path)
    by_name = {row["name"]: row["source"] for row in got}
    assert by_name["API_URL"] == ".env.example"
    assert by_name["ConnectionStrings__DefaultConnection"] == "appsettings.Development.json"
    blob = str(got)
    assert "secret.internal" not in blob
    assert "Password=leak" not in blob


def test_inferred_links_pair_frontends_to_backend_routes() -> None:
    links = _inferred_links([
        {"repo": "org/web", "role": "frontend", "routes": []},
        {"repo": "org/api", "role": "backend", "routes": ["POST /login", "GET /me"]},
    ])
    assert links == [
        {"from_repo": "org/web", "to_repo": "org/api", "route": "POST /login"},
        {"from_repo": "org/web", "to_repo": "org/api", "route": "GET /me"},
    ]


def test_get_environment_and_import_env(project) -> None:
    client, api_key, tid, store, pid = project
    empty = client.get(f"/user/projects/{pid}/environment", headers=_h(api_key))
    assert empty.status_code == 200
    body = empty.json()
    assert body["mode"] == "generated"
    assert "applied_names" in body and "links" in body and "apps" in body
    assert body.get("preview_restarted") is False
    for app in body["apps"]:
        assert "vars" in app
        for var in app["vars"]:
            assert {"name", "value", "source", "is_set"} <= set(var)

    pasted = "DATABASE_URL=postgresql://tester:s3cret@db.example.com:5432/app_test\n"
    r = client.post(
        f"/user/projects/{pid}/environment/import",
        headers=_h(api_key),
        json={"content": pasted, "format": "env", "merge": False},
    )
    assert r.status_code == 200, r.text
    view = r.json()
    assert view["mode"] == "custom"
    assert "DATABASE_URL" in view["applied_names"]
    assert "ConnectionStrings__DefaultConnection" in view["applied_names"]
    assert "s3cret" not in str(view["custom"])
    assert preview_env(store, tid, pid)["DATABASE_URL"].endswith("/app_test")
    assert view["preview_restarted"] is False  # Live was not running


def test_import_appsettings_json(project) -> None:
    client, api_key, tid, store, pid = project
    r = client.post(
        f"/user/projects/{pid}/environment/import",
        headers=_h(api_key),
        json={
            "content": '{"ConnectionStrings":{"DefaultConnection":"Server=test;Database=X;"}}',
            "format": "appsettings",
            "merge": False,
        },
    )
    assert r.status_code == 200, r.text
    view = r.json()
    assert "ConnectionStrings__DefaultConnection" in view["applied_names"]
    env = preview_env(store, tid, pid)
    assert env["ConnectionStrings__DefaultConnection"] == "Server=test;Database=X;"
