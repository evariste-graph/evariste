"""Sealed Live env overrides + friendly labels for Environment panel."""
from __future__ import annotations

from evariste.services.environment import put_vars, var_meta


def test_var_meta_connection_and_url() -> None:
    assert var_meta("ConnectionStrings__Login")["category"] == "connection"
    assert "Login" in var_meta("ConnectionStrings__Login")["label"]
    assert var_meta("ConnectionStrings__Company")["category"] == "connection"
    assert var_meta("ApiBaseUrl")["category"] == "url"
    assert var_meta("VITE_API_URL")["category"] == "url"


def test_put_vars_merge() -> None:
    class FakeRow:
        mode = "generated"
        env_sealed = None
        summary = {}

    class FakeTestDb:
        def __init__(self) -> None:
            self.row = FakeRow()

        def get(self, *_a):
            return self.row

        def put(self, *_a, **kw):
            from evariste.core.secrets import unseal
            if "env_sealed" in kw and kw["env_sealed"] is not None:
                self.row.env_sealed = kw["env_sealed"]
                self.row.mode = kw.get("mode", "custom")
            if "mode" in kw:
                self.row.mode = kw["mode"]
            return self.row

    class Store:
        def __init__(self) -> None:
            self.test_db = FakeTestDb()

    store = Store()
    put_vars(store, "t", "p", set_vars={"ConnectionStrings__Login": "Server=x;Database=AUTHDB_TEST"})
    put_vars(store, "t", "p", set_vars={"ConnectionStrings__Company": "Server=x;Database=TESTCOMPANY"})
    from evariste.services.test_database import custom_env
    env = custom_env(store, "t", "p")
    assert env["ConnectionStrings__Login"].endswith("AUTHDB_TEST")
    assert "TESTCOMPANY" in env["ConnectionStrings__Company"]
    put_vars(store, "t", "p", unset=["ConnectionStrings__Login"])
    env = custom_env(store, "t", "p")
    assert "ConnectionStrings__Login" not in env
    assert "ConnectionStrings__Company" in env


def test_scan_repo_vars_extracts_code_defaults(tmp_path) -> None:
    from evariste.services.environment import _scan_repo_vars_with_defaults

    svc = tmp_path / "app" / "services"
    svc.mkdir(parents=True)
    (svc / "integrations.py").write_text(
        'import os\nbase = os.environ.get("PARTNER_API_URL", "https://sandbox.partner-api.example.com")\n',
        encoding="utf-8",
    )
    (svc / "config.py").write_text(
        'from pydantic_settings import BaseSettings, SettingsConfigDict\n'
        'class Settings(BaseSettings):\n'
        '    model_config = SettingsConfigDict(env_prefix="ACME_")\n'
        '    auth_api_url: str = "https://auth.example.com/v1"\n',
        encoding="utf-8",
    )
    rows = {r["name"]: r for r in _scan_repo_vars_with_defaults(tmp_path)}
    assert rows["PARTNER_API_URL"]["default"] == "https://sandbox.partner-api.example.com"
    assert rows["PARTNER_API_URL"]["source"] == "app/services/integrations.py"
    assert rows["ACME_AUTH_API_URL"]["default"] == "https://auth.example.com/v1"
    assert rows["ACME_AUTH_API_URL"]["source"] == "app/services/config.py"

