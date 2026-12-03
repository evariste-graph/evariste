"""Language SDK version detect + versioned install paths."""
from __future__ import annotations

from pathlib import Path
from evariste.repositories import Store
from evariste.services import runtimes as rt


def test_detect_dotnet_from_csproj_tfm(tmp_path: Path) -> None:
    proj = tmp_path / "Api"
    proj.mkdir()
    (proj / "Api.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk.Web"><TargetFramework>net9.0</TargetFramework></Project>',
        encoding="utf-8",
    )
    assert rt.detect_in([tmp_path])["dotnet"] == "9.0"


def test_detect_node_from_package_engines(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text(
        '{"engines": {"node": ">=20.0.0"}}', encoding="utf-8",
    )
    assert rt.detect_in([tmp_path])["node"] == "20"


def test_manual_override_beats_detect(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_WORKSPACE_ROOT", str(tmp_path / "ws"))
    store = Store(tmp_path / "t.db")
    tenant, _ = store.tenants.create()
    proj = store.projects.create(tenant_id=tenant.id, name="p")
    repo = tmp_path / "app"
    repo.mkdir()
    (repo / "Api.csproj").write_text(
        '<Project><TargetFramework>net8.0</TargetFramework></Project>', encoding="utf-8",
    )
    rt.put_versions(store, tenant.id, proj.id, {"dotnet": "9.0"})
    rows = rt.chosen_versions(store, tenant.id, proj.id, [repo])
    assert rows["dotnet"]["version"] == "9.0"
    assert rows["dotnet"]["source"] == "manual"
    assert rows["dotnet"]["detected"] == "8.0"


def test_sdk_dir_is_versioned(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("EVARISTE_TOOLS_DIR", str(tmp_path / "tools"))
    assert rt.sdk_dir("dotnet", "8.0") == tmp_path / "tools" / "dotnet" / "8.0"
    assert rt.sdk_dir("node", "22") == tmp_path / "tools" / "node" / "22"
