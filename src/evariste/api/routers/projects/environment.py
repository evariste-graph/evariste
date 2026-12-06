"""Project environment: test DB, data environment, runtimes, and sealed vars."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from fastapi import APIRouter, Depends, HTTPException

from evariste.api.deps import _get_store
from evariste.repositories import Store
from evariste.schemas.workspace import (
    DataEnvironmentUpdate,
    DataEnvironmentView,
    DataPlan,
    DataSource,
    EnvironmentImport,
    EnvironmentVarsUpdate,
    EnvironmentView,
    RuntimesUpdate,
    RuntimesView,
    TestDbUpdate,
    TestDbView,
    TestTable,
)
from evariste.services.project_graph import graph_with_memory, project_snapshot

router = APIRouter(prefix="/user", tags=["user"])


def _test_db_view(store: Store, project_id: str) -> TestDbView:
    from evariste.services.test_database import custom_env, masked, preview_env

    row = store.test_db.get(project_id)
    s = row.summary or {}
    return TestDbView(
        mode=row.mode,  # type: ignore[arg-type]
        engine=s.get("engine"), url=s.get("url"), built_at=s.get("built_at"),
        tables=[TestTable(**t) for t in s.get("tables", [])],
        custom=masked(custom_env(store, project_id)),
        env_names=sorted(preview_env(store, project_id) or {}),
    )


@router.get("/projects/{project_id}/test-db", response_model=TestDbView)
def get_test_db(
    project_id: str,
    store: Store = Depends(_get_store),
) -> TestDbView:
    """The database previews use: generated from the models, or custom."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return _test_db_view(store, project_id)


@router.post("/projects/{project_id}/test-db/generate", response_model=TestDbView)
def generate_test_db(
    project_id: str,
    store: Store = Depends(_get_store),
) -> TestDbView:
    """Rebuild the SQLite copy from the latest scan and switch to it."""
    from evariste.services.test_database import generate

    graph, _tags, _version, _anns = graph_with_memory(store, project_id)
    if graph is None:
        raise HTTPException(status_code=409, detail="Scan a repo first: the tables come from its models.")
    summary = generate(store, project_id, graph)
    if not summary["tables"]:
        raise HTTPException(status_code=422, detail="No ORM models found in this project's repos.")
    store.test_db.put(project_id, mode="generated")
    return _test_db_view(store, project_id)


def _data_environment_view(store: Store, project_id: str) -> DataEnvironmentView:
    from evariste.services.data_environment import detect_sources, sources_for_view

    row = store.test_db.get(project_id)
    plan = row.plan or {}
    summary = row.summary or {}
    plan_view = {k: v for k, v in plan.items() if k != "seen"} if plan else None
    sources = sources_for_view(detect_sources(store, project_id), plan) if plan else [
        s for s in detect_sources(store, project_id) if s.get("kind") != "generated"
    ]
    return DataEnvironmentView(
        brief=row.brief or "",
        plan=DataPlan(**plan_view) if plan_view else None,
        sources=[DataSource(**{k: s.get(k) for k in (
            "service", "var", "file", "engine", "host", "database", "kind", "source", "role")}) for s in sources],
        mode=row.mode,  # type: ignore[arg-type]
        generated_tables=len(summary.get("tables") or []),
        generated_at=summary.get("built_at"),
        same_instance=plan.get("same_instance") if isinstance(plan.get("same_instance"), bool) else None,
    )


@router.get("/projects/{project_id}/data-environment", response_model=DataEnvironmentView)
def get_data_environment(
    project_id: str,
    store: Store = Depends(_get_store),
) -> DataEnvironmentView:
    """Each service's databases (production, test, local, generated) and the described data environment."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return _data_environment_view(store, project_id)


@router.put("/projects/{project_id}/data-environment", response_model=DataEnvironmentView)
def put_data_environment(
    project_id: str,
    body: DataEnvironmentUpdate,
    store: Store = Depends(_get_store),
) -> DataEnvironmentView:
    """Read the description with the chat model into a plan Live and chat follow."""
    from evariste.services.data_environment import save_brief

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    save_brief(
        store, project_id, body.brief,
        provider=body.provider, model=body.model, llm_api_key=body.llm_api_key,
        same_instance=body.same_instance,
        patterns=[p.model_dump() for p in body.patterns] if body.patterns is not None else None,
    )
    return _data_environment_view(store, project_id)


@router.put("/projects/{project_id}/test-db", response_model=TestDbView)
def update_test_db(
    project_id: str,
    body: TestDbUpdate,
    store: Store = Depends(_get_store),
) -> TestDbView:
    """Switch mode; with ``custom``, ``env`` replaces the saved variables."""
    from evariste.services.test_database import UnsafeValue, save_custom

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    if body.mode == "custom" and body.env is not None:
        try:
            save_custom(store, project_id, body.env)
        except UnsafeValue as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    else:
        store.test_db.put(project_id, mode=body.mode)
    return _test_db_view(store, project_id)


def _environment_view(
    store: Store,
    project_id: str,
    *,
    preview_restarted: bool = False,
) -> EnvironmentView:
    from evariste.services.environment import build_view

    graph = None
    try:
        repos = store.repos.list_for_project(project_id)
        tags = {r.name for r in repos}
        meta = project_snapshot(store, project_id, tags)
        if meta is not None:
            graph = store.snapshots.load_graph(meta.version)
    except Exception:
        graph = None
    raw = build_view(store, project_id, graph=graph)
    return EnvironmentView(
        mode=raw["mode"],  # type: ignore[arg-type]
        engine=raw.get("engine"),
        url=raw.get("url"),
        built_at=raw.get("built_at"),
        tables=[TestTable(**t) for t in raw.get("tables") or []],
        custom=raw.get("custom") or {},
        applied=raw.get("applied") or {},
        applied_names=raw.get("applied_names") or [],
        apps=raw.get("apps") or [],
        links=raw.get("links") or [],
        sources=raw.get("sources") or [],
        preview_restarted=preview_restarted or bool(raw.get("preview_restarted")),
        live_url_changes=raw.get("live_url_changes") or [],
    )


@router.get("/projects/{project_id}/environment", response_model=EnvironmentView)
def get_environment(
    project_id: str,
    store: Store = Depends(_get_store),
) -> EnvironmentView:
    """Database + sealed variables detected per service for Live previews."""
    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return _environment_view(store, project_id)


@router.get("/projects/{project_id}/runtimes", response_model=RuntimesView)
def get_runtimes(
    project_id: str,
    store: Store = Depends(_get_store),
) -> RuntimesView:
    """Language SDK versions for Live / chat — detected from the checkout, overridable."""
    from evariste.api.routers.projects.workspace import _require_workspace
    from evariste.services import runtimes as rt

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    roots: List[Path] = []
    try:
        session = _require_workspace(project_id, store)
        roots = [Path(r.path) for r in (session.repos or [])]
        if not roots and session.root:
            roots = [Path(session.root)]
    except HTTPException:
        roots = []
    return RuntimesView(**rt.view_for(store, project_id, roots))


@router.put("/projects/{project_id}/runtimes", response_model=RuntimesView)
def put_runtimes(
    project_id: str,
    body: RuntimesUpdate,
    store: Store = Depends(_get_store),
) -> RuntimesView:
    """Set or clear language SDK versions; installs happen on next Live / migrate / shell use."""
    from evariste.api.routers.projects.workspace import _require_workspace
    from evariste.services import runtimes as rt

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    try:
        rt.put_versions(store, project_id, body.versions or {})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    roots: List[Path] = []
    try:
        session = _require_workspace(project_id, store)
        roots = [Path(r.path) for r in (session.repos or [])]
        if not roots and session.root:
            roots = [Path(session.root)]
    except HTTPException:
        roots = []
    return RuntimesView(**rt.view_for(store, project_id, roots))


def _reapply_preview_env(store: Store, project_id: str) -> bool:
    from evariste.services import preview_recipes as pr
    from evariste.services.preview import current as preview_current, reapply_env
    from evariste.services.test_database import preview_env

    if preview_current(project_id) is None:
        return False
    recipes = pr.load_all(store, project_id)
    return reapply_env(
        project_id, preview_env(store, project_id),
        recipes=recipes,
    ) > 0


@router.post("/projects/{project_id}/environment/import", response_model=EnvironmentView)
def import_environment(
    project_id: str,
    body: EnvironmentImport,
    store: Store = Depends(_get_store),
) -> EnvironmentView:
    """Seal a pasted ``.env`` or ``appsettings.json`` for preview processes."""
    from evariste.services.environment import import_config
    from evariste.services.test_database import UnsafeValue

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    try:
        import_config(
            store, project_id, body.content,
            fmt=body.format, merge=body.merge,
        )
    except UnsafeValue as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    restarted = _reapply_preview_env(store, project_id)
    return _environment_view(store, project_id, preview_restarted=restarted)


@router.put("/projects/{project_id}/environment/vars", response_model=EnvironmentView)
def put_environment_vars(
    project_id: str,
    body: EnvironmentVarsUpdate,
    store: Store = Depends(_get_store),
) -> EnvironmentView:
    """Set or clear individual sealed Live parameters (DB URLs, API bases, …)."""
    from evariste.services.environment import put_vars
    from evariste.services.test_database import UnsafeValue

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    if not body.set and not body.unset:
        raise HTTPException(status_code=422, detail="Pass set and/or unset keys.")
    try:
        put_vars(store, project_id, set_vars=body.set, unset=body.unset)
    except UnsafeValue as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    restarted = _reapply_preview_env(store, project_id)
    return _environment_view(store, project_id, preview_restarted=restarted)


@router.get("/projects/{project_id}/environment/reveal")
def reveal_environment_vars(
    project_id: str,
    store: Store = Depends(_get_store),
) -> Dict[str, Dict[str, str]]:
    """Unmasked project parameter values for the Eye / Copy buttons in Environment."""
    from evariste.services.environment import reveal_project_vars

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    return {"values": reveal_project_vars(store, project_id)}


@router.post("/projects/{project_id}/environment/infer", response_model=EnvironmentView)
def infer_environment_endpoint(
    project_id: str,
    store: Store = Depends(_get_store),
) -> EnvironmentView:
    """Copy defaults already committed in each repo into sealed Environment vars."""
    from evariste.services.environment import infer_project_vars

    if store.projects.get(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")
    infer_project_vars(store, project_id)
    restarted = _reapply_preview_env(store, project_id)
    return _environment_view(store, project_id, preview_restarted=restarted)
