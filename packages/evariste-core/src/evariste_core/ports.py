"""Host-application ports (Protocol interfaces & injectable hooks) for ``evariste_core``.

``evariste_core`` stays 100% independent of host-application layers (auth,
billing, SQLAlchemy repositories, FastAPI routers, Sentry, or LLM provider
SDKs). Both the open-source single-workspace app (``evariste-oss``) and the
hosted multi-tenant backend (``evariste-backend``) plug their own
implementations into :func:`configure_hooks` at startup.
"""
from __future__ import annotations

import importlib
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, ContextManager, Dict, Iterator, Optional, Protocol, Tuple


class EpisodeStoreProtocol(Protocol):
    """Minimal episode persistence interface consumed by ``agent.episodes``."""

    def start(self, *args: Any, **kwargs: Any) -> Any: ...
    def latest_open(self, *args: Any, **kwargs: Any) -> Any: ...
    def append_call(self, episode_id: str, step: Dict[str, Any]) -> Any: ...
    def close(self, episode_id: str, **kwargs: Any) -> Any: ...
    def list_closed(self, *args: Any, **kwargs: Any) -> Any: ...


class EventStoreProtocol(Protocol):
    """Minimal runtime event store interface consumed by ``mcp.tools``."""

    def events(self, *args: Any, **kwargs: Any) -> Any: ...
    def runs(self, *args: Any, **kwargs: Any) -> Any: ...
    def run_events(self, *args: Any, **kwargs: Any) -> Any: ...


@contextmanager
def _noop_span(op: str, name: str, **_attrs: Any) -> Iterator[None]:
    del op, name
    yield


def _default_working_tree_dirty(repo: Path) -> bool:
    """Fallback git dirtiness check when no host-app workspace helper is bound."""
    try:
        mod = importlib.import_module("evariste.services.repo_workspace")
        fn = getattr(mod, "working_tree_dirty", None)
        if fn is not None:
            return bool(fn(repo))
    except Exception:
        pass
    r = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True, text=True, check=False,
    )
    return r.returncode == 0 and bool(r.stdout.strip())


def _default_init_local_store(workspace_db: Path) -> None:
    """Fallback single-workspace DB initializer."""
    mod = importlib.import_module("evariste.repositories")
    store_cls = getattr(mod, "Store")
    workspace_db.parent.mkdir(parents=True, exist_ok=True)
    store = store_cls(workspace_db)
    store.close()


def _default_prepare_sandbox_gateway(db_path: Path, handle: str) -> Tuple[str, str]:
    """Default single-workspace sandbox init: create SQLite workspace DB, no tenant/key."""
    del handle
    _default_init_local_store(db_path)
    return "", ""


def _default_llm_providers() -> Any:
    """Resolve the host app's LLM provider helper module lazily."""
    return importlib.import_module("evariste.services.agent_providers")


def _default_config_module() -> Any:
    """Resolve the host app's client config module lazily."""
    return importlib.import_module("evariste.core.config")


def _default_bind_graph_memory(graph: Any, annotations: Any, edges: Any = None) -> ContextManager[Any]:
    """Bind graph + annotations + edge labels onto the active contextvars."""
    try:
        mod = importlib.import_module("evariste.services.graph_load")
        fn = getattr(mod, "bind_graph_memory", None)
        if fn is not None:
            return fn(graph, annotations, edges)
    except Exception:
        pass

    from evariste_core.graph.model import reset_active_graph, set_active_graph
    from evariste_core.scanner.engine import (
        reset_active_annotations,
        reset_active_edge_annotations,
        set_active_annotations,
        set_active_edge_annotations,
    )

    @contextmanager
    def _cm() -> Iterator[None]:
        g_tok = set_active_graph(graph)
        a_tok = set_active_annotations(annotations)
        e_tok = set_active_edge_annotations(edges) if edges is not None else None
        try:
            yield
        finally:
            if e_tok is not None:
                reset_active_edge_annotations(e_tok)
            reset_active_annotations(a_tok)
            reset_active_graph(g_tok)

    return _cm()


def _default_activity_module() -> Optional[Any]:
    try:
        return importlib.import_module("evariste.services.activity")
    except Exception:
        return None


def _default_linked_session_cls() -> Optional[Any]:
    try:
        mod = importlib.import_module("evariste.services.live_link")
        return getattr(mod, "LinkedSession", None)
    except Exception:
        return None


def _default_ws_close_reason(exc: Exception) -> Optional[str]:
    """Map host-app auth exceptions (e.g. TenantSuspended/TenantNotFound) to WS close reasons."""
    name = type(exc).__name__
    if name == "TenantSuspended":
        return "subscription_inactive"
    if name == "TenantNotFound":
        return "invalid_key"
    if name == "TenantError":
        return "unauthorized"
    for cls in type(exc).__mro__:
        if cls.__name__ == "TenantSuspended":
            return "subscription_inactive"
        if cls.__name__ == "TenantNotFound":
            return "invalid_key"
        if cls.__name__ == "TenantError":
            return "unauthorized"
    return None


@dataclass
class CoreHooks:
    """Injectable host-application callbacks used by ``evariste_core``."""

    span: Callable[..., ContextManager[Any]] = _noop_span
    working_tree_dirty: Callable[[Path], bool] = _default_working_tree_dirty
    init_local_store: Callable[[Path], None] = _default_init_local_store
    prepare_sandbox_gateway: Callable[[Path, str], Tuple[str, str]] = _default_prepare_sandbox_gateway
    llm_providers: Callable[[], Any] = _default_llm_providers
    config_module: Callable[[], Any] = _default_config_module
    bind_graph_memory: Callable[..., ContextManager[Any]] = _default_bind_graph_memory
    activity_module: Callable[[], Optional[Any]] = _default_activity_module
    linked_session_cls: Callable[[], Optional[Any]] = _default_linked_session_cls
    ws_close_reason: Callable[[Exception], Optional[str]] = _default_ws_close_reason


_HOOKS = CoreHooks()


def get_hooks() -> CoreHooks:
    """Return the active :class:`CoreHooks` instance."""
    return _HOOKS


def configure_hooks(**overrides: Any) -> CoreHooks:
    """Override one or more host-app hooks on the active :class:`CoreHooks`."""
    for key, value in overrides.items():
        if not hasattr(_HOOKS, key):
            raise TypeError(f"Unknown CoreHooks field: {key!r}")
        if value is not None:
            setattr(_HOOKS, key, value)
    return _HOOKS
