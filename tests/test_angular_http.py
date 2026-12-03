"""HTTP calls that go through wrapper functions and URL constants.

Real frontends rarely call ``fetch('/literal')``. They call a helper
(``apiFetch(API.users)``, an Angular service taking ``{ url, item }``)
that eventually hits ``fetch`` / ``HttpClient`` with a URL built from
a base plus a parameter. The scanner must infer which functions are
wrappers from their bodies — no helper names are hard-coded — and
resolve the URL constants passed at each call site.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from evariste.scanner.engine import Graph, scan


def _write(p: Path, text: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return p


def _scan_ts(tmp_path: Path, files: dict[str, str], *, extra_py: str | None = None) -> Graph:
    pytest.importorskip("tree_sitter_typescript")
    for name, source in files.items():
        _write(tmp_path / name, source)
    if extra_py:
        _write(tmp_path / "be" / "app.py", extra_py)
    g = Graph()
    scan(str(tmp_path), graph=g)
    return g


def _http_pairs(g: Graph) -> set[tuple[str, str]]:
    return {(e.source, e.target) for e in g.edges if e.kind == "calls_http"}


# An Angular service where the public method forwards
# its options object to a private one that picks the verb at runtime
# and calls HttpClient with ``BASE + url``.
_SERVICE = """
    const BASE_URL = environment.apiUrl;

    class Conn {
      api: string;
      constructor(p: any) { this.api = BASE_URL + p.url + (p.code || ''); }
    }

    export class SomeService {
      async send(parameters: any) {
        return this.dispatch(parameters);
      }
      private dispatch(p: any) {
        const c = new Conn(p);
        if (p.item && p.code) { return this.http.put(c.api, p.item); }
        if (p.item) { return this.http.post(c.api, p.item); }
        if (p.code) { return this.http.delete(c.api); }
        return this.http.get(c.api);
      }
    }
"""

_URLS = """
    export class Urls {
      public static urlPaymentProfiles = "Payment/profiles";
      public static urlLogin = "login/";
      public static urlGetCompany = "Companies/Login/";
      public static urlCompanies = "Companies/";
    }
"""


def test_inferred_wrapper_resolves_class_constant(tmp_path: Path) -> None:
    g = _scan_ts(tmp_path, {
        "src/service.ts": _SERVICE,
        "src/urls.ts": _URLS,
        "src/profiles.ts": """
            export class PaymentProfilesComponent {
              async load() {
                await this.global.svc.send({
                  url: this.global.urls.urlPaymentProfiles,
                  destination: 'login',
                });
              }
            }
        """,
    })
    call = g.nodes["src.profiles.PaymentProfilesComponent.load"].http_calls[0]
    assert call["client"] == "send"
    assert call["url"] == "/Payment/profiles"
    # The wrapper uses four verbs, so the site's verb is unknown; the
    # absence of a body key is kept as a hint for the linker.
    assert call["method"] == "*"
    assert call["has_body"] is False


def test_body_key_is_a_hint(tmp_path: Path) -> None:
    g = _scan_ts(tmp_path, {
        "src/service.ts": _SERVICE,
        "src/urls.ts": _URLS,
        "src/login.ts": """
            export class LoginComponent {
              async submit(form: any) {
                await this.global.svc.send({ url: this.global.urls.urlLogin, item: form });
              }
            }
        """,
    })
    call = g.nodes["src.login.LoginComponent.submit"].http_calls[0]
    assert call["url"] == "/login/"
    assert call["has_body"] is True


def test_concat_suffixes_become_wildcards(tmp_path: Path) -> None:
    g = _scan_ts(tmp_path, {
        "src/service.ts": _SERVICE,
        "src/urls.ts": _URLS,
        "src/login.ts": """
            export class LoginComponent {
              async lookup(email: string) {
                await this.global.svc.send({
                  url: this.global.urls.urlGetCompany + encodeURIComponent(email),
                });
              }
              async company(id: string) {
                await this.global.svc.send({ url: this.global.urls.urlCompanies + id });
              }
            }
        """,
    })
    assert g.nodes["src.login.LoginComponent.lookup"].http_calls[0]["url"] == "/Companies/Login/{}"
    assert g.nodes["src.login.LoginComponent.company"].http_calls[0]["url"] == "/Companies/{}"


def test_has_body_picks_between_same_path_routes(tmp_path: Path) -> None:
    g = _scan_ts(
        tmp_path,
        {
            "fe/service.ts": _SERVICE,
            "fe/urls.ts": _URLS,
            "fe/profiles.ts": """
                export class PaymentProfilesComponent {
                  async load() {
                    await this.global.svc.send({ url: this.global.urls.urlPaymentProfiles });
                  }
                  async save(p: any) {
                    await this.global.svc.send({ url: this.global.urls.urlPaymentProfiles, item: p });
                  }
                }
            """,
        },
        extra_py="""
            from fastapi import FastAPI
            app = FastAPI()

            @app.get("/Payment/profiles")
            def get_profiles():
                return []

            @app.post("/Payment/profiles")
            def create_profile():
                return {}
        """,
    )
    pairs = _http_pairs(g)
    load = "fe.profiles.PaymentProfilesComponent.load"
    save = "fe.profiles.PaymentProfilesComponent.save"
    assert (load, "be.app.get_profiles") in pairs
    assert (load, "be.app.create_profile") not in pairs
    assert (save, "be.app.create_profile") in pairs
    assert (save, "be.app.get_profiles") not in pairs


def test_literal_segment_beats_route_parameter(tmp_path: Path) -> None:
    g = _scan_ts(
        tmp_path,
        {
            "fe/api.ts": """
                export function profiles() { return fetch('/Payment/profiles'); }
                export function one(id: string) { return fetch(`/Payment/${id}`); }
            """,
        },
        extra_py="""
            from fastapi import FastAPI
            app = FastAPI()

            @app.get("/Payment/profiles")
            def get_profiles():
                return []

            @app.get("/Payment/{pid}")
            def get_payment(pid: str):
                return {}
        """,
    )
    pairs = _http_pairs(g)
    assert ("fe.api.profiles", "be.app.get_profiles") in pairs
    assert ("fe.api.profiles", "be.app.get_payment") not in pairs
    assert ("fe.api.one", "be.app.get_payment") in pairs
    assert ("fe.api.one", "be.app.get_profiles") not in pairs


def test_fetch_wrapper_with_module_constants(tmp_path: Path) -> None:
    """React-style: ``apiFetch(API.users)`` over ``fetch(BASE + path)``."""
    g = _scan_ts(tmp_path, {
        "src/api.ts": """
            const BASE = import.meta.env.VITE_API;
            export const API = {
              users: '/api/users',
              orders: { list: '/api/orders' },
            } as const;
            export async function apiFetch(path: string, init?: RequestInit) {
              const res = await fetch(`${BASE}${path}`, init);
              return res.json();
            }
            export function getJson(path: string) {
              return apiFetch(path, { method: 'GET' });
            }
        """,
        "src/users.ts": """
            import { API, apiFetch, getJson } from './api';
            export function loadUsers() { return apiFetch(API.users); }
            export function loadOrders() { return getJson(API.orders.list); }
            export function loadOne(id: string) { return apiFetch(`${API.users}/${id}`); }
        """,
    })
    assert g.nodes["src.users.loadUsers"].http_calls[0]["url"] == "/api/users"
    assert g.nodes["src.users.loadOrders"].http_calls[0]["url"] == "/api/orders"
    assert g.nodes["src.users.loadOne"].http_calls[0]["url"] == "/api/users/{}"
    # Wrapper bodies themselves don't get a bogus "/{}" call.
    assert not g.nodes["src.api.apiFetch"].http_calls


def test_single_verb_wrapper_passes_its_verb(tmp_path: Path) -> None:
    g = _scan_ts(tmp_path, {
        "src/api.service.ts": """
            export class ApiService {
              remove(endpoint: string) { return this.http.delete(environment.base + endpoint); }
            }
        """,
        "src/item.ts": """
            export class ItemComponent {
              drop(id: string) { return this.api.remove('/items/' + id); }
            }
        """,
    })
    call = g.nodes["src.item.ItemComponent.drop"].http_calls[0]
    assert call["method"] == "DELETE"
    assert call["url"] == "/items/{}"


def test_unknown_base_is_dropped_on_primitive(tmp_path: Path) -> None:
    g = _scan_ts(tmp_path, {
        "src/api.ts": """
            export class Api {
              load() { return this.http.get(environment.apiUrl + '/api/users'); }
            }
        """,
    })
    call = g.nodes["src.api.Api.load"].http_calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "/api/users"


def test_this_http_get_literal_captured(tmp_path: Path) -> None:
    """Angular HttpClient is ``this.http.get(url)``, not a bare ``http``."""
    g = _scan_ts(tmp_path, {
        "src/api.ts": """
            export class Api {
              load() {
                return this.http.get('/Payment/profiles');
              }
            }
        """,
    })
    call = g.nodes["src.api.Api.load"].http_calls[0]
    assert call["method"] == "GET"
    assert call["url"] == "/Payment/profiles"
    assert call["client"] == "http"
