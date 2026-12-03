"""
Tests for the JavaScript / TypeScript / JSX / TSX scanner
(:mod:`evariste.scanner.languages.typescript`).

These tests are *behavioural*: they exercise the full ``scan()``
dispatch pipeline (so a regression in scan-time language routing also
fails here) and assert on the public :class:`Graph` shape, not on the
internal tree-sitter node types — that way a tree-sitter grammar update
that re-labels a node type breaks at the right level (we'll fix the
visitor) instead of cascading into hundreds of test failures.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

# Skip the whole module cleanly when tree-sitter isn't available
# (mostly relevant on minimal CI environments — the dev requirements
# include the grammars).
pytest.importorskip("tree_sitter")
pytest.importorskip("tree_sitter_javascript")
pytest.importorskip("tree_sitter_typescript")

from evariste.scanner.engine import Graph, scan


def _write(p: Path, content: str) -> None:
    p.write_text(textwrap.dedent(content).lstrip("\n"))


def test_scans_function_declaration_and_call_edge(tmp_path: Path) -> None:
    """A bog-standard function calling another function in the same file
    should produce: two function nodes, two ``contains`` edges from the
    module, and one ``call`` edge between them."""
    _write(tmp_path / "app.js", """
        function greet(name) {
          return `hi ${name}`;
        }

        function main() {
          return greet('world');
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)

    ids = {nid for nid in g.nodes}
    assert "app" in ids                          # the module
    assert "app.greet" in ids
    assert "app.main" in ids

    contains = [(e.source, e.target) for e in g.edges if e.kind == "contains"]
    assert ("app", "app.greet") in contains
    assert ("app", "app.main") in contains

    calls = [(e.source, e.target) for e in g.edges if e.kind == "call"]
    # ``main`` calls ``greet``; the visitor resolves to the same-module id.
    assert ("app.main", "app.greet") in calls


def test_scans_arrow_function_assigned_to_const(tmp_path: Path) -> None:
    """Modern JS uses ``const fn = () => ...`` more than ``function fn``;
    the visitor must treat both shapes equally so callers don't
    accidentally see ``half a codebase``."""
    _write(tmp_path / "util.js", """
        const square = (x) => x * x;

        const sumOfSquares = (a, b) => square(a) + square(b);
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    ids = set(g.nodes)
    assert "util.square" in ids
    assert "util.sumOfSquares" in ids
    calls = [(e.source, e.target) for e in g.edges if e.kind == "call"]
    # ``sumOfSquares`` calls ``square`` — recorded as a call edge.
    assert ("util.sumOfSquares", "util.square") in calls


def test_class_with_methods_and_method_call(tmp_path: Path) -> None:
    """``class`` declarations should produce a class node, every method
    should attach as a ``function`` child via a ``contains`` edge, and
    intra-class ``this.foo()`` calls should resolve by tail-name."""
    _write(tmp_path / "store.js", """
        class Counter {
          constructor() {
            this.value = 0;
          }
          inc() {
            this.value += 1;
            this.log();
          }
          log() {
            console.log(this.value);
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    ids = set(g.nodes)
    assert "store.Counter" in ids
    assert "store.Counter.inc" in ids
    assert "store.Counter.log" in ids
    contains = [(e.source, e.target) for e in g.edges if e.kind == "contains"]
    assert ("store.Counter", "store.Counter.inc") in contains
    assert ("store.Counter", "store.Counter.log") in contains
    # ``inc`` calls ``log`` (tail-resolved) and ``console.log`` (kept as
    # placeholder ``log``). Both appear as call edges from inc.
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("store.Counter.inc", "store.Counter.log") in calls


def test_jsx_render_emits_call_edge(tmp_path: Path) -> None:
    """``<Button />`` is the React way of calling ``Button``. We emit it
    as a ``call`` edge so ``inspect``/``links`` find component fan-in
    correctly. Lowercase HTML tags (``<div>``, ``<span>``) are
    deliberately skipped — they're not user components."""
    _write(tmp_path / "Page.jsx", """
        function Button(props) {
          return <button>{props.label}</button>;
        }

        function Page() {
          return (
            <div>
              <Button label="ok" />
              <Button label="cancel" />
            </div>
          );
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    ids = set(g.nodes)
    assert "Page.Button" in ids
    assert "Page.Page" in ids
    calls = [(e.source, e.target) for e in g.edges if e.kind == "call"]
    # Page renders Button — that's the call we care about. No edge to
    # ``div`` (lowercase tags are HTML, not user components).
    assert ("Page.Page", "Page.Button") in calls
    assert all(t != "div" for _, t in calls), \
        "lowercase HTML elements must not produce call edges"


def test_express_endpoint_registration_upgrades_handler(tmp_path: Path) -> None:
    """``app.get('/users', listUsers)`` should retag ``listUsers`` as
    ``kind="endpoint"`` with route ``"GET /users"`` — the same shape
    Python's FastAPI/Flask detector emits, so ``list_endpoints`` works
    cross-language without a single change."""
    _write(tmp_path / "server.js", """
        function listUsers(req, res) {
          res.json([]);
        }
        function createUser(req, res) {
          res.status(201).end();
        }

        const app = express();
        app.get('/users', listUsers);
        app.post('/users', createUser);
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    list_node = g.nodes.get("server.listUsers")
    create_node = g.nodes.get("server.createUser")
    assert list_node is not None and list_node.kind == "endpoint"
    assert list_node.route == "GET /users"
    assert create_node is not None and create_node.kind == "endpoint"
    assert create_node.route == "POST /users"


def test_typescript_with_type_annotations_parses(tmp_path: Path) -> None:
    """Plain TS (not TSX) — verify that the .ts grammar handles type
    annotations without crashing the visitor.  The output graph
    should include the function and the call, type info ignored."""
    _write(tmp_path / "math.ts", """
        function add(a: number, b: number): number {
          return a + b;
        }

        function double(x: number): number {
          return add(x, x);
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    ids = set(g.nodes)
    assert "math.add" in ids
    assert "math.double" in ids
    calls = [(e.source, e.target) for e in g.edges if e.kind == "call"]
    assert ("math.double", "math.add") in calls


def test_tsx_react_component_scans(tmp_path: Path) -> None:
    """End-to-end: a typed React component using JSX. The visitor must
    pick up the function, the class-style props interface (we ignore
    types but mustn't crash), and the JSX render."""
    _write(tmp_path / "App.tsx", """
        interface Props {
          name: string;
        }

        function Welcome({ name }: Props) {
          return <h1>Hello {name}</h1>;
        }

        export default function App() {
          return <Welcome name="world" />;
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    ids = set(g.nodes)
    assert "App.Welcome" in ids
    assert "App.App" in ids
    calls = [(e.source, e.target) for e in g.edges if e.kind == "call"]
    assert ("App.App", "App.Welcome") in calls


def test_index_file_collapses_to_directory_module_name(tmp_path: Path) -> None:
    """Node module-resolution treats ``foo/index.js`` as the module
    ``foo``. The qname mapper should match that mental model so callers
    of ``import './components'`` find the right node."""
    pkg = tmp_path / "components"
    pkg.mkdir()
    _write(pkg / "index.ts", """
        export function Header() {}
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    # File ``components/index.ts`` should produce a module node ``components``,
    # NOT ``components.index``.
    assert "components" in g.nodes
    assert "components.Header" in g.nodes
    assert "components.index" not in g.nodes


def test_python_path_unaffected_when_languages_filter_ts_only(tmp_path: Path) -> None:
    """Mixing a .py and a .js: with ``languages=('ts',)`` the Python file
    is silently ignored. Useful for separating frontend/backend graphs
    in a polyglot monorepo."""
    _write(tmp_path / "server.py", "def py_only():\n    return 1\n")
    _write(tmp_path / "client.js", "function jsOnly() { return 1; }")
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    assert "server.py_only" not in g.nodes
    assert "client.jsOnly" in g.nodes


def test_named_import_resolves_cross_file_call(tmp_path: Path) -> None:
    """``import { add } from './math'`` followed by ``add()`` should
    produce a call edge from the caller to the *fully-qualified*
    ``math.add`` — not a bare-name placeholder. This is the single
    biggest correctness win for JS/TS analysis: before the import map
    landed, ``dust`` would flag every cross-file consumer as dead."""
    _write(tmp_path / "math.ts", """
        export function add(a, b) { return a + b; }
        export function sub(a, b) { return a - b; }
    """)
    _write(tmp_path / "app.ts", """
        import { add } from './math';
        function main() { return add(1, 2); }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("app.main", "math.add") in calls
    # ``sub`` was never imported → genuinely orphan.
    callers = [e for e in g.edges if e.kind == "call" and e.target == "math.sub"]
    assert callers == []


def test_aliased_import_resolves_via_alias(tmp_path: Path) -> None:
    """``import { add as plus } from './math'`` then ``plus()`` should
    resolve to ``math.add`` (the *real* exported name), not
    ``math.plus`` (the local alias). The alias is purely a binding
    rename in the importing file."""
    _write(tmp_path / "math.ts", """
        export function add(a, b) { return a + b; }
    """)
    _write(tmp_path / "app.ts", """
        import { add as plus } from './math';
        function main() { return plus(1, 2); }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("app.main", "math.add") in calls


def test_default_import_resolves(tmp_path: Path) -> None:
    """``import App from './App'`` then ``App()`` should resolve to
    ``App.App`` (the convention: ``export default function App()``).
    A miss is acceptable (just a placeholder); a hit catches the
    most common React/component pattern."""
    _write(tmp_path / "App.tsx", """
        export default function App() { return <div/>; }
    """)
    _write(tmp_path / "main.tsx", """
        import App from './App';
        function root() { return <App />; }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("main.root", "App.App") in calls


def test_bare_import_specifier_is_skipped(tmp_path: Path) -> None:
    """``import { useState } from 'react'`` should *not* bind
    ``useState`` to ``react.useState`` in the import map — ``react``
    is an npm package outside our scan, and binding it would emit
    edges to phantom nodes that the prune pass has to clean up.
    Better to leave the call as a placeholder."""
    _write(tmp_path / "App.tsx", """
        import { useState } from 'react';
        function App() {
          const [x] = useState(0);
          return <div/>;
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    # The call to useState should NOT have a "react.useState" target
    # — bare specifiers don't populate the import map.
    targets = {e.target for e in g.edges if e.kind == "call" and e.source == "App.App"}
    assert "react.useState" not in targets
    # Bare-name placeholder is fine.
    assert "useState" in targets or len(targets) == 0


def test_relative_parent_path_imports_resolve(tmp_path: Path) -> None:
    """``import { foo } from '../shared/util'`` from a nested file
    should resolve relative to the file's location, not the scan root.
    Real-world JS apps have heavy ``../../something`` paths."""
    sub = tmp_path / "src" / "components"
    sub.mkdir(parents=True)
    shared = tmp_path / "src" / "shared"
    shared.mkdir(parents=True)
    _write(shared / "util.ts", """
        export function helper() { return 1; }
    """)
    _write(sub / "Button.tsx", """
        import { helper } from '../shared/util';
        function Button() { return helper(); }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("src.components.Button.Button", "src.shared.util.helper") in calls


def test_var_type_tracking_resolves_member_call(tmp_path: Path) -> None:
    """``const u = new Util()`` then ``u.greet()`` should resolve to
    ``Util.greet`` cross-class. This is the type-inference shortcut
    that turns dust from "every method called via an instance is
    dead" into actually-meaningful output."""
    _write(tmp_path / "util.ts", """
        export class Util {
          greet() { return 'hi'; }
          unused() { return 'no'; }
        }
    """)
    _write(tmp_path / "app.ts", """
        import { Util } from './util';
        function main() {
          const u = new Util();
          return u.greet();
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("app.main", "util.Util.greet") in calls
    # unused() is genuinely dead and should still be flagged.
    target_set = {e.target for e in g.edges if e.kind == "call"}
    assert "util.Util.unused" not in target_set


def test_typescript_annotation_drives_var_type(tmp_path: Path) -> None:
    """When the initialiser is opaque (a function call), the TS type
    annotation is the ground truth: ``const s: Service = makeIt()``
    means ``s`` has type ``Service`` even if we couldn't infer it
    from ``makeIt``."""
    _write(tmp_path / "service.ts", """
        export class Service {
          run() { return 1; }
        }
        export function makeIt(): Service { return new Service(); }
    """)
    _write(tmp_path / "app.ts", """
        import { Service, makeIt } from './service';
        function main() {
          const s: Service = makeIt();
          return s.run();
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("app.main", "service.Service.run") in calls


def test_ts_files_dont_pollute_python_only_scan(tmp_path: Path) -> None:
    """Symmetric: a Python user with a stray ``vendored.js`` in the repo
    must still get a Python-only graph when they pass
    ``languages=('python',)`` (or rely on the v0 default which is
    multi-language — they'd just get both)."""
    _write(tmp_path / "core.py", "def core_fn():\n    return 1\n")
    _write(tmp_path / "leftover.js", "function jsThing() {}")
    g = Graph()
    scan(tmp_path, graph=g, languages=("python",), external=True)
    assert "core.core_fn" in g.nodes
    assert "leftover.jsThing" not in g.nodes


# --------------------------------------------------------------------------- #
# NestJS endpoints                                                            #
# --------------------------------------------------------------------------- #


def test_nestjs_controller_with_get_post(tmp_path: Path) -> None:
    """``@Controller('/users')`` + ``@Get(':id')`` / ``@Post()`` on
    methods compose to ``GET /users/:id`` / ``POST /users`` routes."""
    _write(tmp_path / "users.controller.ts", """
        function Controller(p: string) { return (c: any) => c; }
        function Get(p?: string) { return (c: any, k: string) => {}; }
        function Post(p?: string) { return (c: any, k: string) => {}; }

        @Controller('/users')
        class UsersController {
          @Get(':id')
          findOne(id: string) { return id; }

          @Post()
          create() { return 'ok'; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    find_node = g.nodes["users.controller.UsersController.findOne"]
    create_node = g.nodes["users.controller.UsersController.create"]
    assert find_node.kind == "endpoint"
    assert find_node.route == "GET /users/:id"
    assert create_node.kind == "endpoint"
    assert create_node.route == "POST /users"


# --------------------------------------------------------------------------- #
# Generics unwrapping                                                         #
# --------------------------------------------------------------------------- #


def test_promise_type_unwraps_to_inner(tmp_path: Path) -> None:
    """``const u: Promise<User> = ...`` followed by ``await``-style
    method access should track the inner ``User``. We don't grok
    ``await`` syntax for this test, but we do confirm the var-type
    tracking attribute resolves correctly when the awaited value is
    re-assigned."""
    _write(tmp_path / "model.ts", """
        export class User {
          getName() { return 'x'; }
        }
    """)
    _write(tmp_path / "caller.ts", """
        import { User } from './model';
        async function run() {
          const u: User = (await something()) as User;
          return u.getName();
        }
        function something(): Promise<User> { return null as any; }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("caller.run", "model.User.getName") in calls


# --------------------------------------------------------------------------- #
# Multi-hop field-access chain                                                #
# --------------------------------------------------------------------------- #


def test_two_hop_chain_resolves_via_field_types(tmp_path: Path) -> None:
    """``this.svc.repo.find()`` resolves to ``Repo.find`` by walking
    the chain through declared field types. Mirrors the Java test."""
    _write(tmp_path / "repo.ts", """
        export class Repo {
          find(id: string) { return id; }
        }
    """)
    _write(tmp_path / "service.ts", """
        import { Repo } from './repo';
        export class Service {
          repo: Repo = new Repo();
        }
    """)
    _write(tmp_path / "controller.ts", """
        import { Service } from './service';
        export class Controller {
          svc: Service = new Service();
          run(id: string) {
            return this.svc.repo.find(id);
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("controller.Controller.run", "repo.Repo.find") in calls


# --------------------------------------------------------------------------- #
# tsconfig.json path aliases                                                  #
# --------------------------------------------------------------------------- #


def test_tsconfig_path_alias_resolves_import(tmp_path: Path) -> None:
    """``import { x } from '@/lib/util'`` resolves through the
    project's ``tsconfig.json`` ``compilerOptions.paths`` map.

    Most Next.js / Vite repos lean on this alias; without the
    resolver, every ``@/`` import would silently fall off the graph.
    """
    (tmp_path / "src" / "lib").mkdir(parents=True)
    _write(tmp_path / "tsconfig.json", """
        {
          "compilerOptions": {
            "baseUrl": ".",
            "paths": {
              "@/*": ["src/*"]
            }
          }
        }
    """)
    _write(tmp_path / "src" / "lib" / "util.ts", """
        export function helper() { return 1; }
    """)
    _write(tmp_path / "src" / "app.ts", """
        import { helper } from '@/lib/util';
        export function run() { return helper(); }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("src.app.run", "src.lib.util.helper") in calls


def test_tsconfig_jsonc_with_comments_parses(tmp_path: Path) -> None:
    """``tsconfig.json`` allows ``//`` comments; we strip them before
    JSON parsing so the alias map is read correctly."""
    (tmp_path / "src").mkdir(parents=True)
    _write(tmp_path / "tsconfig.json", """
        {
          // Inline comment.
          "compilerOptions": {
            /* Block
               comment */
            "baseUrl": ".",
            "paths": {
              "~/*": ["src/*"],
            },
          },
        }
    """)
    _write(tmp_path / "src" / "lib.ts", """
        export function fn() { return 1; }
    """)
    _write(tmp_path / "src" / "app.ts", """
        import { fn } from '~/lib';
        export function run() { return fn(); }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("src.app.run", "src.lib.fn") in calls


# --------------------------------------------------------------------------- #
# Next.js directives                                                          #
# --------------------------------------------------------------------------- #


def test_use_client_directive_recorded_on_module(tmp_path: Path) -> None:
    """``"use client"`` at the top of a file lands on the module
    node's decorators list so seek/inspect can surface it."""
    _write(tmp_path / "Button.tsx", """
        'use client';

        export function Button() { return <button/>; }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    mod = g.nodes["Button"]
    assert mod.kind == "module"
    assert "use client" in mod.decorators


def test_use_server_directive_recorded(tmp_path: Path) -> None:
    """Same as above for ``"use server"`` — used by Next.js Server
    Actions."""
    _write(tmp_path / "actions.ts", """
        "use server";

        export async function login() {}
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    assert "use server" in g.nodes["actions"].decorators


# --------------------------------------------------------------------------- #
# TS namespaces, enums                                                        #
# --------------------------------------------------------------------------- #


def test_namespace_emits_class_node_with_member_calls(tmp_path: Path) -> None:
    """``namespace Foo { export function bar() {} }`` becomes a class
    node ``Foo`` with a contained function ``Foo.bar``."""
    _write(tmp_path / "ns.ts", """
        namespace MathHelpers {
          export function add(a: number, b: number) { return a + b; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    assert "ns.MathHelpers" in g.nodes
    assert "ns.MathHelpers.add" in g.nodes
    assert g.nodes["ns.MathHelpers"].kind == "class"
    assert g.nodes["ns.MathHelpers.add"].kind == "function"


def test_enum_members_become_searchable_nodes(tmp_path: Path) -> None:
    """``enum Color { Red, Green = 'g' }`` produces a class node
    ``Color`` and one function-kinded node per member so ``seek``
    can find ``Red`` / ``Green`` by name."""
    _write(tmp_path / "color.ts", """
        export enum Color {
          Red,
          Green = 'g',
          Blue = 'b',
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    assert "color.Color" in g.nodes
    assert "color.Color.Red" in g.nodes
    assert "color.Color.Green" in g.nodes
    assert "color.Color.Blue" in g.nodes


# --------------------------------------------------------------------------- #
# React rules-of-hooks linter                                                 #
# --------------------------------------------------------------------------- #


def test_react_hooks_finds_missing_deps(tmp_path: Path) -> None:
    """``useEffect(() => fn(state), [])`` — ``state`` is referenced but
    not in the deps array. Should be flagged by find_hook_issues."""
    from evariste.scanner.languages import typescript as static_ts
    _write(tmp_path / "Comp.tsx", """
        function Comp() {
          const state = 1;
          useEffect(() => { fn(state); }, []);
          return null;
        }
        function fn(x: number) {}
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    findings = static_ts.find_hook_issues(g)
    assert any(
        "state" in f.get("missing", [])
        for f in findings
    ), f"expected state in missing deps; got {findings!r}"


def test_react_hooks_correct_deps_no_finding(tmp_path: Path) -> None:
    """When every used identifier is in the deps array (and only those
    are), no finding should be emitted."""
    from evariste.scanner.languages import typescript as static_ts
    _write(tmp_path / "Good.tsx", """
        function Good() {
          const state = 1;
          useEffect(() => { fn(state); }, [state]);
          return null;
        }
        function fn(x: number) {}
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    findings = static_ts.find_hook_issues(g)
    # No missing, no unused.
    for f in findings:
        assert not f.get("missing"), f"unexpected missing: {f!r}"
        assert not f.get("unused"), f"unexpected unused: {f!r}"


def test_react_hooks_unused_dep_flagged(tmp_path: Path) -> None:
    """A memo dep that the callback never reads appears in ``unused``;
    an extra effect dep is a deliberate re-run trigger and does not."""
    from evariste.scanner.languages import typescript as static_ts
    _write(tmp_path / "Stale.tsx", """
        function Stale() {
          const a = 1, b = 2;
          const v = useMemo(() => fn(a), [a, b]);
          useEffect(() => { fn(a); }, [a, b]);
          return v;
        }
        function fn(x: number) {}
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("ts",), external=True)
    unused = {f["hook"]: f.get("unused", []) for f in static_ts.find_hook_issues(g)}
    assert unused == {"useMemo": ["b"]}, unused


def test_call_on_hook_result_reaches_the_returned_method(tmp_path: Path) -> None:
    (tmp_path / "src/api").mkdir(parents=True)
    (tmp_path / "src/pages").mkdir()
    _write(tmp_path / "src/api/client.ts", """
        import { useMemo } from 'react';
        export function useApi() {
          return useMemo(() => ({
            async detachRepo(id: string) { return id; },
            list() { return []; },
          }), []);
        }
    """)
    _write(tmp_path / "src/pages/Page.tsx", """
        import { useApi } from '../api/client';
        export function Page() {
          const api = useApi();
          const rows = api.list();
          rows.map((r: any) => r);
          return api.detachRepo('x');
        }
    """)
    g = Graph()
    scan(str(tmp_path), graph=g)
    calls = {(e.source.rsplit(".", 1)[-1], e.target) for e in g.edges if e.kind == "call"}
    assert ("Page", "src.api.client.useApi.detachRepo") in calls
    assert ("Page", "src.api.client.useApi.list") in calls
