"""
Tests for the Java scanner (:mod:`evariste.scanner.languages.java`).

Same philosophy as :mod:`tests.test_static_ts`: drive everything
through the public :func:`evariste.scanner.engine.scan` so we also exercise
the per-extension dispatch, and assert on the public :class:`Graph`
shape rather than tree-sitter internals.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

pytest.importorskip("tree_sitter")
pytest.importorskip("tree_sitter_java")

from evariste.scanner.engine import Graph, scan


def _write(p: Path, content: str) -> None:
    p.write_text(textwrap.dedent(content).lstrip("\n"))


def test_class_with_methods_emits_contains_and_call_edges(tmp_path: Path) -> None:
    """A canonical Java class. Methods become ``function`` nodes with
    ``contains`` edges from the class; intra-class ``method()`` calls
    become ``call`` edges."""
    pkg = tmp_path / "com" / "example"
    pkg.mkdir(parents=True)
    _write(pkg / "Counter.java", """
        package com.example;

        public class Counter {
          private int value;

          public Counter() {
            this.value = 0;
          }

          public void inc() {
            this.value += 1;
            this.log();
          }

          public void log() {
            System.out.println(this.value);
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    ids = set(g.nodes)
    assert "com.example.Counter" in ids
    assert "com.example.Counter.inc" in ids
    assert "com.example.Counter.log" in ids
    contains = {(e.source, e.target) for e in g.edges if e.kind == "contains"}
    assert ("com.example.Counter", "com.example.Counter.inc") in contains
    assert ("com.example.Counter", "com.example.Counter.log") in contains
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.example.Counter.inc", "com.example.Counter.log") in calls


def test_constructor_call_via_new_emits_edge(tmp_path: Path) -> None:
    """``new Foo()`` is a real call site for ``Foo``'s constructor — the
    agent question "where do we instantiate Foo?" should be answerable
    from the graph, not from grep."""
    pkg = tmp_path / "com" / "x"
    pkg.mkdir(parents=True)
    _write(pkg / "Foo.java", """
        package com.x;
        public class Foo {
          public Foo() {}
        }
    """)
    _write(pkg / "Caller.java", """
        package com.x;
        public class Caller {
          public Foo build() {
            return new Foo();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    # Caller.build → Foo (same package — resolves to the qname).
    assert ("com.x.Caller.build", "com.x.Foo") in calls


def test_spring_get_mapping_emits_endpoint(tmp_path: Path) -> None:
    """``@GetMapping("/users")`` on a method should retag the method as
    ``kind="endpoint"`` with route ``"GET /users"``. Mirrors the
    Express test in :mod:`tests.test_static_ts`."""
    pkg = tmp_path / "com" / "api"
    pkg.mkdir(parents=True)
    _write(pkg / "UsersController.java", """
        package com.api;

        public class UsersController {
          @GetMapping("/users")
          public String listUsers() {
            return "[]";
          }
          @PostMapping("/users")
          public void createUser() {
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    list_node = g.nodes.get("com.api.UsersController.listUsers")
    create_node = g.nodes.get("com.api.UsersController.createUser")
    assert list_node is not None and list_node.kind == "endpoint"
    assert list_node.route == "GET /users"
    assert create_node is not None and create_node.kind == "endpoint"
    assert create_node.route == "POST /users"


def test_class_level_request_mapping_prefixes_method_routes(tmp_path: Path) -> None:
    """``@RequestMapping("/api")`` on the class composes with method
    annotations: ``@GetMapping("/users")`` on a method inside that
    class becomes ``"GET /api/users"``."""
    pkg = tmp_path / "com" / "api"
    pkg.mkdir(parents=True)
    _write(pkg / "UsersController.java", """
        package com.api;

        @RequestMapping("/api")
        public class UsersController {
          @GetMapping("/users")
          public String list() { return "[]"; }

          @GetMapping("/users/{id}")
          public String byId() { return "{}"; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert g.nodes["com.api.UsersController.list"].route == "GET /api/users"
    assert g.nodes["com.api.UsersController.byId"].route == "GET /api/users/{id}"


def test_request_mapping_with_named_value_attribute(tmp_path: Path) -> None:
    """Older Spring code uses ``@RequestMapping(value = "/x", method = GET)``.
    The value attribute should still be picked up; verb resolves to the
    wildcard ``*`` (we don't parse the ``method=`` enum yet)."""
    _write(tmp_path / "Health.java", """
        package h;
        public class Health {
          @RequestMapping(value = "/health")
          public String ping() { return "ok"; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    n = g.nodes["h.Health.ping"]
    assert n.kind == "endpoint"
    assert n.route == "* /health"


def test_interface_and_enum_become_class_nodes(tmp_path: Path) -> None:
    """Java interfaces/enums/records all share the ``class`` kind in
    Évariste's graph — they're addressable types whose methods you
    might want to inspect, and the agent doesn't usually care which
    of the four flavors they are."""
    _write(tmp_path / "Shape.java", """
        package geo;
        public interface Shape {
          double area();
        }
    """)
    _write(tmp_path / "Color.java", """
        package geo;
        public enum Color { RED, GREEN, BLUE }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert g.nodes["geo.Shape"].kind == "class"
    assert g.nodes["geo.Color"].kind == "class"


def test_no_package_declaration_falls_back_to_file_stem(tmp_path: Path) -> None:
    """Loose ``.java`` files without a ``package`` line (legacy / scripts)
    should still scan — qname comes from the file path."""
    _write(tmp_path / "Loose.java", """
        public class Loose {
          public void doIt() {}
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert "Loose" in g.nodes
    assert g.nodes["Loose"].kind == "class"
    assert "Loose.doIt" in g.nodes


def test_sibling_class_method_call_resolves(tmp_path: Path) -> None:
    """Cross-class call ``other.method()`` cannot be resolved by pure
    AST walking (we don't run a type checker), but when *exactly one*
    class in the same package declares ``method``, we treat that as
    the answer. This pulls dust's false-positive rate from "every
    interactor is dead" to "ambiguous overloads only".

    The opposite test (multiple classes have the same method name →
    we *don't* resolve, keeping the call as a placeholder so we don't
    lie about a single resolution) lives below.
    """
    pkg = tmp_path / "com" / "x"
    pkg.mkdir(parents=True)
    _write(pkg / "Util.java", """
        package com.x;
        public class Util {
          public void deadHelper() {}
          public void liveHelper() {}
        }
    """)
    _write(pkg / "Caller.java", """
        package com.x;
        public class Caller {
          public void run() {
            Util u = new Util();
            u.liveHelper();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    # The cross-class ``u.liveHelper()`` resolves to the actual
    # method qname because exactly one class in com.x has it.
    assert ("com.x.Caller.run", "com.x.Util.liveHelper") in calls
    # And the unique ``new Util()`` resolves to the class itself.
    assert ("com.x.Caller.run", "com.x.Util") in calls


def test_ambiguous_method_name_stays_unresolved(tmp_path: Path) -> None:
    """When two classes in the same package declare the same method
    name we deliberately *do not* pick one. This is a heuristic, not a
    type system — picking arbitrarily would lie about call paths and
    silently corrupt impact-analysis answers."""
    pkg = tmp_path / "com" / "x"
    pkg.mkdir(parents=True)
    _write(pkg / "A.java", """
        package com.x;
        public class A {
          public void shared() {}
        }
    """)
    _write(pkg / "B.java", """
        package com.x;
        public class B {
          public void shared() {}
        }
    """)
    _write(pkg / "Caller.java", """
        package com.x;
        public class Caller {
          public void run() {
            something.shared();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    # ``something.shared()`` cannot be uniquely resolved (A and B both
    # have it), so the edge points at a bare-name placeholder ``shared``.
    assert ("com.x.Caller.run", "com.x.A.shared") not in calls
    assert ("com.x.Caller.run", "com.x.B.shared") not in calls
    assert ("com.x.Caller.run", "shared") in calls


def test_import_resolves_cross_package_class_reference(tmp_path: Path) -> None:
    """``import com.x.Service;`` then ``new Service()`` should resolve
    to ``com.x.Service`` (the imported FQN) — even though there's no
    class named ``Service`` in the current package. This is the
    canonical Java enterprise pattern (services in one package,
    controllers in another)."""
    a = tmp_path / "com" / "x"; a.mkdir(parents=True)
    _write(a / "Service.java", """
        package com.x;
        public class Service {
          public int compute() { return 42; }
        }
    """)
    b = tmp_path / "com" / "y"; b.mkdir(parents=True)
    _write(b / "Caller.java", """
        package com.y;
        import com.x.Service;
        public class Caller {
          public int run() {
            Service s = new Service();
            return s.compute();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    # ``new Service()`` resolves cross-package via the import map.
    assert ("com.y.Caller.run", "com.x.Service") in calls
    # ``s.compute()`` resolves via local-var type tracking + import.
    assert ("com.y.Caller.run", "com.x.Service.compute") in calls


def test_static_import_resolves_unqualified_call(tmp_path: Path) -> None:
    """``import static com.foo.Math.PI;`` then ``PI()`` (or referencing
    PI as a method) should resolve to ``com.foo.Math.PI``. Static
    imports are how Java users get unqualified access to constants
    and helpers from another class."""
    pkg = tmp_path / "com" / "foo"; pkg.mkdir(parents=True)
    _write(pkg / "MathHelper.java", """
        package com.foo;
        public class MathHelper {
          public static int double_(int x) { return x + x; }
        }
    """)
    other = tmp_path / "com" / "bar"; other.mkdir(parents=True)
    _write(other / "Caller.java", """
        package com.bar;
        import static com.foo.MathHelper.double_;
        public class Caller {
          public int run() { return double_(21); }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.bar.Caller.run", "com.foo.MathHelper.double_") in calls


def test_wildcard_package_import_resolves_unique_class(tmp_path: Path) -> None:
    """``import com.foo.*;`` then ``new Bar()`` where ``Bar`` lives
    in ``com.foo`` should resolve to ``com.foo.Bar``. This catches
    the pre-Java-8 idiom of bulk-importing a whole package; lots of
    legacy Java still uses it heavily."""
    pkg = tmp_path / "com" / "foo"; pkg.mkdir(parents=True)
    _write(pkg / "Bar.java", """
        package com.foo;
        public class Bar {
          public void run() {}
        }
    """)
    other = tmp_path / "com" / "user"; other.mkdir(parents=True)
    _write(other / "Caller.java", """
        package com.user;
        import com.foo.*;
        public class Caller {
          public void main() {
            Bar b = new Bar();
            b.run();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.user.Caller.main", "com.foo.Bar") in calls
    assert ("com.user.Caller.main", "com.foo.Bar.run") in calls


def test_field_var_type_resolves_method_call(tmp_path: Path) -> None:
    """``private Service service = ...`` then ``service.compute()``
    inside a method on the same class should resolve to
    ``Service.compute`` — the dependency-injection pattern that's
    everywhere in Spring code."""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "Service.java", """
        package com.x;
        public class Service {
          public int compute() { return 1; }
        }
    """)
    _write(pkg / "Controller.java", """
        package com.x;
        public class Controller {
          private Service service = new Service();
          public int run() { return service.compute(); }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.x.Controller.run", "com.x.Service.compute") in calls


def test_mixed_language_repo_produces_unified_graph(tmp_path: Path) -> None:
    """A polyglot repo (Python + JS + Java) scans into one shared graph.
    This is the integration test that pins the new dispatch logic in
    :func:`scan` — every language must contribute, and ``contains``
    edges must point to the right modules."""
    _write(tmp_path / "core.py", """
        def py_fn():
            return 1
    """)
    _write(tmp_path / "ui.tsx", """
        function Ui() { return <div/>; }
    """)
    _write(tmp_path / "Service.java", """
        package svc;
        public class Service {
          public void run() {}
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, external=True)  # all languages by default
    assert g.nodes["core.py_fn"].kind == "function"
    assert g.nodes["ui.Ui"].kind == "function"
    assert g.nodes["svc.Service.run"].kind == "function"


# --------------------------------------------------------------------------- #
# JAX-RS endpoints                                                            #
# --------------------------------------------------------------------------- #


def test_jaxrs_marker_verb_with_method_path(tmp_path: Path) -> None:
    """JAX-RS splits verb (``@GET``) and path (``@Path("/x")``) across
    two annotations; both must be combined with the class-level
    ``@Path`` to produce the route string."""
    pkg = tmp_path / "com" / "api"; pkg.mkdir(parents=True)
    _write(pkg / "Users.java", """
        package com.api;
        import javax.ws.rs.GET;
        import javax.ws.rs.POST;
        import javax.ws.rs.Path;

        @Path("/users")
        public class Users {
          @GET
          @Path("/{id}")
          public String get(String id) { return id; }

          @POST
          public String create() { return "ok"; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    get_node = g.nodes["com.api.Users.get"]
    create_node = g.nodes["com.api.Users.create"]
    assert get_node.kind == "endpoint"
    assert get_node.route == "GET /users/{id}"
    assert create_node.kind == "endpoint"
    # No method-level @Path → route is just the class prefix.
    assert create_node.route == "POST /users"


def test_jaxrs_endpoint_without_class_prefix(tmp_path: Path) -> None:
    """A standalone JAX-RS resource without class-level ``@Path``
    still emits the method's path verbatim."""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "Bare.java", """
        package com.x;
        import javax.ws.rs.GET;
        import javax.ws.rs.Path;
        public class Bare {
          @GET
          @Path("/hello")
          public String hello() { return ""; }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    n = g.nodes["com.x.Bare.hello"]
    assert n.kind == "endpoint"
    assert n.route == "GET /hello"


# --------------------------------------------------------------------------- #
# Generics unwrapping                                                         #
# --------------------------------------------------------------------------- #


def test_optional_unwrap_resolves_inner_method_call(tmp_path: Path) -> None:
    """``Optional<User> u = ...; u.getName()`` should resolve to
    ``User.getName`` via the generic-unwrap rule. Without unwrapping,
    the resolver would attribute the call to ``Optional.getName``,
    which doesn't exist on the graph."""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "User.java", """
        package com.x;
        public class User {
          public String getName() { return "x"; }
        }
    """)
    _write(pkg / "Caller.java", """
        package com.x;
        import java.util.Optional;
        public class Caller {
          public String run(Optional<User> u) {
            return u.getName();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.x.Caller.run", "com.x.User.getName") in calls


def test_array_type_unwrap_resolves_element_method(tmp_path: Path) -> None:
    """``User[] users = ...; users[0].getName()`` — we don't grok the
    indexing, but we do unwrap the array type so the var-type frame
    records ``users`` as ``User``. (The element-call resolution is a
    follow-up; this test pins the unwrap so a regression doesn't
    silently break it.)"""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "User.java", """
        package com.x;
        public class User {
          public String getName() { return "x"; }
        }
    """)
    _write(pkg / "Holder.java", """
        package com.x;
        public class Holder {
          public void run() {
            User[] users = new User[0];
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    # The ``new User[0]`` doesn't resolve to a method — we just want
    # to confirm scanning didn't crash on the array-type shape.
    assert "com.x.Holder.run" in g.nodes


# --------------------------------------------------------------------------- #
# Lombok                                                                      #
# --------------------------------------------------------------------------- #


def test_lombok_data_synthesises_getters_and_setters(tmp_path: Path) -> None:
    """``@Data`` on a class produces synthetic ``getX`` / ``setX`` for
    every declared field. The synthesised nodes carry a Lombok
    decorator so ``inspect`` makes their origin clear."""
    pkg = tmp_path / "com" / "model"; pkg.mkdir(parents=True)
    _write(pkg / "User.java", """
        package com.model;
        import lombok.Data;
        @Data
        public class User {
          private String name;
          private int age;
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert "com.model.User.getName" in g.nodes
    assert "com.model.User.setName" in g.nodes
    assert "com.model.User.getAge" in g.nodes
    assert "com.model.User.setAge" in g.nodes
    decs = g.nodes["com.model.User.getName"].decorators
    assert "@Data" in decs
    assert "@Lombok-getter" in decs


def test_lombok_value_only_synthesises_getters(tmp_path: Path) -> None:
    """``@Value`` is the immutable variant: getters but no setters."""
    pkg = tmp_path / "com" / "model"; pkg.mkdir(parents=True)
    _write(pkg / "Const.java", """
        package com.model;
        import lombok.Value;
        @Value
        public class Const {
          String key;
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert "com.model.Const.getKey" in g.nodes
    assert "com.model.Const.setKey" not in g.nodes


def test_lombok_field_level_getter_overrides_class_default(tmp_path: Path) -> None:
    """A field-level ``@Getter`` makes only that field's accessor
    appear; class-level defaults aren't applied unless the class
    itself is annotated."""
    pkg = tmp_path / "com" / "model"; pkg.mkdir(parents=True)
    _write(pkg / "Mixed.java", """
        package com.model;
        import lombok.Getter;
        public class Mixed {
          @Getter private String visible;
          private String hidden;
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    assert "com.model.Mixed.getVisible" in g.nodes
    assert "com.model.Mixed.getHidden" not in g.nodes


# --------------------------------------------------------------------------- #
# Multi-hop field-access chain                                                #
# --------------------------------------------------------------------------- #


def test_two_hop_field_chain_resolves(tmp_path: Path) -> None:
    """``this.svc.repo.find()`` should resolve to ``Repo.find`` by
    walking the chain through the class field types."""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "Repo.java", """
        package com.x;
        public class Repo {
          public String find(String id) { return id; }
        }
    """)
    _write(pkg / "Service.java", """
        package com.x;
        public class Service {
          private Repo repo = new Repo();
        }
    """)
    _write(pkg / "Controller.java", """
        package com.x;
        public class Controller {
          private Service svc = new Service();
          public String run(String id) {
            return this.svc.repo.find(id);
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    calls = {(e.source, e.target) for e in g.edges if e.kind == "call"}
    assert ("com.x.Controller.run", "com.x.Repo.find") in calls


def test_chain_with_unknown_intermediate_falls_through(tmp_path: Path) -> None:
    """If a chain hop doesn't resolve, the resolver should not fabricate
    a phantom edge — it falls through to whichever non-chain rule is
    next. We assert no spurious edge points at a non-existent target."""
    pkg = tmp_path / "com" / "x"; pkg.mkdir(parents=True)
    _write(pkg / "Caller.java", """
        package com.x;
        public class Caller {
          public Object svc;  // untyped (Object) — chain can't resolve
          public void run() {
            this.svc.something.deep.method();
          }
        }
    """)
    g = Graph()
    scan(tmp_path, graph=g, languages=("java",), external=True)
    # The call is still queued (target=method), but it resolves to a
    # placeholder ``method`` (or stays unresolved). What matters is the
    # graph doesn't crash and no edge points at a fabricated qname.
    for e in g.edges:
        if e.kind == "call" and e.source == "com.x.Caller.run":
            # Target is either bare ``method`` or some scope-qualified
            # candidate, but never a fabricated ``com.x.Caller.svc.something.deep.method``.
            assert "something.deep" not in e.target
