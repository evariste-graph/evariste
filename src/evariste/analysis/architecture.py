"""Layered architecture view of a graph, built from Évariste's own classes.

Every symbol lands in one layer:

* ``ui``          frontend code that renders (components, pages, hooks)
* ``client``      frontend code that fetches (``Node.http_calls``)
* ``api``         HTTP endpoints (``kind == "endpoint"``)
* ``service``     backend code an endpoint reaches (call / reads edges)
* ``integration`` backend code labelled ``external_io`` (network, disk…)
* ``data``        ORM models (:func:`evariste.analysis.stack_audit.orm_models`)

Symbols are grouped by module into clusters; edges between clusters are
merged and weighted. That keeps a 3,000-node graph at a few dozen boxes.
:func:`node_detail` is the click: annotations, links, models touched,
audit breaks and blast radius for one symbol.
"""
from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from evariste.graph.model import Graph, Node, base_names

LAYERS = ("ui", "client", "api", "schema", "service", "integration", "data")
_FRONT_EXT = (".ts", ".tsx", ".js", ".jsx", ".vue", ".svelte", ".dart")
_SYMBOL_KINDS = ("function", "endpoint", "class")
_SERVICE_DEPTH = 3
_CLUSTERS_PER_LAYER = 24
_MEMBERS_PER_CLUSTER = 30

_CREATE_TABLE = re.compile(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[\"`]?(\w+)", re.I)
_SQL_USE = re.compile(r"\b(FROM|JOIN|INTO|UPDATE|DELETE\s+FROM)\s+[\"`]?(\w+)", re.I)
_SQL_WRITE = ("INTO", "UPDATE", "DELETE")
# Libraries that reach outside the process. Matched on the source text
# because calls into them are not graph nodes.
_IO_CALL = re.compile(
    r"\b(requests|httpx|aiohttp|urllib\.request|boto3|openai|anthropic|"
    r"smtplib|redis|subprocess|socket|google\.cloud|psycopg2?|asyncpg|pymongo|"
    r"websockets|paramiko|twilio|sendgrid|github|kafka|pika)\.\w+")


def _src(graph: Graph, node: Node) -> str:
    from evariste.analysis.stack_audit import _source_of
    return _source_of(graph, node)


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def sql_tables(graph: Graph) -> Set[str]:
    """Table names created by ``CREATE TABLE`` strings anywhere in the scan."""
    found: Set[str] = set()
    texts: Iterable[str] = graph.sources.values()
    if not graph.sources:
        files = {n.file for n in graph.nodes.values()
                 if n.kind == "module" and n.file and not n.file.endswith(_FRONT_EXT)}
        texts = (_read(f) for f in files)
    for text in texts:
        if "CREATE" in text or "create" in text:
            found.update(m.lower() for m in _CREATE_TABLE.findall(text))
    return found


def _table_use(text: str, tables: Set[str]) -> Dict[str, str]:
    use: Dict[str, str] = {}
    for verb, name in _SQL_USE.findall(text):
        t = name.lower()
        if t in tables:
            op = "write" if verb.upper().startswith(_SQL_WRITE) else "read"
            if use.get(t) != "write":
                use[t] = op
    return use


def _index_annotations(annotations: Iterable[Any]) -> Dict[str, List[Any]]:
    out: Dict[str, List[Any]] = defaultdict(list)
    for a in annotations or ():
        out[a.node_id].append(a)
    return out


def _module_of(graph: Graph, node: Node) -> str:
    cur: Optional[Node] = node
    seen = 0
    while cur is not None and cur.kind != "module" and cur.parent and seen < 8:
        cur = graph.nodes.get(cur.parent)
        seen += 1
    return cur.id if cur is not None and cur.kind == "module" else (node.parent or node.id)


def _short(module_id: str) -> str:
    tail = module_id.split("::")[-1]
    parts = [p for p in tail.split(".") if p not in ("src", "app", "lib")]
    return ".".join(parts[-2:]) or tail


def _is_test(node: Node) -> bool:
    from evariste.graph.annotations import is_test_file
    return is_test_file(node.file)


_SCHEMA_ROOTS = {"BaseModel", "BaseSettings", "Schema", "TypedDict"}


def _base_names(node: Node) -> Set[str]:
    return {b.split(".")[-1] for b in base_names(node.signature)}


def api_schemas(graph: Graph, models: Iterable[str] = ()) -> Dict[str, Node]:
    """``id → class`` for request/response schemas (pydantic and kin).

    A class is a schema when a base is a schema root or another schema,
    so ``class UserRead(CamelModel)`` counts once ``CamelModel`` does.
    Settings classes and ORM models are left out."""
    skip = set(models)
    classes = [n for n in graph.nodes.values()
               if n.kind == "class" and n.id not in skip and not _is_test(n)
               and not (n.file or "").endswith(_FRONT_EXT)]
    roots = set(_SCHEMA_ROOTS)
    found: Dict[str, Node] = {}
    changed = True
    while changed:
        changed = False
        for n in classes:
            if n.id not in found and _base_names(n) & roots:
                found[n.id] = n
                roots.add(n.label)
                changed = True
    return {k: n for k, n in found.items() if "BaseSettings" not in _base_names(n)}


_FIELD = re.compile(r"^(\s+)([A-Za-z_]\w*)\s*(?::\s*([^=#]+?))?\s*(?:=\s*(.*))?$")
_MAPPED = re.compile(r"^(?:Mapped|Optional|Annotated)\[(.*)\]$")
_FK = re.compile(r"ForeignKey\(\s*[\"'](\w+)\.(\w+)")
_TABLENAME = re.compile(r"__tablename__\s*=\s*[\"'](\w+)")
_FIELD_CALLS = ("Column(", "mapped_column(", "Field(", "relationship(")
_COLUMN_NAME = re.compile(r"(?:Column|mapped_column)\(\s*[\"'](\w+)[\"']")
_SQL_TYPE = re.compile(r"\b(BigInteger|SmallInteger|Integer|Numeric|Float|Boolean|DateTime|Date|Time|"
                       r"Text|String|LargeBinary|JSONB?|Uuid|UUID|Enum)\b")


def _sql_type_of(call: str) -> Optional[str]:
    """The SQLAlchemy type named in a column call, if any."""
    m = _SQL_TYPE.search(call)
    return m.group(1) if m else None
_FIELDS_MAX = 40


def class_fields(source: str) -> List[Dict[str, Any]]:
    """Columns or fields declared at the top of a class body.

    Reads ``name: type = …`` and ``name = Column(…)`` lines at the body's
    own indent, so method bodies never count. ``fk`` names the table a
    ``ForeignKey("table.col")`` points at."""
    lines = source.splitlines()[1:]
    indent: Optional[str] = None
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip() or line.lstrip().startswith(("#", '"', "'", "@")):
            continue
        # A call split over lines: join until the parentheses close.
        while line.count("(") > line.count(")") and i < len(lines):
            line += " " + lines[i].strip()
            i += 1
        lead = line[: len(line) - len(line.lstrip())]
        if indent is None:
            indent = lead
        if lead != indent or line.lstrip().startswith(("def ", "async def ", "class ")):
            continue
        m = _FIELD.match(line)
        if not m or m.group(2).startswith("__") or m.group(2) == "model_config":
            continue
        typ, rest = (m.group(3) or "").strip(), (m.group(4) or "").strip()
        if not typ and not rest.startswith(_FIELD_CALLS):
            continue
        inner = _MAPPED.match(typ)
        typ = inner.group(1) if inner else typ
        if "relationship(" in rest:
            continue
        fk = _FK.search(rest)
        renamed = _COLUMN_NAME.match(rest)
        flat = rest.replace(" ", "")
        out.append({
            "name": m.group(2),
            "type": typ or rest.split("(", 1)[1].split(",")[0].split(")")[0].strip(),
            "pk": "primary_key=True" in flat,
            "fk": fk.group(1) if fk else None,
            # The SQL column when the call names one: ``mapped_column("password", …)``.
            "column": renamed.group(1) if renamed else m.group(2),
            "sql_type": _sql_type_of(rest),
            "nullable": "nullable=False" not in flat and (
                "None" in typ or "Optional[" in (m.group(3) or "") or "nullable=True" in flat),
            "unique": "unique=True" in flat,
        })
        if len(out) >= _FIELDS_MAX:
            break
    return out


_DB_URL = re.compile(r"\b(postgres(?:ql)?|mysql|mariadb|sqlite|mongodb(?:\+srv)?|mssql|oracle)[+\w]*://", re.I)
_DB_DRIVER = re.compile(r"\b(psycopg2?|asyncpg|pymysql|aiomysql|aiosqlite|pymongo|motor)\b")
_DB_NAMES = {"postgres": "PostgreSQL", "postgresql": "PostgreSQL", "mysql": "MySQL",
             "mariadb": "MariaDB", "sqlite": "SQLite", "mongodb": "MongoDB",
             "mongodb+srv": "MongoDB", "mssql": "SQL Server", "oracle": "Oracle",
             "psycopg": "PostgreSQL", "psycopg2": "PostgreSQL", "asyncpg": "PostgreSQL",
             "pymysql": "MySQL", "aiomysql": "MySQL", "aiosqlite": "SQLite",
             "pymongo": "MongoDB", "motor": "MongoDB"}
# A repo that names several engines usually runs the first of these in
# production and the rest in tests or local dev.
_DB_RANK = ("PostgreSQL", "MySQL", "MariaDB", "SQL Server", "Oracle", "MongoDB", "SQLite")


def database_engines(graph: Graph) -> Dict[Optional[str], List[str]]:
    """``repo → engines`` named by URLs or drivers in non-test sources."""
    by_repo: Dict[Optional[str], Set[str]] = defaultdict(set)
    repo_of = {n.file: n.repo for n in graph.nodes.values() if n.kind == "module" and n.file}
    for path, text in graph.sources.items():
        if path.endswith(_FRONT_EXT) or path not in repo_of:
            continue
        from evariste.graph.annotations import is_test_file
        if is_test_file(path):
            continue
        for m in list(_DB_URL.finditer(text)) + list(_DB_DRIVER.finditer(text)):
            name = _DB_NAMES.get(m.group(1).lower())
            if name:
                by_repo[repo_of[path]].add(name)
    return {r: sorted(e, key=lambda x: _DB_RANK.index(x) if x in _DB_RANK else 99)
            for r, e in by_repo.items()}


def classify(graph: Graph, annotations: Iterable[Any] = ()) -> Dict[str, str]:
    """``node id → layer`` for every symbol that belongs on the map."""
    from evariste.analysis.stack_audit import orm_models

    labels = _index_annotations(annotations)
    models = orm_models(graph)
    schemas = api_schemas(graph, models)
    fetching_files = {n.file for n in graph.nodes.values() if n.http_calls}
    layer: Dict[str, str] = {}
    for n in graph.nodes.values():
        if n.kind not in _SYMBOL_KINDS or _is_test(n):
            continue
        if n.id in models:
            layer[n.id] = "data"
        elif n.id in schemas:
            layer[n.id] = "schema"
        elif n.kind == "endpoint":
            layer[n.id] = "api"
        elif (n.file or "").endswith(_FRONT_EXT):
            if n.file in fetching_files:
                layer[n.id] = "client"
            elif n.kind == "function":
                layer[n.id] = "ui"
        elif n.kind == "function" and (
                any(a.label == "external_io" for a in labels.get(n.id, ()))
                or _IO_CALL.search(_src(graph, n))):
            layer[n.id] = "integration"
    # Services: backend symbols an endpoint reaches within a few hops.
    out = defaultdict(list)
    for e in graph.edges:
        if e.kind in ("call", "reads"):
            out[e.source].append(e.target)
    frontier = deque((nid, 0) for nid, lay in layer.items() if lay == "api")
    seen: Set[str] = set(nid for nid, _ in frontier)
    while frontier:
        nid, depth = frontier.popleft()
        if depth >= _SERVICE_DEPTH:
            continue
        for tgt in out.get(nid, ()):
            if tgt in seen:
                continue
            seen.add(tgt)
            node = graph.nodes.get(tgt)
            if node is None or node.kind not in _SYMBOL_KINDS:
                continue
            if tgt not in layer and not (node.file or "").endswith(_FRONT_EXT):
                layer[tgt] = "service"
            frontier.append((tgt, depth + 1))
    return {k: v for k, v in layer.items() if v}


def _member(node: Node, labels: List[Any]) -> Dict[str, Any]:
    return {
        "id": node.id, "label": node.label, "kind": node.kind,
        "route": node.route, "file": node.file, "line": node.line,
        "labels": sorted({a.label for a in labels}),
    }


def build_architecture(graph: Graph, annotations: Iterable[Any] = (),
                       repo_tags: Optional[Set[str]] = None) -> Dict[str, Any]:
    from evariste.analysis.stack_audit import _touches, orm_models, _out

    ann = _index_annotations(annotations)
    layer_of = classify(graph, annotations)
    if repo_tags:
        layer_of = {k: v for k, v in layer_of.items()
                    if graph.nodes[k].repo in repo_tags or graph.nodes[k].repo is None}

    table_use: Dict[str, Dict[str, str]] = {}
    table_nodes = {n.id: n.label for n in graph.nodes.values() if n.annotation == "sql_table"}
    for e in graph.edges:
        if e.target in table_nodes and e.kind in ("reads", "writes"):
            src = graph.nodes.get(e.source)
            if src is None or _is_test(src) or (
                    repo_tags and src.repo not in repo_tags and src.repo is not None):
                continue
            use = table_use.setdefault(e.source, {})
            op = "write" if e.kind == "writes" else "read"
            if use.get(table_nodes[e.target]) != "write":
                use[table_nodes[e.target]] = op
            layer_of.setdefault(e.source, "service")
    # Snapshots scanned before table nodes existed: read the SQL text.
    tables = set() if table_nodes else sql_tables(graph)
    if tables:
        for n in graph.nodes.values():
            if n.kind != "function" or (n.file or "").endswith(_FRONT_EXT):
                continue
            if repo_tags and n.repo not in repo_tags and n.repo is not None:
                continue
            use = _table_use(_src(graph, n), tables)
            if use:
                table_use[n.id] = use
                layer_of.setdefault(n.id, "service")

    engines = database_engines(graph)
    databases: Dict[str, Dict[str, Any]] = {}

    def _db_for(repo: Optional[str], kind: str) -> str:
        names = engines.get(repo) or []
        engine = names[0] if names else ("SQL" if kind == "table" else "Database")
        did = f"db:{repo or ''}:{engine}"
        databases.setdefault(did, {"id": did, "engine": engine, "repo": repo,
                                   "also": names[1:], "tables": 0})
        databases[did]["tables"] += 1
        return did

    cluster_of: Dict[str, str] = {}
    clusters: Dict[str, Dict[str, Any]] = {}
    table_cluster: Dict[str, str] = {}
    for nid, lay in layer_of.items():
        node = graph.nodes[nid]
        if lay == "data":
            # One box per table: the unit people reason about.
            src = _src(graph, node)
            tname = _TABLENAME.search(src)
            table = tname.group(1) if tname else node.label
            cid = f"data:model:{nid}"
            cluster_of[nid] = cid
            fields = class_fields(src)
            clusters[cid] = {
                "id": cid, "layer": "data", "label": table, "module": node.label,
                "repo": node.repo, "count": len(fields) or 1,
                "members": [_member(node, ann.get(nid, []))],
                "labels": defaultdict(int), "table": table, "fields": fields,
                "db": _db_for(node.repo, "model"),
            }
            table_cluster[table.lower()] = cid
            for a in ann.get(nid, ()):
                clusters[cid]["labels"][a.label] += 1
            continue
        module = _module_of(graph, node)
        cid = f"{lay}:{module}"
        cluster_of[nid] = cid
        c = clusters.setdefault(cid, {
            "id": cid, "layer": lay, "label": _short(module), "module": module,
            "repo": node.repo, "count": 0, "members": [], "labels": defaultdict(int),
        })
        c["count"] += 1
        if len(c["members"]) < _MEMBERS_PER_CLUSTER:
            m = _member(node, ann.get(nid, []))
            if lay == "schema":
                m["fields"] = class_fields(_src(graph, node))
            c["members"].append(m)
        for a in ann.get(nid, ()):
            c["labels"][a.label] += 1

    for nid, use in table_use.items():
        for t in use:
            if t in table_cluster:
                cluster_of.setdefault(f"table:{t}", table_cluster[t])
                continue
            cid = f"data:table:{t}"
            if cid not in clusters:
                repo = graph.nodes[nid].repo
                clusters[cid] = {
                    "id": cid, "layer": "data", "label": t, "module": "sql table",
                    "repo": repo, "count": 0,
                    "members": [{"id": f"table:{t}", "label": t, "kind": "table",
                                 "route": None, "file": None, "line": None, "labels": []}],
                    "labels": defaultdict(int), "users": 0, "table": t, "fields": [],
                    "db": _db_for(repo, "table"),
                }
            c = clusters[cid]
            c["users"] += 1
            c["count"] = c["users"]

    # Keep the biggest clusters per layer; fold the rest into one.
    kept: Dict[str, Dict[str, Any]] = {}
    for lay in LAYERS:
        in_layer = sorted((c for c in clusters.values() if c["layer"] == lay),
                          key=lambda c: (-c["count"], c["label"]))
        for c in in_layer[:_CLUSTERS_PER_LAYER]:
            kept[c["id"]] = c
        rest = in_layer[_CLUSTERS_PER_LAYER:]
        if rest:
            other = {"id": f"{lay}:__more", "layer": lay,
                     "label": f"{len(rest)} more modules", "module": "",
                     "repo": None, "count": sum(c["count"] for c in rest),
                     "members": [], "labels": defaultdict(int)}
            folded = {c["id"] for c in rest}
            for c in rest:
                if c["id"].startswith("data:table:"):
                    cluster_of[f"table:{c['label']}"] = other["id"]
            for c in rest:
                for k, v in c["labels"].items():
                    other["labels"][k] += v
            for nid, cid in list(cluster_of.items()):
                if cid in folded:
                    cluster_of[nid] = other["id"]
            kept[other["id"]] = other

    weights: Dict[Tuple[str, str, str], int] = defaultdict(int)
    kind_map = {"calls_http": "http", "call": "call", "reads": "call", "writes": "call"}
    for e in graph.edges:
        kind = kind_map.get(e.kind)
        a, b = cluster_of.get(e.source), cluster_of.get(e.target)
        if kind and a and b and a != b:
            weights[(a, b, kind)] += 1
    models = orm_models(graph)
    out = _out(graph)
    for nid, lay in layer_of.items():
        if lay not in ("service", "api"):
            continue
        for mid, op in _touches(graph, graph.nodes[nid], models, out).items():
            a, b = cluster_of.get(nid), cluster_of.get(mid)
            if a and b and a != b:
                weights[(a, b, "write" if op == "write" else "read")] += 1

    for nid, use in table_use.items():
        a = cluster_of.get(nid)
        for t, op in use.items():
            b = cluster_of.get(f"table:{t}", f"data:table:{t}")
            if a and (b in kept or b.endswith("__more")):
                weights[(a, b, op)] += 1

    # Endpoints that name a schema in their code take or return it.
    schema_ids = {graph.nodes[nid].label: nid for nid, lay in layer_of.items() if lay == "schema"}
    if schema_ids:
        word = re.compile(r"\b(" + "|".join(map(re.escape, sorted(schema_ids, key=len, reverse=True))) + r")\b")
        for nid, lay in layer_of.items():
            if lay != "api":
                continue
            a = cluster_of.get(nid)
            for name in set(word.findall(_src(graph, graph.nodes[nid]))):
                b = cluster_of.get(schema_ids[name])
                if a and b and a != b:
                    weights[(a, b, "uses")] += 1

    def _shown(cid: str) -> str:
        """The box a table cluster ended up in, after folding."""
        members = clusters[cid]["members"]
        return cluster_of.get(members[0]["id"], cid) if members else cid

    for cid, c in clusters.items():
        for f in c.get("fields") or ():
            target = table_cluster.get((f.get("fk") or "").lower())
            a, b = _shown(cid), _shown(target) if target else None
            if b and a != b:
                weights[(a, b, "fk")] += 1

    nodes = []
    for c in kept.values():
        c = dict(c)
        c.pop("users", None)
        c["labels"] = dict(sorted(c["labels"].items(), key=lambda kv: -kv[1])[:6])
        nodes.append(c)
    edges = [{"source": a, "target": b, "kind": k, "weight": w}
             for (a, b, k), w in sorted(weights.items(), key=lambda kv: -kv[1])]
    per_layer = {lay: sum(c["count"] for c in nodes if c["layer"] == lay) for lay in LAYERS}
    return {"layers": list(LAYERS), "nodes": nodes, "edges": edges[:400],
            "symbols": per_layer, "index": cluster_of,
            "databases": [d for d in databases.values() if d["tables"]]}


def _first_body_line(code: Optional[str], start: int) -> int:
    """Absolute line of a function's first statement; ``start + 1`` when
    the code can't be parsed."""
    import ast
    import textwrap

    try:
        fn = ast.parse(textwrap.dedent(code or "")).body[0]
        return start + fn.body[0].lineno - 1  # type: ignore[attr-defined]
    except (SyntaxError, IndexError, AttributeError):
        return start + 1


def endpoint_contract(graph: Graph, node: Node) -> Optional[Dict[str, Any]]:
    """What a route takes, injects, returns and touches, plus the breaks
    the stack audit sees on it. ``None`` for anything but an endpoint."""
    if node.kind != "endpoint":
        return None
    from evariste.scanner.source import _annotation_head, get_source
    from evariste.analysis.stack_audit import _source_of, orm_api_db_front

    src: Dict[str, Any] = {}
    try:
        src = get_source(node.id, graph=graph)
    except Exception:
        src = {}
    sig = src.get("signature") or {}
    schemas = [c for c in api_schemas(graph).values() if c.repo == node.repo]

    def model(annotation: Optional[str]) -> Optional[Dict[str, Any]]:
        """``BillingRead`` → its fields, read from the class source when
        the scan kept none (a subclass of the project's own base)."""
        head = _annotation_head(annotation) if annotation else None
        cls = next((c for c in schemas if c.label == head), None)
        if cls is None:
            return None
        names = [f.get("name") for f in (cls.fields or []) if f.get("name")]
        if not names:
            names = [f["name"] for f in class_fields(_source_of(graph, cls))]
        return {"model": cls.label, "fields": names[:24]}

    # Calls recorded on the signature lines are what FastAPI injects:
    # ``Depends(x)`` defaults and ``Annotated[..., Depends(x)]`` aliases.
    first = _first_body_line(src.get("code"), src.get("start_line") or node.line or 0)
    injected: List[Dict[str, Any]] = []
    for e in graph.edges:
        if e.kind != "call" or e.source != node.id or not e.call_lines:
            continue
        if max(e.call_lines) < first and e.target in graph.nodes:
            injected.append({"name": None, "provider": graph.nodes[e.target].label})
    body = None
    for p in sig.get("params") or []:
        if p.get("injected") and not any(i["provider"] == p.get("provider") for i in injected):
            injected.append({"name": p.get("name"), "provider": p.get("provider")})
        elif body is None and not p.get("injected"):
            body = model(p.get("annotation"))
    returns = model(sig.get("returns"))
    chain = next((c for c in orm_api_db_front(graph, scope=node.id)["chains"]
                  if c["handler"] == node.id), None) or {}
    return {
        "injected": injected[:8],
        "body": body,
        "returns": returns,
        "db_path": chain.get("db_path", []),
        "models": chain.get("models", {}),
        "breaks": chain.get("breaks", []),
    }


def node_detail(graph: Graph, node_id: str, annotations: Iterable[Any] = ()) -> Dict[str, Any]:
    """Everything the panel shows when a symbol is clicked."""
    from evariste.graph.annotations import is_test_file
    from evariste.scanner.extras import tests_reaching
    from evariste.analysis.stack_audit import _out, _touches, orm_models

    node = graph.nodes.get(node_id)
    if node is None:
        raise KeyError(node_id)
    ann = [a for a in annotations or () if a.node_id == node_id]
    callers, callees, http_in, http_out = [], [], [], []
    rev: Dict[str, List[str]] = defaultdict(list)
    for e in graph.edges:
        if e.kind == "contains":
            continue
        rev[e.target].append(e.source)
        other = None
        if e.target == node_id:
            src = graph.nodes.get(e.source)
            if src is not None and is_test_file(src.file):
                continue
            other, bucket = e.source, (http_in if e.kind == "calls_http" else callers)
        elif e.source == node_id:
            other, bucket = e.target, (http_out if e.kind == "calls_http" else callees)
        if other is not None and other in graph.nodes:
            o = graph.nodes[other]
            bucket.append({"id": o.id, "label": o.label, "kind": o.kind,
                           "route": o.route, "edge": e.kind})
    # Blast radius: everything that reaches this symbol, a few hops up.
    seen: Set[str] = set()
    q = deque([(node_id, 0)])
    while q:
        cur, d = q.popleft()
        if d >= 4:
            continue
        for src in rev.get(cur, ()):
            if src not in seen and src != node_id:
                seen.add(src)
                q.append((src, d + 1))
    impacted_routes = sorted({graph.nodes[i].route for i in seen
                              if i in graph.nodes and graph.nodes[i].route})
    models = orm_models(graph)
    touched = _touches(graph, node, models, _out(graph))
    return {
        "id": node.id, "label": node.label, "kind": node.kind, "repo": node.repo,
        "route": node.route, "file": node.file, "line": node.line,
        "signature": node.signature, "docstring": node.docstring,
        "layer": classify(graph, annotations).get(node.id),
        "annotations": [{"label": a.label, "notes": getattr(a, "notes", None),
                         "source": getattr(a, "source", None),
                         "confidence": getattr(a, "confidence", None)} for a in ann],
        "callers": callers[:25], "callees": callees[:25],
        "http_in": http_in[:15], "http_out": http_out[:15],
        "models": {models[m].label: op for m, op in touched.items()},
        "impact": {"symbols": len(seen), "routes": impacted_routes[:12]},
        "tests": ([t["id"] for t in tests_reaching(graph, node.id)]
                  if any(is_test_file(n.file) for n in graph.nodes.values()) else None),
        "contract": endpoint_contract(graph, node),
    }
