"""Gzipped request bodies reach the route unpacked; bad or huge ones stop.
Also: ``.evaristeignore`` keeps a folder out of the scan the bridge uploads."""

from __future__ import annotations

import gzip

from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel

from evariste.api import gzip_body
from evariste.api.gzip_body import GzipRequestMiddleware


class Body(BaseModel):
    nodes: list


def _client() -> TestClient:
    app = FastAPI()
    app.add_middleware(GzipRequestMiddleware)

    @app.post("/echo")
    def echo(body: Body) -> dict:
        return {"n": len(body.nodes)}

    return TestClient(app)


def test_plain_and_gzipped_bodies_read_the_same() -> None:
    raw = b'{"nodes": [1, 2, 3]}'
    client = _client()
    plain = client.post("/echo", content=raw, headers={"Content-Type": "application/json"})
    packed = client.post("/echo", content=gzip.compress(raw),
                         headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    assert plain.json() == packed.json() == {"n": 3}


def test_broken_gzip_is_a_400() -> None:
    resp = _client().post("/echo", content=b"not gzip",
                          headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    assert resp.status_code == 400


def test_a_body_that_unpacks_past_the_cap_is_refused(monkeypatch) -> None:
    monkeypatch.setattr(gzip_body, "MAX_UNPACKED", 1024)
    bomb = gzip.compress(b'{"nodes": [' + b"0," * 10_000 + b"0]}")
    resp = _client().post("/echo", content=bomb,
                          headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    assert resp.status_code == 413


def test_evaristeignore_leaves_folders_out(tmp_path) -> None:
    from evariste.scanner.engine import _iter_source_files

    for rel in ("app/main.py", "template/x.py", "app/legacy/old.py", "app/keep/legacy.py"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("x = 1\n")
    (tmp_path / ".evaristeignore").write_text("# noise\ntemplate\napp/legacy/\n")
    found = sorted(str(p.relative_to(tmp_path)) for p in _iter_source_files(tmp_path))
    assert found == ["app/keep/legacy.py", "app/main.py"]
