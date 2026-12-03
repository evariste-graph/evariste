"""``GET /user/savings/history``: daily savings against the no-graph cost, and the
memories, snapshots and flags the store keeps. Plus renaming a project."""
from __future__ import annotations

import time

from evariste.graph.annotations import Annotation
from evariste.services.activity import project_stream
from evariste.services.savings_history import DAY, savings_history

from test_projects_api import _h, client_and_key  # noqa: F401  (fixture)


def _project(client, api_key, name: str) -> str:
    return client.post("/user/projects", headers=_h(api_key), json={"name": name}).json()["id"]


def test_history_buckets_days_and_counts_the_store(client_and_key) -> None:  # noqa: F811
    client, api_key, tid, store = client_and_key
    pid = _project(client, api_key, "Shop")
    other = _project(client, api_key, "Blog")
    store.savings.log(tid, pid, tokens_saved=900, seconds_saved=7, tool_calls=3,
                      detail={"graph_tokens": 100})
    store.savings.log(tid, pid, tokens_saved=100, seconds_saved=1, tool_calls=1)
    store.savings.log(tid, other, tokens_saved=50, seconds_saved=0, tool_calls=1,
                      detail={"graph_tokens": 10})

    payload = {"nodes": [{"id": "a"}, {"id": "b"}], "edges": [{"source": "a", "target": "b"}]}
    store.snapshots.put(tid, "v1", payload, stream=project_stream(pid))
    store.snapshots.put(tid, "v2", payload, stream=project_stream(pid))
    store.annotations.put(tid, "v2", [Annotation(node_id="a", label="checked", source="agent"),
                                      Annotation(node_id="a", label="entry_point")])
    store.flags.put(tid, kind="missing", subject="x", stream=project_stream(pid))

    r = client.get("/user/savings/history", headers=_h(api_key),
                   params={"days": 7, "project_id": pid})
    assert r.status_code == 200, r.text
    body = r.json()
    assert len(body["days"]) == 7
    today = body["days"][-1]
    assert today["day"] == int(time.time()) // DAY * DAY
    assert (today["tokens_saved"], today["tokens_spent"], today["turns"]) == (1000, 100, 2)
    assert body["tokens_saved"] == 1000 and body["seconds_saved"] == 8
    assert body["knowledge"] == {"memories": 1, "flags": 1, "snapshots": 2,
                                 "nodes": 2, "edges": 1}

    everything = client.get("/user/savings/history", headers=_h(api_key)).json()
    assert len(everything["days"]) == 30
    assert everything["tokens_saved"] == 1050 and everything["tokens_spent"] == 110

    # A later rescan must not wipe the Knowledge tile: memories stay on older
    # retained snapshots until an agent writes them again on the newest.
    store.snapshots.put(tid, "v3", payload, stream=project_stream(pid))
    after_rescan = client.get("/user/savings/history", headers=_h(api_key),
                              params={"days": 7, "project_id": pid}).json()
    assert after_rescan["knowledge"]["memories"] == 1
    assert after_rescan["knowledge"]["snapshots"] == 3
    assert after_rescan["knowledge"]["nodes"] == 2

    # Tomorrow, today's turns sit in the second-to-last bar.
    shifted = savings_history(store, tid, days=2, project_id=pid, now=time.time() + DAY)
    assert [d.tokens_saved for d in shifted.days] == [1000, 0]


def test_history_rejects_unknown_project_and_bad_range(client_and_key) -> None:  # noqa: F811
    client, api_key, _tid, _store = client_and_key
    assert client.get("/user/savings/history", headers=_h(api_key),
                      params={"project_id": "nope"}).status_code == 404
    assert client.get("/user/savings/history", headers=_h(api_key),
                      params={"days": 0}).status_code == 422


def test_rename_and_describe_a_project(client_and_key) -> None:  # noqa: F811
    client, api_key, _tid, _store = client_and_key
    pid = _project(client, api_key, "Shop")
    _project(client, api_key, "Blog")
    r = client.patch(f"/user/projects/{pid}", headers=_h(api_key),
                     json={"name": "Storefront", "description": "Checkout and cart"})
    assert r.status_code == 200 and r.json()["name"] == "Storefront"
    assert client.get(f"/user/projects/{pid}", headers=_h(api_key)).json()["description"] \
        == "Checkout and cart"
    cleared = client.patch(f"/user/projects/{pid}", headers=_h(api_key),
                           json={"description": None})
    assert cleared.json()["description"] is None
    assert client.patch(f"/user/projects/{pid}", headers=_h(api_key),
                        json={"name": "Blog"}).status_code == 409
    assert client.patch(f"/user/projects/{pid}", headers=_h(api_key),
                        json={"name": ""}).status_code == 422
