"""Localhost preview: detect, skip noise, rewrite Vite redirects."""
from __future__ import annotations

from pathlib import Path

from evariste.services import preview as preview_mod
from evariste.services.preview import PreviewSession, by_live_cookie, detect, rewrite_location


def test_rewrite_location_keeps_proxy_host() -> None:
    public = "/user/projects/prj/live/"
    assert rewrite_location("http://127.0.0.1:19000/login", public) == (
        "/user/projects/prj/live/login"
    )
    assert rewrite_location("https://example.com/x", public) == "https://example.com/x"
    assert rewrite_location("http://localhost:5173/app?a=1", public) == (
        "/user/projects/prj/live/app?a=1"
    )


def test_detect_invalid_package_json_does_not_crash(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text("{not json", encoding="utf-8")
    spec = detect(tmp_path, "/user/projects/p/live/")
    assert spec is None


def test_live_cookie_roundtrip() -> None:
    session = PreviewSession(
        tenant_id="tnt",
        project_id="prj",
        public_base="/user/projects/prj/live/",
        auth_token="tok",
    )
    preview_mod._SESSIONS[("tnt", "prj")] = session
    try:
        assert by_live_cookie("prj", "tok") is session
        assert by_live_cookie("prj", "nope") is None
        assert by_live_cookie("other", "tok") is None
    finally:
        preview_mod._SESSIONS.pop(("tnt", "prj"), None)


def test_crashed_preview_is_not_current(tmp_path: Path) -> None:
    import subprocess
    from evariste.services.preview import PreviewService, current, failures

    (tmp_path / ".evariste-preview").mkdir()
    (tmp_path / ".evariste-preview" / "preview.log").write_text(
        "error when starting dev server:\nError [ERR_MODULE_NOT_FOUND]: Cannot find package 'vite'\n"
        "    at packageResolve (node:internal)\n",
        encoding="utf-8",
    )
    proc = subprocess.Popen(["true"])
    proc.wait()
    session = PreviewSession(tenant_id="tnt", project_id="dead", public_base="/x/")
    session.processes.append(proc)
    session.services.append(PreviewService(
        repo="org/web", kind="vite", port=19999, pid=proc.pid, cwd=str(tmp_path), cmd=["true"],
    ))
    preview_mod._SESSIONS[("tnt", "dead")] = session
    try:
        assert current("tnt", "dead") is None
        assert failures("tnt", "dead") == [
            "org/web: Error [ERR_MODULE_NOT_FOUND]: Cannot find package 'vite'",
        ]
    finally:
        preview_mod._SESSIONS.pop(("tnt", "dead"), None)
        preview_mod._FAILURES.pop(("tnt", "dead"), None)


def test_reserved_ports_are_exclusive_until_released() -> None:
    """A Live port stays claimed through compile so a second app cannot steal it."""
    import socket

    from evariste.services import preview as pv

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    busy = sock.getsockname()[1]
    try:
        assert pv._bindable(busy) is False
        assert pv._reserve_port(busy) is False
    finally:
        sock.close()

    free = None
    for cand in range(19700, 19800):
        if pv._bindable(cand) and cand not in pv._RESERVED_PORTS:
            free = cand
            break
    assert free is not None
    assert pv._reserve_port(free) is True
    assert pv._port_free(free) is False
    assert pv._reserve_port(free) is False  # second claim refused
    pv._release_port(free)
    assert pv._port_free(free) is True


def test_an_app_that_exited_is_not_alive() -> None:
    import subprocess
    import time

    from evariste.services.preview import _pid_alive

    proc = subprocess.Popen(["true"])
    time.sleep(0.3)
    # Never waited on: a zombie, which signal 0 alone reports as alive.
    assert _pid_alive(proc.pid) is False
    sleeper = subprocess.Popen(["sleep", "5"])
    try:
        assert _pid_alive(sleeper.pid) is True
    finally:
        sleeper.kill()
        sleeper.wait()


def test_process_group_still_counts_as_alive_after_leader_exits() -> None:
    """``dotnet watch`` / MSBuild children outlive the session leader mid-build."""
    import os
    import signal
    import subprocess
    import sys
    import time

    from evariste.services.preview import _pid_alive

    script = (
        "import os, time, sys\n"
        "if os.fork() == 0:\n"
        "    time.sleep(4)\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", script], start_new_session=True,
    )
    time.sleep(0.4)
    try:
        assert proc.poll() is not None  # leader gone
        assert _pid_alive(proc.pid) is True  # child still in the group
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
        proc.wait(timeout=2)


def test_install_runs_first_on_a_fresh_checkout(tmp_path: Path) -> None:
    from evariste.services.preview import with_install

    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    cmd = with_install(tmp_path, ["npx", "vite", "--base", "/live/"])
    assert cmd == ["sh", "-c", "(npm ci --no-audit --no-fund || npm install --no-audit --no-fund "
                               "--legacy-peer-deps) && exec npx vite --base /live/"]
    (tmp_path / "node_modules").mkdir()
    assert with_install(tmp_path, ["npx", "vite"])[0] == "sh"  # cut short: install again
    (tmp_path / "node_modules" / ".package-lock.json").write_text("{}", encoding="utf-8")
    assert with_install(tmp_path, ["npx", "vite"]) == ["npx", "vite"]


def test_expo_app_runs_natively_behind_the_tunnel(tmp_path: Path) -> None:
    from evariste.services.preview import expo_sdk

    (tmp_path / "package.json").write_text(
        '{"dependencies": {"expo": "~58.0.16"}, "scripts": {"start": "expo start"}}', encoding="utf-8",
    )
    spec = detect(tmp_path, "/live/")
    assert spec is not None and spec.kind == "expo"
    script = spec.cmd_for(19123)[-1]
    assert "npx expo start --tunnel ngrok --go --port 19123" in script
    assert "--no-save" in script and "@expo/ngrok" in script  # never lands in package.json
    assert "export --platform web" not in script
    assert expo_sdk(tmp_path) == "58.0.0"


def test_the_expo_go_url_is_the_tunnel_metro_names(tmp_path: Path) -> None:
    import json as _json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from evariste.services.preview import PreviewService, native_url

    host = {"uri": "192.168.1.4:19123"}

    class Metro(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = _json.dumps({"extra": {"expoClient": {"hostUri": host["uri"]}}}).encode()
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Metro)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        svc = PreviewService(repo="o/mobile-app", kind="expo", port=server.server_port, pid=1,
                             cwd=str(tmp_path), cmd=[])
        assert native_url(svc) is None  # the machine's own address: no tunnel yet
        host["uri"] = "ab12cd-anonymous-19123.exp.direct"
        assert native_url(svc) == "exp://ab12cd-anonymous-19123.exp.direct"
        host["uri"] = "changed.exp.direct"
        assert native_url(svc) == "exp://ab12cd-anonymous-19123.exp.direct"  # kept once found
    finally:
        server.shutdown()


def test_a_native_run_removes_the_old_web_config(tmp_path: Path) -> None:
    from evariste.services.preview import _drop_web_config

    ours = tmp_path / "app.config.js"
    ours.write_text("// Written by Évariste Live (local)\nmodule.exports = {};\n", encoding="utf-8")
    _drop_web_config(tmp_path)
    assert not ours.exists()
    ours.write_text("module.exports = ({ config }) => config;\n", encoding="utf-8")
    _drop_web_config(tmp_path)  # the team's own stays
    assert ours.exists()


def test_flutter_app_is_built_for_the_web(tmp_path: Path) -> None:
    (tmp_path / "pubspec.yaml").write_text(
        "name: app\ndependencies:\n  flutter:\n    sdk: flutter\n", encoding="utf-8")
    spec = detect(tmp_path, "/live/")
    assert spec is not None and spec.kind == "flutter"
    script = spec.cmd_for(19124)[-1]
    assert "build web --release" in script and "build/web" in script and "19124" in script


def test_a_dart_package_without_flutter_is_not_an_app(tmp_path: Path) -> None:
    (tmp_path / "pubspec.yaml").write_text("name: lib\ndependencies:\n  http: ^1.0.0\n", encoding="utf-8")
    assert detect(tmp_path, "/live/") is None


def test_mobile_apps_are_phones() -> None:
    from evariste.services.preview import PreviewService, PreviewSession

    expo = PreviewService(repo="o/mobile-app", kind="expo", port=1, pid=1, cwd="/x", cmd=[])
    flutter = PreviewService(repo="o/app", kind="flutter", port=3, pid=3, cwd="/z", cmd=[], base="/live/f/")
    web = PreviewService(repo="o/web", kind="vite", port=2, pid=2, cwd="/y", cmd=[], base="/live/w/")
    assert expo.native and not expo.frontend and expo.device == "phone"
    assert flutter.frontend and flutter.device == "phone" and flutter.upstream_base == "/"
    assert web.device is None and web.upstream_base == "/live/w/"
    session = PreviewSession(tenant_id="t", project_id="p", public_base="/live/", services=[expo, web])
    assert session.backends == []  # an Expo app is neither the frame nor an API


def test_spa_server_falls_back_to_index(tmp_path: Path) -> None:
    import socket
    import subprocess
    import sys
    import time
    import urllib.request

    (tmp_path / "index.html").write_text("<p>app</p>", encoding="utf-8")
    (tmp_path / "a.js").write_text("1", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, "-m", "evariste.services.spa_serve", str(tmp_path), str(port)],
                            stdout=subprocess.DEVNULL)
    try:
        for _ in range(50):
            try:
                body = urllib.request.urlopen(f"http://127.0.0.1:{port}/sign-in").read()
                break
            except OSError:
                time.sleep(0.1)
        assert body == b"<p>app</p>"
        assert urllib.request.urlopen(f"http://127.0.0.1:{port}/a.js").read() == b"1"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_rewrite_location_inside_the_proxy_path_is_kept() -> None:
    public = "/user/projects/prj/live/web/"
    assert rewrite_location("http://127.0.0.1:19000/user/projects/prj/live/web/home?x=1", public) == (
        "/user/projects/prj/live/web/home?x=1"
    )


def _session(*services) -> PreviewSession:
    from evariste.services.preview import PreviewService

    s = PreviewSession(tenant_id="t", project_id="p", public_base="/user/projects/p/live/")
    for repo, kind, port, extra in services:
        s.services.append(PreviewService(repo=repo, kind=kind, port=port, pid=1, cwd="/x", cmd=[], **extra))
    return s


def test_api_calls_go_to_the_backend_that_serves_the_route() -> None:
    from evariste.services.preview import pick_backend

    s = _session(
        ("org/web", "angular", 19000, {"base": "/user/projects/p/live/"}),
        ("org/login", "dotnet", 19001, {"routes": ["POST /Payment/register", "GET /ConfigAggregator"],
                                         "ports": [5236]}),
        ("org/core", "dotnet", 19002, {"routes": ["GET /Accounts/{id}", "GET /files/{*rest}"],
                                        "ports": [5200]}),
    )
    assert pick_backend(s, 5100, "/payment/register").repo == "org/login"
    assert pick_backend(s, 0, "/Accounts/42").repo == "org/core"
    assert pick_backend(s, 0, "/files/a/b/c.png").repo == "org/core"
    # No route matches: the port the app's own config runs it on decides.
    assert pick_backend(s, 5236, "/health").repo == "org/login"
    assert pick_backend(s, 9999, "/health") is None


def test_each_frontend_has_its_own_path() -> None:
    from evariste.services.preview import pick_frontend

    s = _session(
        ("org/frontend-mvp", "angular", 19000, {"base": "/user/projects/p/live/frontend-mvp/"}),
        ("org/frontend-admin", "angular", 19001, {"base": "/user/projects/p/live/frontend-admin/"}),
    )
    svc, rest = pick_frontend(s, "frontend-admin/main.js")
    assert svc.repo == "org/frontend-admin" and rest == "main.js"
    assert svc.upstream_base + rest == "/user/projects/p/live/frontend-admin/main.js"
    assert pick_frontend(s, "other/x")[0].repo == "org/frontend-mvp"


def test_default_frontend_prefers_one_already_listening(monkeypatch) -> None:
    """Root ``/p/{hash}/`` must not stick on a still-building admin when mvp is up."""
    from evariste.services import preview as pv
    from evariste.services.preview import pick_frontend

    s = _session(
        ("org/admin-portal", "angular", 19001, {"base": "/p/h/admin-portal/"}),
        ("org/frontend-mvp", "angular", 19000, {"base": "/p/h/frontend-mvp/"}),
    )
    monkeypatch.setattr(pv, "_pid_alive", lambda pid: True)
    monkeypatch.setattr(pv, "listening", lambda port: port == 19000)
    assert pick_frontend(s, "")[0].repo == "org/frontend-mvp"
    assert pick_frontend(s, "admin-portal/")[0].repo == "org/admin-portal"


def test_html_gets_its_base_and_the_api_shim() -> None:
    from evariste.services.preview import api_shim, rewrite_html

    shim = api_shim("/user/projects/p/live/_api", ["GET /Accounts/{id}", "POST https://ext.example/x"])
    page = rewrite_html('<html><head><base href="/"><title>x</title></head></html>',
                        "/user/projects/p/live/web/", shim)
    assert '<base href="/user/projects/p/live/web/">' in page
    assert page.index("<script>") < page.index("<title>")
    # Remote URLs are left alone in the route list; the template becomes a regex.
    assert '"^/Accounts/[^/]+/?$"' in shim and "ext.example" not in shim


def test_declared_ports_come_from_launch_settings(tmp_path: Path) -> None:
    from evariste.services.preview import declared_ports

    props = tmp_path / "Api" / "Properties"
    props.mkdir(parents=True)
    (props / "launchSettings.json").write_text(
        '{"profiles": {"http": {"applicationUrl": "http://localhost:5200"},'
        ' "https": {"applicationUrl": "https://localhost:7200;http://localhost:5201"}}}',
        encoding="utf-8",
    )
    assert declared_ports(tmp_path) == [5200, 5201, 7200]


def test_stop_ends_the_servers_a_watcher_started(tmp_path: Path) -> None:
    import os
    import subprocess
    import time

    from evariste.services.preview import PreviewService, stop

    # A watcher that starts its server as a child, like dotnet watch or npm exec.
    pidfile = tmp_path / "child.pid"
    proc = subprocess.Popen(["sh", "-c", f"sleep 60 & echo $! > {pidfile}; wait"], start_new_session=True)
    for _ in range(50):
        if pidfile.exists() and pidfile.read_text().strip():
            break
        time.sleep(0.05)
    child = int(pidfile.read_text())
    session = PreviewSession(tenant_id="t", project_id="stop", public_base="/x/")
    session.processes.append(proc)
    session.services.append(PreviewService(repo="o/a", kind="dotnet", port=1, pid=proc.pid, cwd="/x", cmd=[]))
    preview_mod._SESSIONS[("t", "stop")] = session
    stop("t", "stop")
    time.sleep(0.2)
    try:
        os.kill(child, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def test_start_fills_missing_apps_after_frontend_only_run(tmp_path: Path, monkeypatch) -> None:
    """issue EVARISTE-API-5: Run on the frontend alone left Live without a
    backend; start() used to return that session and every /_api/0 call 502'd.
    Launch app must start the missing backends in place."""
    import subprocess

    from evariste.services.preview import PreviewService, current, run, start, stop

    web = tmp_path / "web"
    api = tmp_path / "api"
    web.mkdir()
    api.mkdir()
    (web / "package.json").write_text('{"devDependencies": {"vite": "5"}}', encoding="utf-8")
    (api / "main.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\n", encoding="utf-8",
    )
    (api / "pyproject.toml").write_text(
        '[project]\nname = "api"\ndependencies = ["fastapi"]\n', encoding="utf-8",
    )
    launched: list[str] = []

    def fake_launch(session, name, path, spec, base, env, *, routes, branch, port=None):
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        session.processes.append(proc)
        launched.append(name)
        return PreviewService(
            repo=name, kind=spec.kind, port=port or 21000 + len(launched),
            pid=proc.pid, cwd=str(path), cmd=[],
        )

    monkeypatch.setattr(preview_mod, "_launch", fake_launch)
    repos = [("o/web", web), ("o/api", api)]
    kw = dict(tenant_id="t", project_id="gap", repos=repos, public_base="/live/")
    try:
        assert run(**kw, only=["o/web"]) == []
        assert [s.repo for s in current("t", "gap").services] == ["o/web"]
        session = start(**kw)
        assert {s.repo for s in session.services} == {"o/web", "o/api"}
        assert launched.count("o/web") == 1  # web kept; only api was added
        assert launched.count("o/api") == 1
    finally:
        stop("t", "gap")


def test_run_starts_or_restarts_only_the_asked_repos(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from evariste.services.preview import PreviewService, current, run, stop

    for name in ("web", "admin"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "package.json").write_text('{"devDependencies": {"vite": "5"}}', encoding="utf-8")
    (tmp_path / "docs").mkdir()
    launched = []

    def fake_launch(session, name, path, spec, base, env, *, routes, branch, port=None):
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        session.processes.append(proc)
        launched.append((name, base, port))
        return PreviewService(repo=name, kind=spec.kind, port=port or 20000 + len(launched),
                              pid=proc.pid, cwd=str(path), cmd=[])

    monkeypatch.setattr(preview_mod, "_launch", fake_launch)
    repos = [("o/web", tmp_path / "web"), ("o/admin", tmp_path / "admin"), ("o/docs", tmp_path / "docs")]
    kw = dict(tenant_id="t", project_id="run", repos=repos, public_base="/live/")
    try:
        assert run(**kw, only=["o/web"]) == []
        assert [s.repo for s in current("t", "run").services] == ["o/web"]
        # Two frontends in Live: each gets its own path, as a full start gives it.
        assert launched[0][1].startswith("/live/") and launched[0][1] != "/live/"
        first = current("t", "run").services[0]

        problems = run(**kw, only=["o/web", "o/admin", "o/docs"])
        assert len(problems) == 1 and problems[0].startswith("o/docs:")
        services = {s.repo: s for s in current("t", "run").services}
        assert set(services) == {"o/web", "o/admin"}
        # The restart keeps the port, so the open tab and the proxy still find it.
        assert services["o/web"].port == first.port and services["o/web"].pid != first.pid
        assert len(current("t", "run").processes) == 2

        # Stopping one app leaves the other; the last one ends the preview.
        preview_mod.stop_apps("t", "run", ["o/web"])
        assert [s.repo for s in current("t", "run").services] == ["o/admin"]
        preview_mod.stop_apps("t", "run", ["o/admin"])
        assert current("t", "run") is None
    finally:
        stop("t", "run")


def test_sync_after_edit_hot_reloads_source_and_restarts_on_dep_change(tmp_path: Path, monkeypatch) -> None:
    import subprocess

    from evariste.services.preview import PreviewService, current, run, stop, sync_after_edit

    web = tmp_path / "web"
    api = tmp_path / "api"
    web.mkdir()
    api.mkdir()
    (web / "package.json").write_text('{"devDependencies": {"vite": "5"}}', encoding="utf-8")
    (web / "node_modules").mkdir()
    marker = web / "node_modules" / ".package-lock.json"
    marker.write_text("{}", encoding="utf-8")
    (api / "main.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n", encoding="utf-8")
    (api / "requirements.txt").write_text("fastapi\n", encoding="utf-8")

    def fake_launch(session, name, path, spec, base, env, *, routes, branch, port=None):
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        session.processes.append(proc)
        return PreviewService(
            repo=name, kind=spec.kind, port=port or (21000 + len(session.services)),
            pid=proc.pid, cwd=str(path), cmd=[], base=base, routes=routes, branch=branch or "main",
        )

    monkeypatch.setattr(preview_mod, "_launch", fake_launch)
    repos = [("o/web", web), ("o/api", api)]
    try:
        assert run(tenant_id="t", project_id="sync", repos=repos,
                   only=["o/web", "o/api"], public_base="/live/") == []
        before = {s.repo: (s.pid, s.port) for s in current("t", "sync").services}

        # 1. Pure source edit (like Ctrl+S): processes stay alive, routes update in place.
        restarted = sync_after_edit(
            "t", "sync",
            changed_files={"o/web": ["src/App.tsx"], "o/api": ["main.py"]},
            routes={"o/api": ["POST /auth/login", "GET /users"]},
        )
        assert restarted == 0
        mid = {s.repo: s for s in current("t", "sync").services}
        assert mid["o/web"].pid == before["o/web"][0]
        assert mid["o/api"].pid == before["o/api"][0]
        assert mid["o/api"].routes == ["POST /auth/login", "GET /users"]
        assert marker.is_file()

        # 2. Dependency change in package.json: clears marker and restarts only o/web on the same port.
        restarted = sync_after_edit(
            "t", "sync",
            changed_files={"o/web": ["package.json"], "o/api": ["main.py"]},
            routes={"o/api": ["POST /auth/login", "GET /users"]},
        )
        assert restarted == 1
        after = {s.repo: s for s in current("t", "sync").services}
        assert after["o/web"].pid != before["o/web"][0]
        assert after["o/web"].port == before["o/web"][1]
        assert after["o/api"].pid == before["o/api"][0]
        assert not marker.is_file()
    finally:
        stop("t", "sync")


def test_routes_by_repo_groups_endpoints() -> None:
    from types import SimpleNamespace

    from evariste.services.preview import routes_by_repo

    graph = SimpleNamespace(nodes={
        "a": SimpleNamespace(kind="endpoint", route="GET /a", repo="org/api"),
        "b": SimpleNamespace(kind="function", route=None, repo="org/api"),
        "c": SimpleNamespace(kind="endpoint", route="POST /b", repo="org/login"),
    })
    assert routes_by_repo(graph) == {"org/api": ["GET /a"], "org/login": ["POST /b"]}


def test_ensure_dotnet_reuses_installed_sdk_and_ef(tmp_path: Path, monkeypatch) -> None:
    tools = tmp_path / "tools"
    sdk = tools / "dotnet" / "8.0"
    ef_dir = tools / "dotnet-tools" / "8.0"
    sdk.mkdir(parents=True)
    ef_dir.mkdir(parents=True)
    (sdk / "dotnet").write_text("#!/bin/true", encoding="utf-8")
    (sdk / "dotnet").chmod(0o755)
    (ef_dir / "dotnet-ef").write_text("#!/bin/true", encoding="utf-8")
    (ef_dir / "dotnet-ef").chmod(0o755)
    monkeypatch.setenv("EVARISTE_TOOLS_DIR", str(tools))
    monkeypatch.setattr(
        "evariste.services.runtimes.subprocess.run",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not reinstall")),
    )
    dotnet, ef, env = preview_mod.ensure_dotnet("8.0")
    assert Path(dotnet) == sdk / "dotnet"
    assert ef == ef_dir / "dotnet-ef"
    assert str(ef_dir) in env["PATH"] and env["DOTNET_ROOT"] == str(sdk)


def test_dotnet_launch_isolates_msbuild_and_keeps_packages(tmp_path: Path, monkeypatch) -> None:
    seen: dict = {}
    swept: list = []

    class FakeProc:
        pid = 4242

    real_popen = preview_mod.subprocess.Popen

    def fake_popen(cmd, **kw):
        if "PORT" not in (kw.get("env") or {}):
            return real_popen(cmd, **kw)
        seen.update(kw["env"])
        return FakeProc()

    monkeypatch.setenv("EVARISTE_TOOLS_DIR", str(tmp_path / "tools"))
    monkeypatch.delenv("NUGET_PACKAGES", raising=False)
    monkeypatch.setattr(preview_mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(preview_mod, "_kill_strays", lambda root, marker: swept.append((root, marker)) or [])
    session = PreviewSession(tenant_id="t", project_id="p", public_base="/live/", auth_token="x")
    spec = preview_mod._Spec(kind="dotnet", cmd_template=["dotnet", "watch", "run", "--urls", "http://127.0.0.1:{port}"])
    svc = preview_mod._launch(session, "api", tmp_path, spec, "", {}, routes=[], branch=None)

    assert svc is not None and swept == [(tmp_path, "dotnet")]
    assert seen["MSBUILDDISABLENODEREUSE"] == "1"
    assert seen["DOTNET_CLI_USE_MSBUILD_SERVER"] == "0"
    assert seen["NUGET_PACKAGES"] == str(tmp_path / "tools" / "nuget")


def test_kill_strays_only_hits_processes_inside_the_repo(tmp_path: Path) -> None:
    import subprocess
    import sys

    import pytest

    if not Path("/proc/self/cwd").exists():
        pytest.skip("needs /proc")
    inside, outside = tmp_path / "repo" / "Api", tmp_path / "other"
    inside.mkdir(parents=True)
    outside.mkdir()
    code = "import time; time.sleep(60)  # evariste-stray"
    a = subprocess.Popen([sys.executable, "-c", code], cwd=inside)
    b = subprocess.Popen([sys.executable, "-c", code], cwd=outside)
    try:
        killed = preview_mod._kill_strays(tmp_path / "repo", "evariste-stray")
        assert killed == [a.pid]
        assert a.wait(timeout=5) != 0 and b.poll() is None
    finally:
        a.kill(); b.kill()


def test_start_restarts_only_the_dead_app(tmp_path: Path, monkeypatch) -> None:
    """One crashed app must not take the rest of Live down with it."""
    import subprocess

    from evariste.services.preview import PreviewService, current, run, start, stop

    for name in ("web", "api"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "package.json").write_text(
            '{"devDependencies": {"vite": "5"}}', encoding="utf-8",
        )
    launched: list[str] = []

    def fake_launch(session, name, path, spec, base, env, *, routes, branch, port=None):
        proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
        session.processes.append(proc)
        launched.append(name)
        return PreviewService(
            repo=name, kind=spec.kind, port=port or 22000 + len(launched),
            pid=proc.pid, cwd=str(path), cmd=[],
        )

    monkeypatch.setattr(preview_mod, "_launch", fake_launch)
    repos = [("o/web", tmp_path / "web"), ("o/api", tmp_path / "api")]
    kw = dict(tenant_id="t", project_id="dead", repos=repos, public_base="/live/")
    try:
        assert run(**kw, only=["o/web", "o/api"]) == []
        web = next(s for s in current("t", "dead").services if s.repo == "o/web")
        api = next(s for s in current("t", "dead").services if s.repo == "o/api")
        os_kill = __import__("os").kill
        os_kill(web.pid, 9)
        __import__("time").sleep(0.05)
        session = start(**kw)
        assert {s.repo for s in session.services} == {"o/web", "o/api"}
        assert launched.count("o/web") == 2
        assert launched.count("o/api") == 1  # still the original process
        assert next(s for s in session.services if s.repo == "o/api").pid == api.pid
    finally:
        stop("t", "dead")


def test_start_failure_detects_dotnet_watch_idle_after_cs_error(tmp_path: Path) -> None:
    from evariste.services.preview import PreviewService, start_failure

    log = tmp_path / ".evariste-preview"
    log.mkdir()
    (log / "preview.log").write_text(
        "\n".join([
            "dotnet watch 🔥 File changed: Logic/LUser.cs",
            "Logic/LUser.cs(485,19): error CS0103: The name '_teamRepository' does not exist",
            "dotnet watch ⏳ Waiting for a file to change before restarting dotnet...",
        ]) + "\n",
        encoding="utf-8",
    )
    svc = PreviewService(
        repo="o/api", kind="dotnet", port=19001, pid=1, cwd=str(tmp_path), cmd=[],
    )
    said = start_failure(svc)
    assert said is not None
    assert "CS0103" in said
    assert "Waiting for a file" in said


def test_start_failure_clears_after_successful_rebuild(tmp_path: Path) -> None:
    from evariste.services.preview import PreviewService, start_failure

    log = tmp_path / ".evariste-preview"
    log.mkdir()
    (log / "preview.log").write_text(
        "\n".join([
            "error CS0103: The name '_teamRepository' does not exist",
            "dotnet watch ⏳ Waiting for a file to change before restarting dotnet...",
            "Build succeeded.",
            "Now listening on: http://127.0.0.1:5000",
        ]) + "\n",
        encoding="utf-8",
    )
    svc = PreviewService(
        repo="o/api", kind="dotnet", port=19001, pid=1, cwd=str(tmp_path), cmd=[],
    )
    assert start_failure(svc) is None


def test_start_failure_ignores_mid_build_without_hard_error(tmp_path: Path) -> None:
    from evariste.services.preview import PreviewService, start_failure

    log = tmp_path / ".evariste-preview"
    log.mkdir()
    (log / "preview.log").write_text(
        "Building...\nnpm warn deprecated foo@1.0.0\n",
        encoding="utf-8",
    )
    svc = PreviewService(
        repo="o/web", kind="vite", port=19002, pid=1, cwd=str(tmp_path), cmd=[],
    )
    assert start_failure(svc) is None


def test_reapply_env_survives_evict_port_shrinking_services(
    tmp_path: Path, monkeypatch,
) -> None:
    """Regression for EVARISTE-API-E: _launch calls _evict_port(svc.port), which
    removes the old PreviewService from session.services before returning the
    new one. reapply_env must neither raise IndexError nor overwrite siblings."""
    from evariste.services import preview as pv

    web_dir = tmp_path / "web"
    api_dir = tmp_path / "api"
    web_dir.mkdir()
    api_dir.mkdir()
    (web_dir / "package.json").write_text(
        '{"dependencies":{"vite":"^5.0.0"},"scripts":{"dev":"vite"}}',
        encoding="utf-8",
    )
    (api_dir / "requirements.txt").write_text("fastapi\nuvicorn\n", encoding="utf-8")
    (api_dir / "main.py").write_text(
        "from fastapi import FastAPI\napp = FastAPI()\n",
        encoding="utf-8",
    )

    s_web = pv.PreviewService(
        repo="o/web", kind="vite", port=19101, pid=41001,
        cwd=str(web_dir), cmd=["vite"], base="/",
    )
    s_api = pv.PreviewService(
        repo="o/api", kind="python", port=19102, pid=41002,
        cwd=str(api_dir), cmd=["uvicorn"], base="/", routes=["/v1"],
    )
    session = pv.PreviewSession(
        tenant_id="t_evict",
        project_id="prj_evict",
        public_base="/p/hevict/",
        services=[s_web, s_api],
    )
    pv._SESSIONS[("t_evict", "prj_evict")] = session

    next_pid = iter([51001, 51002])

    def _fake_end(_sess: pv.PreviewSession, _svc: pv.PreviewService) -> None:
        return None

    def _fake_launch(
        sess: pv.PreviewSession, name: str, path: Path, spec, base: str,
        env, *, routes, branch, port=None,
    ):
        # Mirror real _launch -> _evict_port(pinned): remove any existing
        # service on the same port from sess.services before returning fresh.
        for existing in list(sess.services):
            if existing.port == port:
                sess.services.remove(existing)
        return pv.PreviewService(
            repo=name, kind=spec.kind, port=port or 19999, pid=next(next_pid),
            cwd=str(path), cmd=["fake"], base=base, routes=routes, branch=branch,
        )

    monkeypatch.setattr(pv, "_pid_alive", lambda _pid: True)
    monkeypatch.setattr(pv, "_end", _fake_end)
    monkeypatch.setattr(pv, "_launch", _fake_launch)
    try:
        restarted = pv.reapply_env("t_evict", "prj_evict", {"API_SECRET": "rotated"})
        assert restarted == 2
        assert {s.repo for s in session.services} == {"o/web", "o/api"}
        assert {s.pid for s in session.services} == {51001, 51002}
    finally:
        pv._SESSIONS.pop(("t_evict", "prj_evict"), None)

