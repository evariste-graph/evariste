"""``evariste sim``: open a project's Expo app, as Live runs it, in the iOS Simulator.

Live runs the app's Metro on the server behind Expo's tunnel; this boots an
iPhone simulator on this Mac, installs the Expo Go build for the app's SDK,
and opens the tunnel's ``exp://`` address in it. Edits Évariste makes on the
branch reload on the simulator.
"""

from __future__ import annotations

import argparse
import json
import plistlib
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_EXPO_GO = "host.exp.Exponent"
_VERSIONS = "https://api.expo.dev/v2/versions/latest"
_WAIT_S = 15 * 60


class SimError(RuntimeError):
    pass


def _xcrun(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["xcrun", "simctl", *args], capture_output=True, text=True)
    if check and proc.returncode != 0:
        raise SimError(f"simctl {args[0]}: {(proc.stderr or proc.stdout).strip()}")
    return proc


def _runtime_version(runtime: str) -> Tuple[int, ...]:
    """``com.apple.CoreSimulator.SimRuntime.iOS-18-2`` → ``(18, 2)``."""
    return tuple(int(n) for n in re.findall(r"\d+", runtime.rsplit(".", 1)[-1]))


def pick_device(devices: Dict[str, List[Dict[str, Any]]], name: Optional[str]) -> Optional[Dict[str, Any]]:
    """A booted iPhone first, else the named one, else the newest iOS's last iPhone."""
    phones = [(rt, d) for rt, ds in devices.items() if "iOS" in rt for d in ds
              if d.get("isAvailable", True) and d["name"].startswith("iPhone")]
    if name:
        phones = [(rt, d) for rt, d in phones if d["name"] == name]
    booted = [d for _rt, d in phones if d.get("state") == "Booted"]
    if booted:
        return booted[0]
    phones.sort(key=lambda p: _runtime_version(p[0]))
    return phones[-1][1] if phones else None


def boot(name: Optional[str]) -> str:
    listed = json.loads(_xcrun("list", "devices", "available", "-j").stdout)
    device = pick_device(listed.get("devices", {}), name)
    if device is None:
        runtimes = json.loads(_xcrun("list", "runtimes", "-j").stdout).get("runtimes", [])
        if not any(r.get("platform") == "iOS" or "iOS" in r.get("identifier", "") for r in runtimes):
            raise SimError("Xcode has no iOS simulator yet. Install one (about 8 GB) with "
                           "`xcodebuild -downloadPlatform iOS`, or in Xcode: Settings, Components.")
        raise SimError(f"no iPhone simulator{f' named {name!r}' if name else ''}. "
                       "Add one in Xcode: Window, Devices and Simulators.")
    if device.get("state") != "Booted":
        print(f"booting {device['name']}…")
        _xcrun("boot", device["udid"], check=False)
    subprocess.run(["open", "-a", "Simulator", "--args", "-CurrentDeviceUDID", device["udid"]],
                   capture_output=True)
    return device["udid"]


def _installed_version(udid: str) -> Optional[str]:
    proc = _xcrun("get_app_container", udid, _EXPO_GO, check=False)
    if proc.returncode != 0:
        return None
    try:
        with open(Path(proc.stdout.strip()) / "Info.plist", "rb") as fh:
            return plistlib.load(fh).get("CFBundleShortVersionString")
    except (OSError, plistlib.InvalidFileException):
        return ""


def ensure_expo_go(udid: str, sdk: Optional[str]) -> None:
    """The Expo Go build Expo publishes for this SDK, installed once."""
    import httpx

    data = httpx.get(_VERSIONS, timeout=30).json().get("data", {})
    entry = (data.get("sdkVersions") or {}).get(sdk or "", {})
    url = entry.get("iosClientUrl") or data.get("iosUrl")
    version = entry.get("iosClientVersion") or data.get("iosVersion") or "latest"
    if not url:
        raise SimError(f"Expo publishes no simulator build of Expo Go for SDK {sdk}.")
    if _installed_version(udid) == version:
        return
    folder = Path.home() / ".evariste" / "expo-go" / f"Exponent-{version}.app"
    if not folder.is_dir():
        print(f"downloading Expo Go {version} for the simulator…")
        archive = folder.with_suffix(".tar.gz")
        folder.parent.mkdir(parents=True, exist_ok=True)
        with httpx.stream("GET", url, timeout=300, follow_redirects=True) as r:
            r.raise_for_status()
            with open(archive, "wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
        folder.mkdir()
        with tarfile.open(archive) as tar:
            try:
                tar.extractall(folder, filter="data")
            except TypeError:  # Python before 3.11.4: no extraction filters
                tar.extractall(folder)
        archive.unlink()
    print(f"installing Expo Go {version}…")
    _xcrun("install", udid, str(folder))


def _project_id(args: argparse.Namespace, base: str, key: str) -> str:
    from evariste.runtime.live_link import list_projects, pick_project, read_link

    if not args.project:
        link = read_link(".")
        if link:
            return link["project_id"]
        raise SimError("name the project: `evariste sim <project>` (or run it in a linked repo).")
    project = pick_project(list_projects(args.server, key), args.project)
    if project is None:
        raise SimError(f"no single project matches {args.project!r}. `evariste link` lists them.")
    return project["id"]


def _expo_app(state: Dict[str, Any], repo: Optional[str]) -> Optional[Dict[str, Any]]:
    apps = [a for a in state.get("preview_apps") or [] if a.get("kind") == "expo"]
    if repo:
        apps = [a for a in apps if a["repo"] == repo or a["repo"].split("/")[-1] == repo]
    return apps[0] if apps else None


def _json(response: Any) -> Dict[str, Any]:
    response.raise_for_status()
    return response.json()


def wait_for_app(client: Any, base: str, project_id: str, repo: Optional[str]) -> Dict[str, Any]:
    """Live's Expo app once its tunnel is up; started first with ``--repo``."""
    url = f"{base}/user/projects/{project_id}/workspace"
    state = _json(client.get(url))
    app = _expo_app(state, repo)
    if (app is None or not app.get("running")) and repo:
        full = next((r["name"] for r in state.get("repos", [])
                     if r["name"] == repo or r["name"].split("/")[-1] == repo), repo)
        print(f"starting {full} in Live…")
        _json(client.post(f"{base}/user/projects/{project_id}/preview/run", json={"repos": [full]}))
    elif app is None:
        raise SimError("no Expo app runs in this project's Live. Press Run on it, "
                       "or pass --repo <name> to start it.")
    said = ""
    deadline = time.monotonic() + _WAIT_S
    while time.monotonic() < deadline:
        app = _expo_app(_json(client.get(url)), repo)
        if app is not None and app.get("native_url"):
            return app
        if app is not None and not app.get("running"):
            raise SimError(f"{app['repo']} stopped: {app.get('log') or 'see its log in Live'}")
        line = (app or {}).get("log") or "waiting for the tunnel…"
        if line != said:
            print(f"  {line[:120]}")
            said = line
        time.sleep(3)
    raise SimError("the app's tunnel did not come up in 15 minutes.")


def cmd_sim(args: argparse.Namespace) -> int:
    import httpx

    from evariste.core.config import require_login, ws_url_to_http_base

    if sys.platform != "darwin" or not shutil.which("xcrun"):
        print("evariste sim: the iOS Simulator needs a Mac with Xcode "
              "(App Store, then `xcode-select --install`). On any phone, scan the QR code in Live.",
              file=sys.stderr)
        return 2
    cfg = require_login()
    args.server = cfg.server_url
    base = ws_url_to_http_base(cfg.server_url)
    try:
        project_id = _project_id(args, base, cfg.api_key or "")
        with httpx.Client(timeout=60, headers={"Authorization": f"Bearer {cfg.api_key}"}) as client:
            app = wait_for_app(client, base, project_id, args.repo)
        udid = boot(args.device)
        ensure_expo_go(udid, app.get("sdk"))
        print(f"opening {app['repo']} on {app.get('branch') or 'its branch'}…")
        _xcrun("openurl", udid, app["native_url"])
    except (SimError, httpx.HTTPError) as exc:
        print(f"evariste sim: {exc}", file=sys.stderr)
        return 1
    print(f"{app['native_url']} is open in the simulator; edits on the branch reload there.")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "sim",
        help="Open a project's Expo app, as Live runs it, in the iOS Simulator.",
        description=(
            "Boots an iPhone simulator, installs Expo Go for the app's SDK, and opens "
            "the app Live runs on the server (Metro behind Expo's tunnel). Needs Xcode."),
    )
    p.add_argument("project", nargs="?", help="Project name or id (default: the linked one).")
    p.add_argument("--repo", help="The Expo repo, e.g. mobile-app; started in Live if it is not running.")
    p.add_argument("--device", help='Simulator name, e.g. "iPhone 16 Pro" (default: the newest iPhone).')
    p.set_defaults(func=cmd_sim)
