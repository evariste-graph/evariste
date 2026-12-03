"""``install``, ``uninstall``, ``add-to-workspace``, ``add-to-claude-desktop``, ``start``: editor wiring."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

from evariste.core.config import (
    resolve_evariste_mcp_binary as _resolve_evariste_mcp_binary,
)


def cmd_start(args: argparse.Namespace) -> int:
    """MCP + recall hook + AGENTS.md. Login is optional."""
    from evariste.agent.recall import install_loop

    repo = Path(args.repo).expanduser().resolve()
    hosted = bool(getattr(args, "hosted", False))
    add = cmd_add_to_workspace(
        argparse.Namespace(
            path=str(repo),
            name="evariste",
            command=args.command,
            replace=True,
            hosted=hosted,
        ),
    )
    if add != 0:
        return add
    bin_path = shutil.which("evariste") or sys.argv[0] or "evariste"
    try:
        bin_path = str(Path(bin_path).resolve())
    except OSError:
        bin_path = str(bin_path)
    written = install_loop(
        repo, evariste_bin=bin_path, mcp_command=args.command,
        mcp_entry=_hosted_entry() if hosted else None,
    )
    print(f"wrote {written['hooks']}")
    if written.get("rule"):
        print(f"wrote {written['rule']}")
    print(f"wrote {written['agents']}")
    print(f"wrote {written['claude']}")
    print(f"wrote {written['mcp']}")
    print(
        "Recall is live on the next prompt. "
        "Local stamps are on; `evariste disable` opts out."
    )
    return 0 if add == 0 else add


def cmd_add_repo(args: argparse.Namespace) -> int:
    """Add a local repository directory to the current workspace's `.evariste/repos.json`."""
    workspace = Path(args.workspace).expanduser().resolve()
    target = Path(args.path).expanduser().resolve()
    if not target.is_dir():
        print(f"evariste add: {target} is not a directory.", file=sys.stderr)
        return 2
    ev_dir = workspace / ".evariste"
    ev_dir.mkdir(parents=True, exist_ok=True)
    manifest = ev_dir / "repos.json"
    data: Dict[str, Any] = {"repos": []}
    if manifest.is_file():
        try:
            loaded = json.loads(manifest.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("repos"), list):
                data = loaded
        except Exception:
            pass
    repo_name = args.name or target.name
    entries = [
        e for e in data["repos"]
        if not (isinstance(e, dict) and Path(str(e.get("path", ""))).resolve() == target)
    ]
    entries.append({"name": repo_name, "path": str(target)})
    data["repos"] = entries
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(f"added local repo '{repo_name}' ({target}) -> {manifest}")
    return 0


def _source_mtime_fingerprint(paths: list[Path]) -> float:
    """Return the latest mtime across source files in ``paths`` for auto-sync polling."""
    skip = {".git", ".cursor", ".evariste", ".venv", "venv", "node_modules", "__pycache__", "dist", "build"}
    exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".cs", ".java", ".dart"}
    latest = 0.0
    for root in paths:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in skip]
            for fn in filenames:
                if Path(fn).suffix in exts:
                    try:
                        m = os.path.getmtime(os.path.join(dirpath, fn))
                        if m > latest:
                            latest = m
                    except OSError:
                        pass
    return latest


def cmd_up(args: argparse.Namespace) -> int:
    """One-command local launcher: auto-detects local repos, pre-scans graph, starts file watcher + Web UI."""
    import threading
    import time
    import webbrowser

    from evariste.auth.tenancy import _discover_local_repos, ensure_local_identity
    from evariste.cli.commands.server import server_main
    from evariste.repositories import Store
    from evariste.services.scanning import rescan_project

    repo = Path(args.repo).expanduser().resolve()
    project_name = args.name or repo.name or "Workspace"
    port = int(args.port or 8080)
    host = str(args.host or "127.0.0.1")

    if not args.no_wire and repo.is_dir():
        try:
            cmd_start(
                argparse.Namespace(
                    repo=str(repo),
                    command=None,
                    hosted=False,
                )
            )
        except Exception:
            pass

    db_dir = Path.home() / ".evariste" / "local"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_path = str(args.db or (db_dir / "tenants.db"))

    os.environ["EVARISTE_LOCAL_MODE"] = "1"
    os.environ["EVARISTE_PROJECT_NAME"] = project_name
    os.environ["EVARISTE_LOCAL_REPO_PATH"] = str(repo)
    os.environ.setdefault("EVARISTE_TENANTS_DB", db_path)
    os.environ.setdefault("EVARISTE_PUBLIC_URL", f"http://localhost:{port}")

    # Pre-scan local repositories on boot so the UI opens with the full graph ready.
    discovered = _discover_local_repos(repo) if repo.is_dir() else []
    nodes_count = 0
    edges_count = 0
    try:
        store = Store(db_path)
        tenant, _ = ensure_local_identity(store)
        projects = store.projects.list(tenant.id)
        if projects:
            pid = str(projects[0]["id"])
            scan_res = rescan_project(tenant_id=tenant.id, project_id=pid, store=store)
            nodes_count = scan_res.nodes
            edges_count = scan_res.edges

            if not getattr(args, "no_watch", False) and discovered:
                repo_paths = [p for _, p in discovered]

                def _watch_loop() -> None:
                    last_mtime = _source_mtime_fingerprint(repo_paths)
                    while True:
                        time.sleep(3.0)
                        cur = _source_mtime_fingerprint(repo_paths)
                        if cur > last_mtime:
                            last_mtime = cur
                            try:
                                rescan_project(tenant_id=tenant.id, project_id=pid, store=store)
                            except Exception:
                                pass

                threading.Thread(target=_watch_loop, daemon=True, name="evariste-local-watcher").start()
    except Exception:
        pass

    url = f"http://localhost:{port}/app"
    repo_summary = f"{project_name} ({len(discovered)} local {'repo' if len(discovered) == 1 else 'repos'})"
    graph_summary = f"{nodes_count:,} nodes · {edges_count:,} edges (auto-sync active)"
    print("╭──────────────────────────────────────────────────────────────╮")
    print("│  Évariste · Local Single-Project Workspace                   │")
    print(f"│  Workspace : {repo_summary:<47} │")
    print(f"│  Graph     : {graph_summary:<47} │")
    print(f"│  Web UI    : {url:<47} │")
    print("│  Agent GPS : .cursor/mcp.json + .cursor/hooks.json + CLAUDE  │")
    print("╰──────────────────────────────────────────────────────────────╯")

    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    return server_main(["--host", host, "--port", str(port), "--tenants-db", db_path])


def cmd_install(args: argparse.Namespace) -> int:
    """Symlink ``.venv/bin/evariste-mcp`` into ``--target``.

    This is the only thing standing between today's "paste a path"
    UX and tomorrow's daemon UX. We do *symlink* (not copy) so a
    ``pip install --upgrade`` in the source venv is immediately
    visible system-wide without re-running install.
    """
    target_dir = Path(args.target).expanduser()
    src = Path(sys.executable).parent / "evariste-mcp"
    if not src.exists():
        print(
            f"evariste install: cannot find {src}. Did you "
            f"`pip install -e .` in this venv?",
            file=sys.stderr,
        )
        return 2

    if not target_dir.exists():
        print(
            f"evariste install: target dir {target_dir} does not "
            f"exist. Pass --target with a writable bin dir on your "
            f"$PATH (try ~/.local/bin or /usr/local/bin).",
            file=sys.stderr,
        )
        return 2

    dest = target_dir / "evariste-mcp"
    if dest.exists() or dest.is_symlink():
        if not args.force:
            print(
                f"evariste install: {dest} already exists. Re-run "
                f"with --force to replace it.",
                file=sys.stderr,
            )
            return 2
        try:
            dest.unlink()
        except OSError as e:
            print(f"evariste install: cannot remove {dest}: {e}",
                  file=sys.stderr)
            return 2

    try:
        os.symlink(src, dest)
    except OSError as e:
        # The classic failure mode: /usr/local/bin requires sudo on
        # macOS for non-Homebrew users. Tell them exactly what to do
        # rather than burying the errno.
        print(
            f"evariste install: cannot symlink {src} → {dest}: {e}\n"
            f"  hint: try `sudo evariste install` or "
            f"`evariste install --target ~/.local/bin`",
            file=sys.stderr,
        )
        return 2

    print(f"installed {dest} → {src}")
    print("Add the following to your editor's MCP config:")
    print('  {"mcpServers": {"evariste": {"command": "evariste-mcp"}}}')
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    target_dir = Path(args.target).expanduser()
    dest = target_dir / "evariste-mcp"
    if not (dest.exists() or dest.is_symlink()):
        print(f"evariste uninstall: nothing to remove at {dest}.")
        return 0
    try:
        dest.unlink()
    except OSError as e:
        print(f"evariste uninstall: cannot remove {dest}: {e}",
              file=sys.stderr)
        return 2
    print(f"removed {dest}")
    return 0


def cmd_add_to_workspace(args: argparse.Namespace) -> int:
    """Wire a repo up to evariste by writing ``<repo>/.cursor/mcp.json``.

    Why per-workspace and not the global ``~/.cursor/mcp.json``:
    Cursor spawns each MCP server's process with ``cwd`` equal to
    where the config file sits. A *global* mcp.json therefore lands
    ``cwd = $HOME``, and the shim tries to scan the user's entire
    home directory — Cursor's MCP boot timeout fires long before
    that finishes. A per-repo file gives ``cwd = <repo>``, which is
    exactly the unit of work the graph caches per-tenant.
    """
    repo = Path(args.path).expanduser().resolve()
    if not repo.is_dir():
        print(
            f"evariste add-to-workspace: {repo} is not a directory.",
            file=sys.stderr,
        )
        return 2

    hosted = bool(getattr(args, "hosted", False))
    entry: Dict[str, Any]
    if hosted:
        try:
            entry = _hosted_entry()
        except RuntimeError as e:
            print(f"evariste add-to-workspace: {e}", file=sys.stderr)
            return 2
    cmd = args.command
    if not hosted and not cmd:
        cmd = _resolve_evariste_mcp_binary()
        if not cmd:
            print(
                "evariste add-to-workspace: cannot find evariste-mcp. "
                "Install the wheel (curl …/install.sh), ensure "
                f"{Path.home() / '.local' / 'bin'} is on PATH when you run this "
                "command, or pass --command /full/path/to/evariste-mcp.",
                file=sys.stderr,
            )
            return 2

    cursor_dir = repo / ".cursor"
    cursor_dir.mkdir(parents=True, exist_ok=True)
    mcp_path = cursor_dir / "mcp.json"

    # Merge with anything already there. We never blow away other
    # MCP servers — they might be the user's daily drivers.
    existing: Dict[str, Any] = {}
    if mcp_path.exists():
        try:
            existing = json.loads(mcp_path.read_text())
        except json.JSONDecodeError as e:
            print(
                f"evariste add-to-workspace: {mcp_path} is not valid "
                f"JSON ({e}). Refusing to overwrite — fix it manually "
                f"or pass --replace once it's clean.",
                file=sys.stderr,
            )
            return 2
        if not isinstance(existing, dict):
            existing = {}

    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}

    if args.name in servers and not args.replace:
        print(
            f"evariste add-to-workspace: {mcp_path} already has a "
            f"server named '{args.name}'. Re-run with --replace to "
            f"overwrite, or --name <other> to add a second entry.",
            file=sys.stderr,
        )
        return 2

    servers[args.name] = entry if hosted else {"command": cmd}
    existing["mcpServers"] = servers

    mcp_path.write_text(json.dumps(existing, indent=2) + "\n")
    if hosted:
        from evariste.agent.recall import ignore_secret_files
        ignore_secret_files(repo, [".cursor/mcp.json"])

    print(f"wrote {mcp_path}")
    print(
        "Restart Cursor (full quit, ⌘Q on macOS), then reopen the "
        "workspace. Check Cursor Settings → MCP for a green status.")
    return 0


def _hosted_entry() -> Dict[str, Any]:
    from evariste.core.config import hosted_mcp_entry, load
    return hosted_mcp_entry(load())


def claude_desktop_config_path() -> Path:
    """Claude Desktop's per-user MCP file. Overridable in tests."""
    override = os.environ.get("EVARISTE_CLAUDE_DESKTOP_CONFIG")
    if override:
        return Path(override)
    if sys.platform == "darwin":
        return (
            Path.home() / "Library" / "Application Support"
            / "Claude" / "claude_desktop_config.json"
        )
    if sys.platform == "win32":
        base = os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "Claude" / "claude_desktop_config.json"
    return Path.home() / ".config" / "Claude" / "claude_desktop_config.json"


def cmd_add_to_claude_desktop(args: argparse.Namespace) -> int:
    """Write Claude Desktop user config + repo GPS files."""
    from evariste.agent.recall import install_loop, write_mcp_json

    cmd = args.command
    if not cmd:
        cmd = _resolve_evariste_mcp_binary()
        if not cmd:
            print(
                "evariste add-to-claude-desktop: cannot find evariste-mcp. "
                "Install the wheel or pass --command /full/path/to/evariste-mcp.",
                file=sys.stderr,
            )
            return 2

    desktop = claude_desktop_config_path()
    if desktop.is_file() and not args.replace:
        try:
            existing = json.loads(desktop.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        servers = existing.get("mcpServers") if isinstance(existing, dict) else {}
        if isinstance(servers, dict) and args.name in servers:
            print(
                f"evariste add-to-claude-desktop: {desktop} already has "
                f"'{args.name}'. Re-run with --replace.",
                file=sys.stderr,
            )
            return 2
    write_mcp_json(desktop, cmd, name=args.name)
    print(f"wrote {desktop}")

    repo = Path(args.repo).expanduser().resolve()
    if not repo.is_dir():
        print(
            f"evariste add-to-claude-desktop: {repo} is not a directory.",
            file=sys.stderr,
        )
        return 2
    bin_path = shutil.which("evariste") or sys.argv[0] or "evariste"
    try:
        bin_path = str(Path(bin_path).resolve())
    except OSError:
        bin_path = str(bin_path)
    written = install_loop(repo, evariste_bin=bin_path, mcp_command=cmd)
    print(f"wrote {written['claude']}")
    print(f"wrote {written['mcp']}")
    print("Quit Claude Desktop / Claude Code fully and reopen the repo.")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    # ----- install / uninstall -----
    p_install = sub.add_parser(
        "install",
        help="Symlink evariste-mcp onto your system PATH.",
        description=(
            "Editors don't inherit your shell's PATH, so a venv-only "
            "`evariste-mcp` is invisible to Cursor. This command "
            "creates a symlink at /usr/local/bin/evariste-mcp (or "
            "wherever --target points) so Cursor's mcp.json can use "
            "the bare command without an absolute path."),
    )
    p_install.add_argument(
        "--target",
        default="/usr/local/bin",
        help="Directory to symlink into. Default: /usr/local/bin.",
    )
    p_install.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing symlink at the target location.",
    )
    p_install.set_defaults(func=cmd_install)

    p_un = sub.add_parser(
        "uninstall",
        help="Remove the system-PATH symlink installed by `install`.",
    )
    p_un.add_argument("--target", default="/usr/local/bin")
    p_un.set_defaults(func=cmd_uninstall)

    # ----- add-to-workspace -----
    # The "right" install model for Cursor is per-workspace: a global
    # ~/.cursor/mcp.json gets spawned with cwd=~ which makes the shim
    # try to scan the user's entire home directory. Per-workspace
    # mcp.json's land cwd=workspace-root, which is exactly what
    # evariste-mcp needs. This subcommand drops that file in for you.
    p_add = sub.add_parser(
        "add-to-workspace",
        help="Drop .cursor/mcp.json into a repo so Cursor wires evariste up there.",
        description=(
            "Writes <repo>/.cursor/mcp.json that registers evariste-mcp "
            "as an MCP server for that repo. Cursor will spawn the shim "
            "with cwd = <repo>, which is what makes the per-repo graph "
            "work. Safe to re-run; existing servers in the file are "
            "preserved unless you pass --replace."),
    )
    p_add.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Repo root to wire up. Defaults to the current directory.",
    )
    p_add.add_argument(
        "--name",
        default="evariste",
        help="Server identifier inside mcp.json. Default: evariste.",
    )
    p_add.add_argument(
        "--command",
        help=(
            "Override the command Cursor runs to spawn the shim. "
            "Defaults to the *absolute* path of evariste-mcp in this "
            "venv (so Cursor finds it without inheriting your shell "
            "PATH). Pass `evariste-mcp` if you've run `evariste "
            "install` and want the bare command."),
    )
    p_add.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite an existing entry with the same --name.",
    )
    p_add.add_argument(
        "--hosted",
        action="store_true",
        help=("Point Cursor at the hosted graph (https://…/v1/mcp + your key) "
              "instead of spawning evariste-mcp. The file is git-ignored."),
    )
    p_add.set_defaults(func=cmd_add_to_workspace)

    p_claude = sub.add_parser(
        "add-to-claude-desktop",
        help="Write Claude Desktop MCP config + CLAUDE.md / .mcp.json.",
        description=(
            "Claude Desktop reads a per-user config (not .cursor/). "
            "This writes that file and, in --repo, the Claude Code "
            "GPS files (.mcp.json + CLAUDE.md) via install_loop."
        ),
    )
    p_claude.add_argument(
        "--repo",
        default=".",
        help="Repo that receives CLAUDE.md and .mcp.json. Default: .",
    )
    p_claude.add_argument(
        "--command",
        help="Override the evariste-mcp binary written into the configs.",
    )
    p_claude.add_argument(
        "--replace",
        action="store_true",
        help="Overwrite an existing 'evariste' server entry.",
    )
    p_claude.add_argument(
        "--name",
        default="evariste",
        help="Server identifier. Default: evariste.",
    )
    p_claude.set_defaults(func=cmd_add_to_claude_desktop)

    p_start = sub.add_parser(
        "start",
        help="Wire MCP + recall hook + AGENTS.md + CLAUDE.md in one command.",
        description=(
            "GPS install: write .cursor/mcp.json, a beforeSubmitPrompt "
            "hook that runs `evariste recall --hook`, AGENTS.md, "
            "CLAUDE.md, and repo-root .mcp.json (Claude Code). Login is "
            "optional — local recall does not need a key. Local stamps "
            "default on; `evariste disable` opts out."
        ),
    )
    p_start.add_argument(
        "repo",
        nargs="?",
        default=".",
        help="Repo root. Default: current directory.",
    )
    p_start.add_argument(
        "--command",
        help="Override the evariste-mcp binary written into mcp.json.",
    )
    p_start.add_argument(
        "--hosted",
        action="store_true",
        help="Write the hosted https://…/v1/mcp URL instead of the local shim.",
    )
    p_start.set_defaults(func=cmd_start)

    p_up = sub.add_parser(
        "up",
        help="Launch the local Single-Project Workspace UI + wire Cursor/Claude hooks in one command.",
        description=(
            "One-command local launcher: wires .cursor/mcp.json, .cursor/hooks.json, "
            ".cursor/rules/evariste-first.mdc, AGENTS.md, and CLAUDE.md in the target "
            "folder, then starts the local Single-Project Web UI at http://localhost:8080/app."
        ),
    )
    p_up.add_argument("repo", nargs="?", default=".", help="Workspace directory (default: .)")
    p_up.add_argument("--port", type=int, default=8080, help="Port to serve on (default: 8080)")
    p_up.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_up.add_argument("--name", default=None, help="Override workspace project name")
    p_up.add_argument("--db", default=None, help="Override SQLite DB path (default: ~/.evariste/local/tenants.db)")
    p_up.add_argument("--no-open", action="store_true", help="Do not auto-open the browser")
    p_up.add_argument("--no-wire", action="store_true", help="Skip writing .cursor / CLAUDE.md files")
    p_up.add_argument("--no-watch", action="store_true", help="Disable background file-change auto-rescan")
    p_up.set_defaults(func=cmd_up)

    p_add_repo = sub.add_parser(
        "add",
        help="Add a local repository directory to the current workspace (.evariste/repos.json).",
    )
    p_add_repo.add_argument("path", help="Path to the local repository directory on disk")
    p_add_repo.add_argument("--name", default=None, help="Optional display name for the repo")
    p_add_repo.add_argument("--workspace", default=".", help="Workspace root directory (default: .)")
    p_add_repo.set_defaults(func=cmd_add_repo)
