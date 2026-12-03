"""``login``, ``status``, ``link``, ``unlink``, ``bootstrap``: credentials and project linking."""

from __future__ import annotations

import argparse
import sys

from evariste.cli.commands.install import cmd_add_to_workspace


def cmd_bootstrap(args: argparse.Namespace) -> int:
    """``pip install …`` path to the same state as ``curl install.sh``."""
    from urllib.parse import urlparse

    gateway = (args.gateway or "").strip().rstrip("/")
    parsed = urlparse(gateway if "://" in gateway else f"https://{gateway}")
    if not parsed.scheme or not parsed.netloc:
        print(
            "evariste bootstrap: --gateway must be a full URL "
            "(e.g. https://app.evariste.co).",
            file=sys.stderr,
        )
        return 2

    scheme = "wss" if parsed.scheme == "https" else "ws"
    ws_url = f"{scheme}://{parsed.netloc}/v1/mcp/ws"

    from evariste.core import config as cfg_mod

    cfg = cfg_mod.load()
    if args.key:
        cfg.api_key = args.key.strip()
    else:
        import getpass
        try:
            cfg.api_key = getpass.getpass("API key: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nevariste: aborted.", file=sys.stderr)
            return 1

    if not cfg.api_key:
        print(
            "evariste bootstrap: an API key is required. Bring your own — "
            "Évariste never ships one.",
            file=sys.stderr,
        )
        return 2

    cfg.server_url = ws_url
    path = cfg_mod.save(cfg)
    print(f"saved {path}")
    print(cfg_mod.status_summary(cfg, path))
    print(
        "Runtime streaming: run your app with\n"
        "  evariste run -- uvicorn your_app:app --reload\n"
        "or call  import evariste; evariste.attach_runtime()  early in "
        "the process.",
    )

    if args.skip_workspace:
        return 0

    return cmd_add_to_workspace(
        argparse.Namespace(
            path=args.repo,
            name="evariste",
            command=None,
            replace=True,
        ),
    )


def cmd_login(args: argparse.Namespace) -> int:
    from evariste.core import config as cfg_mod

    cfg = cfg_mod.load()
    if args.key:
        cfg.api_key = args.key
    else:
        # ``getpass`` echoes nothing — appropriate for a long secret
        # the user is pasting from a dashboard. Falls back to plain
        # ``input()`` if stdin isn't a tty (e.g. piped-in from a
        # script, which is a perfectly valid CI use-case).
        import getpass
        try:
            cfg.api_key = getpass.getpass("API key: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nevariste: aborted.", file=sys.stderr)
            return 1

    if not cfg.api_key:
        print("evariste: an API key is required. Bring your own — "
              "Évariste never ships one.", file=sys.stderr)
        return 2

    if args.server:
        cfg.server_url = args.server

    path = cfg_mod.save(cfg)
    print(f"saved {path}")
    print(cfg_mod.status_summary(cfg, path))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    from evariste.core import config as cfg_mod
    from evariste.runtime.live_link import read_link
    print(cfg_mod.status_summary())
    link = read_link(".")
    if link:
        print(f"  link   : {link['repo']} → project {link.get('project_name') or link['project_id']}")
    return 0


def cmd_link(args: argparse.Namespace) -> int:
    from evariste.core.config import require_login
    from evariste.runtime.live_link import (
        git_user,
        list_projects,
        pick_project,
        pick_repo,
        remote_full_name,
        write_link,
    )

    cfg = require_login()
    try:
        projects = list_projects(cfg.server_url, cfg.api_key or "")
    except Exception as e:
        print(f"evariste: could not list projects: {e}", file=sys.stderr)
        return 3
    if not args.project:
        if not projects:
            print("No projects on this account yet. Create one on the "
                  "dashboard and attach this repo, then run `evariste link <name>`.")
        for p in projects:
            print(f"  {p['id']}  {p['name']}  ({', '.join(p['repos']) or 'no repos'})")
        return 0
    project = pick_project(projects, args.project)
    if project is None:
        print(f"evariste: no single project matches {args.project!r}. "
              f"Run `evariste link` to list them.", file=sys.stderr)
        return 2
    remote = args.repo or remote_full_name(args.path)
    repo = args.repo or pick_repo(project, remote)
    if repo is None:
        print(f"evariste: {remote or 'this folder'} is not attached to "
              f"{project['name']} ({', '.join(project['repos']) or 'no repos'}). "
              f"Attach it on the dashboard, or pass --repo owner/name.",
              file=sys.stderr)
        return 2
    path = write_link(args.path, {
        "project_id": project["id"], "project_name": project["name"],
        "repo": repo, "who": git_user(args.path),
    })
    print(f"linked {repo} → {project['name']} ({path})")
    print("Restart the evariste MCP server in your editor; each scan now "
          "updates the project's map.")
    return 0


def cmd_unlink(args: argparse.Namespace) -> int:
    from evariste.runtime.live_link import remove_link
    print("unlinked" if remove_link(args.path) else "this folder was not linked")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    # ----- login -----
    p_login = sub.add_parser(
        "login",
        help="Save your API key + server URL for the MCP shim.",
        description=(
            "Bring your own API key (Évariste never ships one) and save "
            "it to ~/.evariste/config.json with mode 0600. The MCP shim "
            "(`evariste-mcp`) reads this on every spawn so you never "
            "have to put a key in mcp.json. Re-run any time to rotate."
        ),
    )
    p_login.add_argument(
        "--key",
        help=("Your API key (sk_live_… or sk_test_…). Required — "
              "Évariste does not include one. If omitted, the "
              "command prompts on stdin so the secret never lands "
              "in your shell history."),
    )
    p_login.add_argument(
        "--server",
        help=("Gateway WebSocket URL. Defaults to production "
              "(wss://app.evariste.co/v1/mcp/ws). Override for "
              "self-hosted dev (ws://127.0.0.1:8080/v1/mcp/ws)."),
    )
    p_login.set_defaults(func=cmd_login)

    # ----- status -----
    p = sub.add_parser(
        "status",
        help="Show the current configuration (key is masked).",
    )
    p.set_defaults(func=cmd_status)

    # ----- link / unlink -----
    p_link = sub.add_parser(
        "link",
        help="Mirror this checkout into a dashboard project, live.",
        description=(
            "Ties the current repo to a project on the dashboard. The MCP "
            "shim then merges each new scan into that project's graph and "
            "lights the map while your agent reads code. Without an "
            "argument, lists your projects."),
    )
    p_link.add_argument("project", nargs="?", help="Project name or id.")
    p_link.add_argument("--repo", help="owner/name, when the git remote doesn't match.")
    p_link.add_argument("--path", default=".", help="Repo folder (default: here).")
    p_link.set_defaults(func=cmd_link)

    p_unlink = sub.add_parser("unlink", help="Stop mirroring this checkout.")
    p_unlink.add_argument("--path", default=".")
    p_unlink.set_defaults(func=cmd_unlink)

    p_boot = sub.add_parser(
        "bootstrap",
        help="Save API key + write .cursor/mcp.json (pip-install path).",
        description=(
            "Same end state as ``curl …/install.sh | sh`` for users who "
            "already ``pip install``'d the wheel. Derives the WebSocket "
            "URL from --gateway, saves ~/.evariste/config.json, then "
            "runs add-to-workspace on REPO (default: current directory)."),
    )
    p_boot.add_argument(
        "--key",
        help="API key. If omitted, prompts securely.",
    )
    p_boot.add_argument(
        "--gateway",
        default="https://app.evariste.co",
        help="Gateway HTTPS origin (default: https://app.evariste.co).",
    )
    p_boot.add_argument(
        "repo",
        nargs="?",
        default=".",
        help="Directory that receives .cursor/mcp.json. Default: .",
    )
    p_boot.add_argument(
        "--skip-workspace",
        action="store_true",
        help="Only write config — skip .cursor/mcp.json.",
    )
    p_boot.set_defaults(func=cmd_bootstrap)
