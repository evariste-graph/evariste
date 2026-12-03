"""Developer commands: ``audit``, ``view``, ``openapi``, ``ask``, ``mcp``."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def add_audit(sp: argparse._SubParsersAction) -> None:
    """``evariste audit FILE``  — one-shot single-file analyser.

    Output triple: a textual verdict to stdout, a markdown report and
    a graph SVG/PNG/DOT next to the file (or under ``--out DIR``), and
    optionally the live dashboard with ``--serve``.

    Designed for the workflow "someone hands you a script, you want
    a credible review in 30 seconds".  Re-uses
    :mod:`evariste.analysis.audit` so a future MCP tool / dashboard panel can
    call the same code path without going through argparse.
    """
    p = sp.add_parser(
        "audit",
        help="One-shot analyse + visualise a single source file.",
        description=(
            "Build the Évariste call graph for FILE, run the full "
            "code-smell scan (mutable globals, lazy caches, magic "
            "defaults, chained pandas indexing, missing error "
            "handling, import-time I/O, …), and write a markdown "
            "report + graph artifacts (SVG + PNG + DOT) next to the "
            "file (or under --out)."
        ),
    )
    p.add_argument("file", help="Source file to audit (.py / .js / .ts / .java).")
    p.add_argument("--out", default=None,
                   help=("Output directory for the markdown report and "
                         "graph artifacts. Defaults to the file's "
                         "parent directory."))
    p.add_argument("--no-graph", action="store_true",
                   help=("Skip the SVG/PNG render — useful in CI "
                         "where you only want the textual verdict."))
    p.add_argument("--no-markdown", action="store_true",
                   help="Skip writing the .md report file.")
    p.add_argument("--json", action="store_true",
                   help=("Emit the audit report as JSON on stdout "
                         "(suppresses the human-readable text)."))
    p.set_defaults(func=_cmd_audit)


def add_view(sp: argparse._SubParsersAction) -> None:
    """Register ``evariste view PATH`` — upload, then open the dashboard."""
    p = sp.add_parser(
        "view",
        help="Scan a file/dir, upload to your tenant, open the dashboard.",
        description=(
            "Scan PATH locally, upload the graph to your configured "
            "Évariste gateway using the API key from `evariste login`, "
            "and open the dashboard in your browser."
        ),
    )
    p.add_argument("path", help="Python file or directory to visualize.")
    p.add_argument("--no-browser", action="store_true",
                   help="Print the URL instead of opening a browser tab.")
    p.add_argument(
        "--server",
        help=("Override the gateway (defaults to the URL saved by "
              "`evariste login`).  Useful for pointing at a self-hosted "
              "gateway during development."),
    )
    p.set_defaults(func=_cmd_view)


def add_openapi(sp: argparse._SubParsersAction) -> None:
    """Register ``evariste openapi`` — emit the API's own OpenAPI 3.1 spec.

    Thin wrapper over :mod:`evariste.api.openapi_export`. Lets any
    frontend regenerate its typed client every time the API
    changes. The default output is pretty-printed JSON suitable for
    checking into git next to the source of truth.
    """
    p = sp.add_parser(
        "openapi",
        help="Emit Évariste's own OpenAPI 3.1 schema for frontend consumption.",
        description=(
            "Build Évariste's FastAPI app in-process and dump the spec "
            "``app.openapi()`` produces. Perfect for feeding into "
            "``openapi-ts`` / ``orval`` / ``openapi-fetch`` on a "
            "frontend to generate a typed client. No server boot, no "
            "network, deterministic byte-stable output.\n\n"
            "Examples:\n"
            "  evariste openapi > openapi.json\n"
            "  evariste openapi --out openapi.json\n"
            "  evariste openapi --scope all --out docs/openapi-full.json\n"
            "  evariste openapi --compact | jq '.paths | keys'"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--out", "-o",
        help=("Write to this path (parents created). Omit for stdout. "
              "Pretty-prints with sort_keys so re-emissions diff cleanly."),
    )
    p.add_argument(
        "--scope",
        choices=("frontend", "agent", "all"),
        default="frontend",
        help=("Which router subset to include. ``frontend`` (default) = "
              "/user/* + /v1/agent/* — what a web/mobile frontend calls. "
              "``agent`` = /v1/scan + /v1/events — upload-side only. "
              "``all`` = every router the production gateway mounts."),
    )
    p.add_argument(
        "--compact", action="store_true",
        help=("Single-line JSON (no indentation). Smaller output; "
              "useful in CI pipelines or ``curl | jq`` chains."),
    )
    p.set_defaults(func=_cmd_openapi)


def add_ask(sp: argparse._SubParsersAction) -> None:
    """Register ``evariste ask QUESTION`` — the natural-language CLI.

    Thin wrapper over :mod:`evariste.agent.chat`. Lets a developer stand in
    their repo and ask free-form questions — no Cursor / Claude Desktop
    required. BYOK: user sets ``ANTHROPIC_API_KEY``; we never ship one.
    """
    p = sp.add_parser(
        "ask",
        help="Ask Évariste a free-form question about this repo.",
        description=(
            "Scan the current directory (or ``--repos name:path`` for "
            "multi-repo), spin up a short Claude agent loop with the full "
            "Évariste tool catalog in-process, and print the final "
            "answer. Costs are typically $0.01–0.10 per question — set "
            "ANTHROPIC_API_KEY before running (BYOK — Évariste never "
            "ships an LLM key).\n\n"
            "Examples:\n"
            "  evariste ask \"which endpoints log nothing on failure?\"\n"
            "  evariste ask --repos web:./web api:./api \\\n"
            "      \"what does web import from api?\""
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ``nargs="+"`` so ``evariste ask what are the hubs`` works without
    # quotes. We ``join(" ")`` back at dispatch time. Users who want to
    # preserve exact spacing can still quote.
    p.add_argument(
        "question",
        nargs="+",
        help="The question (quotes optional for a multi-word sentence).",
    )
    p.add_argument(
        "--repos",
        action="append",
        default=None,
        metavar="NAME:PATH",
        help=("Multi-repo mode. Repeat flag per repo, e.g. "
              "``--repos web:./web --repos api:./api``. Omit to scan "
              "the current directory as a single unnamed repo."),
    )
    p.add_argument(
        "--path",
        default=None,
        help="Single-repo path (shortcut for one ``--repos`` entry without a name).",
    )
    p.add_argument(
        "--model",
        default=None,
        help=("Anthropic model id. Defaults to ``claude-sonnet-4-5`` "
              "(or the ``EV_CHAT_MODEL`` env var)."),
    )
    p.add_argument(
        "--max-steps", type=int, default=None,
        help="Hard cap on agent turns before giving up (default 15).",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true",
        help="Echo each tool call to stderr as the agent runs.",
    )
    p.add_argument(
        "--json", action="store_true",
        help=("Emit the full ChatResult as JSON on stdout instead of a "
              "plain-text answer. Useful for pipes / scripting."),
    )
    p.set_defaults(func=_cmd_ask)


def add_mcp(sp: argparse._SubParsersAction) -> None:
    p = sp.add_parser(
        "mcp",
        help="Serve the graph as MCP tools on stdio (for Cursor/Claude).",
        description=(
            "Speak the Model Context Protocol on stdio so coding agents can "
            "query Évariste's graph and runtime trace directly. Configure "
            "your MCP client to launch this command; see README for example "
            "snippets."
        ),
    )
    p.add_argument(
        "--path",
        help=("Directory or file to scan. Omit if --server is set; then "
              "the graph is fetched from the running server instead."),
    )
    p.add_argument(
        "--server",
        help=("URL of a running Évariste server — e.g. "
              "'http://localhost:7878' (standalone) or "
              "'http://host:8000/__evariste__' (FastAPI attach()). "
              "When set, runtime tools (list_runs, hot_paths, ...) "
              "return live data."),
    )
    p.add_argument(
        "--auth-token",
        help="Bearer token for the remote server (matches attach(auth_token=...)).",
    )
    p.add_argument(
        "--connect",
        metavar="WS_URL",
        help=("Bridge stdio MCP to a remote Évariste server over "
              "WebSocket — e.g. 'ws://team-host:8000/__evariste__/mcp/ws'. "
              "When set, --path/--server are ignored: this command "
              "becomes a thin client that forwards every JSON-RPC frame "
              "to the remote, so one long-lived server can back many "
              "concurrent editor sessions."),
    )
    p.set_defaults(func=_cmd_mcp)


def _cmd_audit(args: argparse.Namespace) -> int:
    """Implementation of :command:`evariste audit FILE`.

    Three deliverables, every run:

    1. Console verdict (or JSON payload with ``--json``).
    2. ``<file>_audit.md`` next to the file (suppressed by
       ``--no-markdown``).
    3. ``<file>_graph.{svg,png,dot}`` next to the file (suppressed by
       ``--no-graph``; degrades to DOT-only when matplotlib /
       networkx aren't installed).

    With ``--serve`` we also stand up the live dashboard at the same
    host/port pair the ``view`` command uses, so the user can flip
    between the static SVG (for the receipt) and the interactive
    graph (for exploration).
    """
    from evariste.analysis import audit as _audit
    target = Path(args.file).resolve()
    if not target.exists():
        print(f"evariste: no such file: {target}", file=sys.stderr)
        return 2
    if not target.is_file():
        print(f"evariste: --audit takes a single file; got a directory: {target}",
              file=sys.stderr)
        return 2

    out_dir = Path(args.out).resolve() if args.out else target.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    report = _audit.audit_file(target)

    if args.json:
        import json as _json
        print(_json.dumps(report.to_dict(), indent=2))
    else:
        print(_audit.render_text(report))

    if not args.no_markdown:
        md_path = out_dir / f"{target.stem}_audit.md"
        md_path.write_text(_audit.render_markdown(report), encoding="utf-8")
        if not args.json:
            print(f"\nevariste: markdown report → {md_path}")

    if not args.no_graph:
        artifacts = _audit.render_graph(target, out_dir)
        if not args.json:
            for ext, p in sorted(artifacts.items()):
                print(f"evariste: graph ({ext.upper()})    → {p}")
            if "svg" not in artifacts:
                print("evariste: install networkx + matplotlib for SVG/PNG output "
                      "(``pip install networkx matplotlib``).")

    return 0


def _cmd_view(args: argparse.Namespace) -> int:
    """Upload PATH's graph to the configured gateway, then open ``/app``.

    Uses ``scan_and_upload`` (the MCP shim's upload path). ``--server``
    overrides the stored gateway URL for a self-hosted gateway.
    """
    target = Path(args.path).resolve()
    if not target.exists():
        print(f"evariste: no such path: {target}", file=sys.stderr)
        return 2

    try:
        import httpx  # noqa: F401 — probed early for a clean error.
    except ImportError:
        print(
            "evariste view: upload needs the 'httpx' package — "
            "install with `pip install evariste-core[agent]` (or "
            "add httpx to your project).",
            file=sys.stderr,
        )
        return 2

    from evariste.agent.local import scan_and_upload
    from evariste.core.config import load as _load_cfg
    from evariste.core.config import ws_url_to_http_base

    cfg = _load_cfg()
    if not cfg.api_key:
        print(
            "evariste view: no API key saved. Run `evariste login "
            "--key sk_live_…` first (we never ship a key).",
            file=sys.stderr,
        )
        return 2

    ws_url = args.server or cfg.server_url
    if not ws_url:
        print("evariste view: no gateway URL (--server or `evariste login --server`).",
              file=sys.stderr)
        return 2

    repo_path = str(target if target.is_dir() else target.parent)
    try:
        version = scan_and_upload(
            repo_path=repo_path, ws_url=ws_url, api_key=cfg.api_key,
        )
    except Exception as e:
        print(f"evariste view: upload failed — {e}", file=sys.stderr)
        return 1

    url = ws_url_to_http_base(ws_url) + "/app"
    print(f"evariste: snapshot {version[:12]}… uploaded")
    print(f"evariste: dashboard  {url}")
    if not args.no_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    return 0


def _cmd_openapi(args: argparse.Namespace) -> int:
    """Implementation of :command:`evariste openapi`.

    Flow:
    1. Call :func:`evariste.api.openapi_export.emit_openapi_spec` with the
       chosen scope (default ``frontend``).
    2. If ``--out`` was given, write the file (pretty by default,
       compact with ``--compact``). Otherwise print to stdout.
    3. Return 0 on success, 2 if a module is missing (likely FastAPI
       extras not installed), 1 for any other failure.

    Keeping the dispatcher a thin wrapper means the whole thing is
    reusable from tests and from future `evariste openapi` variants
    (per-scope diff, publish-to-s3, etc.) without duplicating argparse
    plumbing.
    """
    try:
        from evariste.api.openapi_export import emit_openapi_spec, write_openapi_file
    except ImportError as e:
        print(
            f"evariste openapi: missing dependency — {e}. Install the "
            "server extras: ``pip install 'evariste-core[server]'``.",
            file=sys.stderr,
        )
        return 2

    try:
        if args.out:
            written = write_openapi_file(
                args.out, scope=args.scope, pretty=not args.compact,
            )
            print(
                f"evariste openapi: wrote {written} bytes to {args.out} "
                f"(scope={args.scope})",
                file=sys.stderr,
            )
            return 0
        spec = emit_openapi_spec(scope=args.scope)
        if args.compact:
            print(json.dumps(spec, separators=(",", ":"), sort_keys=True))
        else:
            print(json.dumps(spec, indent=2, sort_keys=True))
        return 0
    except Exception as e:
        print(f"evariste openapi: {type(e).__name__}: {e}", file=sys.stderr)
        return 1


def _cmd_ask(args: argparse.Namespace) -> int:
    """Implementation of :command:`evariste ask QUESTION`.

    Flow:

    1. Validate repo paths (``--repos`` repeated, or ``--path``, or
       default to CWD). Reject early with a clean message.
    2. Build a :class:`evariste.agent.chat.ChatConfig` from CLI flags.
    3. Call :func:`evariste.agent.chat.ask`. BYOK key resolution + Anthropic
       SDK availability both raise :class:`ChatConfigError` with a
       helpful message if missing — we catch, print, exit 2.
    4. Print the answer. ``--json`` emits the full ChatResult dataclass
       for scripts; default is plain text with a one-line footer.
    """
    from evariste.agent.chat import ChatConfig, ChatConfigError, parse_repo_spec
    from evariste.agent.chat import ask as _chat_ask

    question = " ".join(args.question).strip()
    if not question:
        print("evariste ask: empty question", file=sys.stderr)
        return 2

    # Build the (name, path) list. Resolution rules, in order:
    #  --repos repeated (multi-repo, each gets a name prefix)
    #  --path (single-repo, no name)
    #  default = CWD (single-repo, no name)
    repo_specs = []
    if args.repos:
        try:
            repo_specs = [parse_repo_spec(r) for r in args.repos]
        except ChatConfigError as e:
            print(f"evariste ask: {e}", file=sys.stderr)
            return 2
    elif args.path:
        repo_specs = [(None, args.path)]
    else:
        repo_specs = [(None, ".")]

    # Resolve to absolute paths so error messages are unambiguous. We
    # DO NOT ``.resolve(strict=True)`` because that follows symlinks and
    # some monorepos deliberately use symlinks; existence check is
    # enough.
    resolved: List[Tuple[Optional[str], str]] = []
    for name, raw_path in repo_specs:
        p = Path(raw_path).resolve()
        if not p.exists():
            print(f"evariste ask: no such path: {p}", file=sys.stderr)
            return 2
        resolved.append((name, str(p)))

    cfg_kwargs: Dict[str, Any] = {"verbose": bool(args.verbose)}
    if args.model:
        cfg_kwargs["model"] = args.model
    if args.max_steps is not None:
        if args.max_steps < 1:
            print("evariste ask: --max-steps must be >= 1", file=sys.stderr)
            return 2
        cfg_kwargs["max_steps"] = args.max_steps
    cfg = ChatConfig(**cfg_kwargs)

    try:
        result = _chat_ask(question, repos=resolved, config=cfg)
    except ChatConfigError as e:
        # BYOK-missing / anthropic SDK missing / empty path: the
        # exception carries a user-facing message, no traceback.
        print(f"evariste ask: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nevariste ask: interrupted", file=sys.stderr)
        return 130

    if args.json:
        # Dump the full result dataclass. ``default=str`` catches any
        # exotic field types (there shouldn't be any today, but it
        # future-proofs us).
        from dataclasses import asdict
        print(json.dumps(asdict(result), indent=2, default=str))
        return 0 if result.error is None else 1

    # Plain-text answer. One-line diagnostic footer to stderr so the
    # answer on stdout stays clean for `evariste ask ... | tee ans.txt`.
    print(result.answer or "(no answer)")
    print(
        f"\n[evariste] {result.steps} steps · "
        f"{result.tool_calls} tool calls · "
        f"{result.input_tokens}+{result.output_tokens} tokens · "
        f"{result.wall_ms:.0f} ms",
        file=sys.stderr,
    )
    if result.error:
        print(f"[evariste] error: {result.error}", file=sys.stderr)
        return 1
    return 0


def _cmd_mcp(args: argparse.Namespace) -> int:
    # Imported lazily so other subcommands don't pay the ~2 ms of
    # touching ``mcp`` + its websockets dep.
    from evariste.mcp.transports.bridge import bridge_stdio_ws
    from evariste.mcp.transports.stdio import serve_stdio

    # --connect short-circuits everything: this process becomes a
    # stdio↔WebSocket bridge to a remote server, no local scan or
    # in-process graph involved. We check it first so a misconfigured
    # --path doesn't reject before the bridge gets a chance to run.
    if args.connect:
        try:
            return bridge_stdio_ws(args.connect, auth_token=args.auth_token)
        except KeyboardInterrupt:
            return 0

    # We validate --path here (not inside serve_stdio) so the user gets
    # a clean error before the stdio loop begins and the client starts
    # expecting JSON-RPC frames.
    path: Optional[str] = None
    if args.path:
        resolved = Path(args.path).resolve()
        if not resolved.exists():
            print(f"evariste: no such path: {resolved}", file=sys.stderr)
            return 2
        path = str(resolved)

    if not path and not args.server:
        print(
            "evariste mcp: need --path PATH, --server URL, or "
            "--connect WS_URL (see --help).",
            file=sys.stderr,
        )
        return 2

    try:
        serve_stdio(path=path, server=args.server, auth_token=args.auth_token)
    except KeyboardInterrupt:
        pass
    return 0


def add_verify_watermark(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "verify-watermark",
        help="Inspect a trace, HTTP header, or revision token for the Évariste Galois watermark.",
    )
    p.add_argument(
        "target",
        help="A revision token (e.g. '4a91c02e'), header, or full multi-line agent trace string.",
    )
    p.add_argument(
        "--context",
        default=None,
        help="Optional context string (e.g. 'GET:/v1/health:200' or 'query|score|steps') for exact HMAC proof.",
    )
    p.set_defaults(func=_cmd_verify_watermark)


def _cmd_verify_watermark(args: argparse.Namespace) -> int:
    from evariste.core.watermark import verify_watermark

    report = verify_watermark(args.target, context=args.context)
    print(json.dumps(report, indent=2))
    return 0 if report["matched"] else 1


def register(sub: argparse._SubParsersAction) -> None:
    for add in (add_audit, add_view, add_mcp, add_ask, add_openapi, add_verify_watermark):
        add(sub)
