"""``evariste run``: wrap a command with the runtime tracer attached."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def cmd_run(args: argparse.Namespace) -> int:
    """Run a child command with ``evariste.attach_runtime()`` pre-installed."""
    import shutil
    import subprocess
    import tempfile

    # The subparser uses ``argparse.REMAINDER`` so ``args.command`` is everything after the subcommand.
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("evariste run: missing command. Try: evariste run -- python -m my_app",
              file=sys.stderr)
        return 2

    # Resolve the binary so we know whether we're wrapping Python.
    resolved = shutil.which(cmd[0]) or cmd[0]

    bootstrap_dir = Path(tempfile.mkdtemp(prefix="evariste-run-"))
    site_path = bootstrap_dir / "sitecustomize.py"
    # Keep the bootstrap minimal: any failure must NOT prevent the child from starting.
    site_path.write_text(
        "import os, sys\n"
        "if os.environ.get('EVARISTE_RUNTIME_DISABLED') != '1':\n"
        "    try:\n"
        "        import evariste\n"
        "        evariste.attach_runtime()\n"
        "    except Exception as _e:\n"
        "        print(f'[evariste] attach_runtime failed: {_e!r}', file=sys.stderr)\n"
    )

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{bootstrap_dir}{os.pathsep}{existing_pp}" if existing_pp
        else str(bootstrap_dir)
    )

    is_python = Path(resolved).name in {
        "python", "python3", "python3.10", "python3.11",
        "python3.12", "python3.13", "uvicorn", "gunicorn",
        "hypercorn", "fastapi",
    } or "python" in Path(resolved).name
    if not is_python:
        # Best-effort heads-up.
        print(
            f"evariste run: '{resolved}' may not be a Python "
            "process; runtime tracing only works for Python.",
            file=sys.stderr,
        )

    try:
        proc = subprocess.run([resolved, *cmd[1:]], env=env)
        return proc.returncode
    except FileNotFoundError:
        print(f"evariste run: command not found: {cmd[0]}", file=sys.stderr)
        return 127
    finally:
        # Clean up — bootstrap dir lives only as long as the child.
        try:
            shutil.rmtree(bootstrap_dir, ignore_errors=True)
        except Exception:                                            # pragma: no cover
            pass


def register(sub: argparse._SubParsersAction) -> None:
    p_run = sub.add_parser(
        "run",
        help="Wrap a command so traced events stream to your Évariste account.",
        description=(
            "Run a command with the runtime tracer auto-attached. "
            "Equivalent to importing `evariste` and calling "
            "`evariste.attach_runtime()` on process start, but without "
            "requiring the customer to touch their source code. "
            "The wrapped process inherits your saved API key + server URL "
            "from `~/.evariste/config.json` (or the EVARISTE_* env vars). "
            "Anything decorated with @evariste.trace flows to the gateway "
            "in real time."
        ),
    )
    # ``argparse.REMAINDER`` is the cleanest way to forward all post-`--` args to the child process.
    p_run.add_argument(
        "command", nargs=argparse.REMAINDER,
        help="Command + args, e.g. `evariste run -- python -m my_app`.",
    )
    p_run.set_defaults(func=cmd_run)
