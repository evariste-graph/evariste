"""Background runtime probe when the MCP agent connects.

Starting ``evariste-mcp`` already uploads the static graph; this module
optionally runs a **short, subprocess-isolated** traced command so
``timeline`` / ``currents`` / ``pulse`` have real data without the user
manually running ``evariste run``.

* **Opt-out:** set ``EVARISTE_AUTO_TRACE=0`` (or ``false`` / ``no``).
* **Custom command:** ``EVARISTE_AUTO_TRACE_CMD="pytest -q -k smoke"``
  (split with ``shlex``; run under ``evariste run -- …`` from ``repo``).

The default probe is ``pytest --collect-only``: it imports test modules
(so you get meaningful call edges) without executing test bodies. It
only runs when the tree looks like a pytest project.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path

from evariste.core.config import ws_url_to_http_base as _ws_url_to_http_base


def _truthy_auto_trace() -> bool:
    v = (os.environ.get("EVARISTE_AUTO_TRACE", "1") or "1").strip().lower()
    return v not in ("0", "false", "no", "off")


def _repo_may_run_pytest(repo: Path) -> bool:
    if (repo / "pytest.ini").is_file():
        return True
    if (repo / "pyproject.toml").is_file():
        txt = repo.joinpath("pyproject.toml").read_text(
            encoding="utf-8", errors="ignore")
        if "[tool.pytest" in txt:
            return True
    tests = repo / "tests"
    if tests.is_dir() and any(tests.glob("test_*.py")):
        return True
    if any(repo.glob("test_*.py")):
        return True
    return False


def _run_traced(repo: str, env: dict[str, str]) -> None:
    """Blocking: one ``evariste run`` child process."""
    timeout = float(os.environ.get("EVARISTE_AUTO_TRACE_TIMEOUT", "120"))
    raw_cmd = (os.environ.get("EVARISTE_AUTO_TRACE_CMD") or "").strip()
    if raw_cmd:
        child_argv = shlex.split(raw_cmd)
    else:
        if not _repo_may_run_pytest(Path(repo)):
            print(
                "evariste: auto-trace skipped (no pytest layout). "
                "Set EVARISTE_AUTO_TRACE_CMD to run a custom command, "
                "or EVARISTE_AUTO_TRACE=0 to silence this.",
                file=sys.stderr,
            )
            return
        child_argv = [sys.executable, "-m", "pytest", "--collect-only", "-q"]

    # Run `evariste run -- <child>` without requiring `evariste` on PATH.
    code = (
        "import sys\n"
        "from evariste.cli.main import tool_main\n"
        "sys.exit(tool_main(['run', '--'] + sys.argv[1:]))\n"
    )
    cmd = [sys.executable, "-c", code, *child_argv]
    try:
        subprocess.run(
            cmd,
            cwd=repo,
            env=env,
            timeout=timeout,
            capture_output=True,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(
            f"evariste: auto-trace timed out after {timeout:g}s "
            f"(EVARISTE_AUTO_TRACE_TIMEOUT).",
            file=sys.stderr,
        )
    except Exception as e:  # pragma: no cover — defensive
        print(f"evariste: auto-trace failed: {e!r}", file=sys.stderr)


def maybe_start_background_probe(
    *,
    repo_path: str,
    ws_url: str,
    api_key: str,
) -> None:
    """Spawn a daemon thread that runs :func:`_run_traced` once, if enabled."""
    if not _truthy_auto_trace():
        return
    if not repo_path or not ws_url or not api_key:
        return

    http = _ws_url_to_http_base(ws_url)
    env = os.environ.copy()
    env["EVARISTE_SERVER_URL"] = http
    env["EVARISTE_API_KEY"] = api_key
    env.pop("EVARISTE_RUNTIME_DISABLED", None)

    t = threading.Thread(
        target=_run_traced,
        args=(repo_path, env),
        name="evariste-auto-trace",
        daemon=True,
    )
    t.start()
