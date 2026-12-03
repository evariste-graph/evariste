"""Per-project language SDK versions — detect, pick, install under ``tools_dir``.

Same shape for every language: options list, detected version from the
checkout, chosen (manual or detected) version, whether that build is on disk.
Installs are versioned (``/data/tools/dotnet/8.0``, ``…/node/22``, …) so two
projects can use different majors on one machine.
"""
from __future__ import annotations

import json
import logging
import os
import platform
import re
import shlex
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# Uniform catalogue — picker UI + ensure() share this.
LANGUAGES: Dict[str, Dict[str, Any]] = {
    "dotnet": {
        "label": ".NET",
        "options": ["6.0", "7.0", "8.0", "9.0"],
        "default": "8.0",
    },
    "node": {
        "label": "Node.js",
        "options": ["18", "20", "22"],
        "default": "22",
    },
    "python": {
        "label": "Python",
        "options": ["3.11", "3.12", "3.13"],
        "default": "3.12",
    },
    "flutter": {
        "label": "Flutter",
        "options": ["stable", "beta"],
        "default": "stable",
    },
}

_TFM = re.compile(r"net(\d+)\.(\d+)", re.I)
_NODE_MAJOR = re.compile(r"(?:^|[^\d])(\d{2})(?:\.|$)")
_PY_VER = re.compile(r"^(?:python-)?(\d+\.\d+)")


def tools_root() -> Path:
    from evariste.services.preview import tools_dir
    return tools_dir()


def sdk_dir(language: str, version: str) -> Path:
    return tools_root() / language / version


def installed(language: str, version: str) -> bool:
    root = sdk_dir(language, version)
    if language == "dotnet":
        return (root / "dotnet").is_file()
    if language == "node":
        return (root / "bin" / "node").is_file()
    if language == "python":
        return (root / "bin" / "python3").is_file() or (root / "bin" / "python").is_file()
    if language == "flutter":
        return (root / "bin" / "flutter").is_file()
    return False


def detect_in(roots: List[Path]) -> Dict[str, str]:
    """Best-effort version per language from checkout files. Missing → omitted."""
    found: Dict[str, str] = {}
    for root in roots:
        if not root.is_dir():
            continue
        if "dotnet" not in found:
            v = _detect_dotnet(root)
            if v:
                found["dotnet"] = v
        if "node" not in found:
            v = _detect_node(root)
            if v:
                found["node"] = v
        if "python" not in found:
            v = _detect_python(root)
            if v:
                found["python"] = v
        if "flutter" not in found:
            v = _detect_flutter(root)
            if v:
                found["flutter"] = v
    return found


def _detect_dotnet(root: Path) -> Optional[str]:
    gj = root / "global.json"
    if gj.is_file():
        try:
            data = json.loads(gj.read_text(encoding="utf-8"))
            ver = str((data.get("sdk") or {}).get("version") or "")
            m = re.match(r"(\d+)\.(\d+)", ver)
            if m:
                return f"{m.group(1)}.{m.group(2)}"
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    majors: List[Tuple[int, int]] = []
    for csproj in root.rglob("*.csproj"):
        if any(p in ("bin", "obj", "node_modules") for p in csproj.parts):
            continue
        try:
            text = csproj.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _TFM.finditer(text):
            majors.append((int(m.group(1)), int(m.group(2))))
    if not majors:
        return None
    major, minor = max(majors)
    channel = f"{major}.{minor}"
    opts = LANGUAGES["dotnet"]["options"]
    return channel if channel in opts else f"{major}.0" if f"{major}.0" in opts else opts[-1]


def _detect_node(root: Path) -> Optional[str]:
    for name in (".nvmrc", ".node-version"):
        p = root / name
        if p.is_file():
            m = _NODE_MAJOR.search(p.read_text(encoding="utf-8", errors="ignore").strip())
            if m and m.group(1) in LANGUAGES["node"]["options"]:
                return m.group(1)
    pkg = root / "package.json"
    if pkg.is_file():
        try:
            engines = (json.loads(pkg.read_text(encoding="utf-8")).get("engines") or {})
            raw = str(engines.get("node") or "")
            m = _NODE_MAJOR.search(raw)
            if m and m.group(1) in LANGUAGES["node"]["options"]:
                return m.group(1)
        except (OSError, json.JSONDecodeError, TypeError):
            pass
    return "22" if (root / "package.json").is_file() else None


def _detect_python(root: Path) -> Optional[str]:
    for name in (".python-version", ".python_version"):
        p = root / name
        if p.is_file():
            m = _PY_VER.match(p.read_text(encoding="utf-8", errors="ignore").strip())
            if m and m.group(1) in LANGUAGES["python"]["options"]:
                return m.group(1)
    rt = root / "runtime.txt"
    if rt.is_file():
        m = _PY_VER.search(rt.read_text(encoding="utf-8", errors="ignore"))
        if m and m.group(1) in LANGUAGES["python"]["options"]:
            return m.group(1)
    if (root / "pyproject.toml").is_file() or (root / "requirements.txt").is_file() \
            or (root / "manage.py").is_file():
        return LANGUAGES["python"]["default"]
    return None


def _detect_flutter(root: Path) -> Optional[str]:
    if (root / "pubspec.yaml").is_file():
        return "stable"
    return None


def chosen_versions(store: Any, tenant_id: str, project_id: str,
                    roots: Optional[List[Path]] = None) -> Dict[str, Dict[str, Any]]:
    """One row per language present in the project (or overridden)."""
    saved = store.runtimes.get(tenant_id, project_id)
    detected = detect_in(roots or [])
    rows: Dict[str, Dict[str, Any]] = {}
    # Same picker for every language — always list the catalogue.
    for lang, meta in LANGUAGES.items():
        manual = (saved.get(lang) or {}).get("version") if isinstance(saved.get(lang), dict) else None
        det = detected.get(lang)
        version = manual or det or meta["default"]
        if version not in meta["options"]:
            version = meta["default"]
        rows[lang] = {
            "language": lang,
            "label": meta["label"],
            "version": version,
            "detected": det,
            "source": "manual" if manual else ("detected" if det else "default"),
            "options": list(meta["options"]),
            "installed": installed(lang, version),
            "present": bool(det or manual),
        }
    return rows


def view_for(store: Any, tenant_id: str, project_id: str,
             roots: Optional[List[Path]] = None) -> Dict[str, Any]:
    rows = chosen_versions(store, tenant_id, project_id, roots)
    return {"runtimes": list(rows.values())}


def put_versions(store: Any, tenant_id: str, project_id: str,
                 versions: Dict[str, str]) -> Dict[str, Any]:
    """Persist manual picks. Empty string clears the override (back to detect)."""
    current = store.runtimes.get(tenant_id, project_id)
    next_map = dict(current)
    for lang, ver in versions.items():
        if lang not in LANGUAGES:
            continue
        ver = (ver or "").strip()
        if not ver:
            next_map.pop(lang, None)
            continue
        if ver not in LANGUAGES[lang]["options"]:
            raise ValueError(f"{lang}: {ver!r} is not a supported version")
        next_map[lang] = {"version": ver, "source": "manual"}
    store.runtimes.put(tenant_id, project_id, next_map)
    return next_map


def version_for(store: Any, tenant_id: str, project_id: str, language: str,
                roots: Optional[List[Path]] = None) -> str:
    rows = chosen_versions(store, tenant_id, project_id, roots)
    if language in rows:
        return rows[language]["version"]
    return LANGUAGES[language]["default"]


def ensure(language: str, version: str) -> Tuple[Path, Dict[str, str]]:
    """Install ``language@version`` if missing. Returns (sdk root, env extras)."""
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}")
    if version not in LANGUAGES[language]["options"]:
        raise ValueError(f"{language}: unsupported version {version!r}")
    root = sdk_dir(language, version)
    if not installed(language, version):
        root.mkdir(parents=True, exist_ok=True)
        if language == "dotnet":
            _install_dotnet(root, version)
        elif language == "node":
            _install_node(root, version)
        elif language == "python":
            _install_python(root, version)
        elif language == "flutter":
            _install_flutter(root, version)
    return root, _env_for(language, version, root)


def ensure_for_project(store: Any, tenant_id: str, project_id: str, language: str,
                       roots: Optional[List[Path]] = None) -> Tuple[Path, Dict[str, str]]:
    ver = version_for(store, tenant_id, project_id, language, roots)
    return ensure(language, ver)


def _env_for(language: str, version: str, root: Path) -> Dict[str, str]:
    path_parts: List[str] = []
    env: Dict[str, str] = {}
    if language == "dotnet":
        tools = tools_root() / "dotnet-tools" / version
        path_parts.extend([str(tools), str(root)])
        env["DOTNET_ROOT"] = str(root)
        env["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
        env["DOTNET_NOLOGO"] = "1"
    elif language == "node":
        path_parts.append(str(root / "bin"))
    elif language == "python":
        path_parts.append(str(root / "bin"))
    elif language == "flutter":
        path_parts.append(str(root / "bin"))
        env["FLUTTER_ROOT"] = str(root)
    if path_parts:
        env["PATH"] = ":".join(path_parts) + ":" + os.environ.get("PATH", "")
    return {k: v for k, v in env.items() if v}


def _install_dotnet(root: Path, channel: str) -> None:
    install = subprocess.run(
        ["bash", "-c",
         "curl -fsSL https://dot.net/v1/dotnet-install.sh | "
         f"bash -s -- --channel {shlex.quote(channel)} --install-dir {shlex.quote(str(root))}"],
        capture_output=True, text=True, timeout=600,
        env={**os.environ, "DOTNET_ROOT": str(root), "DOTNET_CLI_TELEMETRY_OPTOUT": "1"},
    )
    if install.returncode != 0 or not (root / "dotnet").is_file():
        raise RuntimeError(
            f"Could not install .NET {channel}: "
            + ((install.stderr or install.stdout or "")[-2000:])
        )
    tools = tools_root() / "dotnet-tools" / channel
    if not (tools / "dotnet-ef").is_file():
        tools.mkdir(parents=True, exist_ok=True)
        major = channel.split(".")[0]
        tool = subprocess.run(
            [str(root / "dotnet"), "tool", "install", "dotnet-ef",
             "--tool-path", str(tools), "--version", f"{major}.*"],
            capture_output=True, text=True, timeout=300,
            env={**os.environ, "DOTNET_ROOT": str(root), "PATH": f"{root}:{os.environ.get('PATH', '')}",
                 "DOTNET_CLI_TELEMETRY_OPTOUT": "1"},
        )
        if tool.returncode != 0 or not (tools / "dotnet-ef").is_file():
            raise RuntimeError(
                f"Could not install dotnet-ef for {channel}: "
                + ((tool.stderr or tool.stdout or "")[-2000:])
            )


def _install_node(root: Path, major: str) -> None:
    arch = "x64" if platform.machine() in ("x86_64", "amd64") else "arm64"
    # Pick newest patch on that major line from the dist index.
    root_q = shlex.quote(str(root))
    script = (
        f"set -eu; base=https://nodejs.org/dist; "
        f"curl -fsSL \"$base/index.json\" -o /tmp/node-index.json; "
        f"ver=$(python3 -c \"import json; "
        f"rels=json.load(open('/tmp/node-index.json')); "
        f"print(next(r['version'] for r in rels if r['version'].startswith('v{major}.')))\"); "
        f"tarball=node-$ver-linux-{arch}.tar.xz; "
        f"curl -fsSL \"$base/$ver/$tarball\" -o /tmp/$tarball; "
        f"mkdir -p {root_q}; "
        f"tar -xJf /tmp/$tarball -C {root_q} --strip-components=1; "
        f"rm -f /tmp/$tarball /tmp/node-index.json"
    )
    proc = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not (root / "bin" / "node").is_file():
        raise RuntimeError(
            f"Could not install Node {major}: " + ((proc.stderr or proc.stdout or "")[-2000:])
        )


def _install_python(root: Path, version: str) -> None:
    """Prefer the image's python when it matches; else fail clearly (no silent wrong major)."""
    system = subprocess.run(
        ["sh", "-c", f"command -v python{version} || command -v python3"],
        capture_output=True, text=True,
    )
    binary = (system.stdout or "").strip()
    if binary:
        got = subprocess.run([binary, "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
                             capture_output=True, text=True)
        if (got.stdout or "").strip() == version:
            root.mkdir(parents=True, exist_ok=True)
            bin_dir = root / "bin"
            bin_dir.mkdir(exist_ok=True)
            target = bin_dir / "python3"
            if target.exists() or target.is_symlink():
                target.unlink()
            target.symlink_to(binary)
            py = bin_dir / "python"
            if py.exists() or py.is_symlink():
                py.unlink()
            py.symlink_to(binary)
            return
    raise RuntimeError(
        f"Python {version} is not on this machine. "
        f"Pick a version that matches the server image, or ask for a portable install."
    )


def _install_flutter(root: Path, channel: str) -> None:
    from evariste.services.preview import _FLUTTER_REPO
    parent = root.parent
    parent.mkdir(parents=True, exist_ok=True)
    if root.exists():
        import shutil
        shutil.rmtree(root)
    proc = subprocess.run(
        ["git", "clone", "--depth", "1", "-b", channel, _FLUTTER_REPO, str(root)],
        capture_output=True, text=True, timeout=900,
    )
    if proc.returncode != 0 or not (root / "bin" / "flutter").is_file():
        raise RuntimeError(
            f"Could not install Flutter {channel}: "
            + ((proc.stderr or proc.stdout or "")[-2000:])
        )


def dotnet_ef_path(version: str) -> Path:
    return tools_root() / "dotnet-tools" / version / "dotnet-ef"


def merge_env(base: Dict[str, str], extra: Dict[str, str]) -> Dict[str, str]:
    """Merge SDK env into a process env; prepend PATH segments."""
    out = dict(base)
    for k, v in extra.items():
        if k == "PATH" and out.get("PATH"):
            # extra already includes os PATH; prefer extra's prefix only once
            out["PATH"] = v
        else:
            out[k] = v
    return out
