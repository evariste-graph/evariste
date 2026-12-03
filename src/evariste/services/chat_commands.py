"""Évariste's own actions asked for in the chat: push, push to main, start
or stop the preview. They run directly, like their buttons, with no model
call and no change map. Anything else is a turn for the model.

A message is a command only when every word is the action, a repo, or
filler ("please push the branch", "push admin-portal to main"), so a
request that mentions pushing ("why does the push fail") stays a turn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence

_MAX_CHARS = 120
_FILLER = {
    "please", "pls", "can", "could", "would", "you", "now", "just", "go", "ahead", "and",
    "the", "a", "my", "our", "this", "that", "it", "these", "those", "all", "every", "of",
    "branch", "branches", "changes", "change", "code", "work", "commits", "repo", "repos",
    "everything", "to", "on", "onto", "into", "in", "for", "git", "origin", "remote",
    "upstream", "github", "app", "apps", "thanks", "thank", "both", "also",
    "then", "them",
}
_COMMIT = {"commit", "save"}
_MAIN = {"main", "master", "default", "production", "prod"}
_PREVIEW = {"preview", "live"}
_RESTART = {"restart", "reload", "rerun", "relaunch"}
_START = {"start", "run", "launch", "open"} | _RESTART
_STOP = {"stop", "kill", "close", "shutdown"}
_FIX = {"fix", "reinfer", "relearn", "rediscover", "repair"}

_PUSH_INTENT_RE = re.compile(
    r"\b(?:"
    r"commit\s+and\s+push"
    r"|push\s+(?:all\s+|every\s+|the\s+|my\s+|our\s+|both\s+)?(?:branch(?:es)?|repo(?:s)?|changes|commits|everything|code|to\s+(?:main|master|prod(?:uction)?|default|origin))"
    r"|push\s+(?:onto|into)\s+(?:main|master|prod(?:uction)?|default)"
    r"|(?:and|then)\s+push\b"
    r")",
    re.IGNORECASE,
)
_PUSH_MAIN_RE = re.compile(
    r"\b(?:"
    r"(?:to|onto|into|and)\s+(?:the\s+)?(?:main|master|prod(?:uction)?|default)(?:\s+branch)?"
    r"|(?:main|master|prod(?:uction)?)\s+branch"
    r")\b",
    re.IGNORECASE,
)
_NEGATED_PUSH_RE = re.compile(
    r"\b(?:why\s+does|how\s+(?:do|to)|don'?t|do\s+not|never|without)\s+(?:commit\s+and\s+)?push"
    r"|\bpush\s+(?:button|notification|notifications)\b",
    re.IGNORECASE,
)


@dataclass
class Command:
    action: str  # "push" | "push_main" | "preview_start" | "preview_restart" | "preview_stop" | "preview_fix"
    repo: Optional[str] = None


def _short(name: str) -> str:
    return name.split("/")[-1].lower()


def parse(text: str, repos: Sequence[str]) -> Optional[Command]:
    """The command ``text`` asks for, or ``None`` when it is a turn."""
    if not text or len(text) > _MAX_CHARS or "\n" in text.strip():
        return None
    words = re.findall(r"[a-z0-9][a-z0-9._/-]*", text.lower())
    by_short = {_short(r): r for r in repos}
    by_short.update({r.lower(): r for r in repos})
    repo: Optional[str] = None
    rest: List[str] = []
    for w in words:
        if w in by_short:
            if repo and by_short[w] != repo:
                return None
            repo = by_short[w]
        elif w not in _FILLER:
            rest.append(w)
    if not rest:
        return None
    head, tail = rest[0], set(rest[1:])
    rest_set = set(rest)
    if "push" in rest_set and rest_set <= ({"push"} | _COMMIT | _MAIN):
        after_push = rest_set - {"push"} - _COMMIT
        if not after_push:
            return Command("push", repo)
        if after_push <= _MAIN:
            return Command("push_main", repo)
        return None
    if set(rest) <= _PREVIEW | _START and set(rest) & _PREVIEW and set(rest) & _START:
        return Command("preview_restart" if set(rest) & _RESTART else "preview_start")
    if set(rest) <= _PREVIEW | _STOP and set(rest) & _PREVIEW and set(rest) & _STOP:
        return Command("preview_stop")
    # "fix preview", "fix live", "reinfer preview" — re-read docs + LLM, then URL-test.
    if set(rest) <= _PREVIEW | _FIX and set(rest) & _PREVIEW and set(rest) & _FIX:
        return Command("preview_fix", repo)
    return None


def requested_push_command(text: str, repos: Sequence[str] = ()) -> Optional[Command]:
    """Detect when a multi-part chat turn also asks Évariste to commit & push
    (e.g. 'Commit and push all branches and main, and make sure production has
    all the test data'). Returns ``Command('push' | 'push_main')`` or ``None``."""
    if not text or _NEGATED_PUSH_RE.search(text):
        return None
    direct = parse(text, repos)
    if direct is not None and direct.action in ("push", "push_main"):
        return direct
    if not _PUSH_INTENT_RE.search(text):
        return None
    words = re.findall(r"[a-z0-9][a-z0-9._/-]*", text.lower())
    by_short = {_short(r): r for r in repos}
    by_short.update({r.lower(): r for r in repos})
    matched_repos = {by_short[w] for w in words if w in by_short}
    repo = next(iter(matched_repos)) if len(matched_repos) == 1 else None
    if _PUSH_MAIN_RE.search(text):
        return Command("push_main", repo)
    return Command("push", repo)


def run(cmd: Command, *, store: Any, tenant_id: str, user_id: Optional[str],
        project_id: str, access: Any, session: Any, graph: Any = None) -> str:
    """Do ``cmd`` and say what happened, in the chat's words."""
    if cmd.action in ("push", "push_main"):
        return _push(cmd, store=store, tenant_id=tenant_id, user_id=user_id,
                     project_id=project_id, access=access, session=session)
    from evariste.services import preview
    if cmd.action == "preview_stop":
        preview.stop(tenant_id, project_id)
        return "Stopped the preview."
    from evariste.services.views import start_live
    reinfer = cmd.action == "preview_fix"
    if cmd.action == "preview_start" and preview.current(tenant_id, project_id) is not None:
        return "The preview is already running. Open Live to see it."
    preview.stop(tenant_id, project_id)
    start_live(session, store, tenant_id, project_id, graph, reinfer=reinfer)
    if reinfer:
        from evariste.services import preview_recipes as pr
        recipes = pr.load_all(store, tenant_id, project_id)
        ok = [n for n, r in recipes.items() if r.verified_at and not r.last_error]
        bad = [f"{n} ({r.last_error or 'unverified'})"
               for n, r in recipes.items() if not r.verified_at or r.last_error]
        bits = ["Re-read each service's docs, asked the LLM for its Live command, and URL-tested it."]
        if ok:
            bits.append("Hardcoded: " + ", ".join(ok) + ".")
        if bad:
            bits.append("Still failing: " + "; ".join(bad) + ".")
        return " ".join(bits)
    verb = "Restarted" if cmd.action == "preview_restart" else "Started"
    return (f"{verb} the preview. It shows in Live once each app has built; "
            "a large app can take several minutes the first time.")


def _push(cmd: Command, *, store: Any, tenant_id: str, user_id: Optional[str],
          project_id: str, access: Any, session: Any) -> str:
    from evariste.services.repo_workspace import commit_session, current_branches, push_repo
    from evariste.services.teams import require_branch

    onto_default = cmd.action == "push_main"
    on_branch: List[str] = []
    for name, branch, default in current_branches(session, cmd.repo):
        require_branch(access, default if onto_default else branch,
                       default_branch=default, pushing=True)
        if branch and (onto_default or branch != default):
            on_branch.append(name)
    if on_branch:
        try:
            commit_session(session, "Uncommitted changes, committed on push",
                           store=store, only=on_branch)
        except Exception:
            pass
    if onto_default:
        # Push the working branch first so origin has both the branch and default.
        try:
            push_repo(session, cmd.repo, onto_default=False)
        except Exception:
            pass
    results = push_repo(session, cmd.repo, onto_default=onto_default)
    store.audit.record(tenant_id=tenant_id, user_id=user_id, event="workspace.push",
                       metadata={"project_id": project_id, "onto_default": onto_default,
                                 "repos": [r["repo"] for r in results if r["ok"]],
                                 "via": "chat"})
    branches = {name: (default if onto_default else branch)
                for name, branch, default in current_branches(session, cmd.repo)}
    lines = []
    for r in results:
        where = branches.get(r["repo"], "")
        if r["ok"]:
            lines.append(f"- **{_short(r['repo'])}**: pushed to `{where}`.")
        else:
            lines.append(f"- **{_short(r['repo'])}**: not pushed. {r['message']}")
    if not lines:
        return "Nothing to push."
    title = "Pushed onto the default branch:" if onto_default else "Pushed:"
    if not any(r["ok"] for r in results):
        title = "Nothing was pushed:"
    return title + "\n" + "\n".join(lines)
