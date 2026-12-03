"""Serve a built web app on localhost: ``python -m evariste.services.spa_serve DIR PORT``.

A path with no file behind it gets ``index.html``, so the app's own router
(expo-router, Flutter's) handles ``/login`` and the other screens.
"""

from __future__ import annotations

import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _SpaHandler(SimpleHTTPRequestHandler):
    def send_head(self):  # type: ignore[override]
        path = Path(self.translate_path(self.path))
        if not path.exists():
            self.path = "/index.html"
        return super().send_head()

    def end_headers(self) -> None:
        # Every rebuild changes the files: never serve a stale one.
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return


def main(argv: list) -> int:
    folder, port = argv[0], int(argv[1])
    handler = partial(_SpaHandler, directory=folder)
    print(f"serving {folder} on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
