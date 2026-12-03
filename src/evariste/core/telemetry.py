"""Lightweight no-op span helper for tracing hooks."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator


@contextmanager
def span(op: str, name: str, **_attrs: Any) -> Iterator[None]:
    """No-op context manager preserving structured call boundaries."""
    del op, name
    yield
