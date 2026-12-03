"""Unit tests for ``evariste.core.telemetry.span``."""
from __future__ import annotations

from evariste.core import telemetry


def test_span_executes_body_and_accepts_attributes() -> None:
    ran = False
    with telemetry.span("evariste.mcp", "recall", query_len=42, empty=None):
        ran = True
    assert ran is True
