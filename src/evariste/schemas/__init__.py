"""Pydantic models that cross the wire: request bodies and response shapes of
the HTTP API, one module per domain. Read models are built from
:mod:`evariste.db.models` rows with ``from_attributes``.

Imports no other ``evariste`` package, so changing a table never silently
changes the API.
"""
