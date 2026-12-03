"""Source code → graph. ``engine`` walks Python with ``ast`` and dispatches
other languages to :mod:`.languages`; ``extras`` adds what the call graph
alone misses; ``openapi`` emits a spec from the routes found.

Imports only :mod:`evariste.graph`.
"""
