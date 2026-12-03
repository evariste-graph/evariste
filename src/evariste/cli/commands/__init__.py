"""One module per command group. Modules behind ``evariste <command>`` expose
``register(subparsers)``, which declares their parsers and binds handlers
with ``set_defaults(func=...)``; :mod:`evariste.cli.main` wires them up.
"""
