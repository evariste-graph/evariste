"""Command-line entry points: ``evariste``, ``evariste-mcp``, ``evariste-server``."""


def tool_main(*args, **kwargs):
    from evariste.cli.main import tool_main as run
    return run(*args, **kwargs)


def mcp_main(*args, **kwargs):
    from evariste.cli.commands.shim import mcp_main as run
    return run(*args, **kwargs)


def server_main(*args, **kwargs):
    from evariste.cli.commands.server import server_main as run
    return run(*args, **kwargs)
