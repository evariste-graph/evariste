"""The FastAPI gateway. :func:`.app.create_app` builds the app from
:class:`.settings.ServerSettings`; :mod:`.routers` holds one module per URL
family; :mod:`.mcp_mount` attaches the MCP WebSocket.

An entry point: nothing outside ``api`` and ``cli`` imports it.
"""
