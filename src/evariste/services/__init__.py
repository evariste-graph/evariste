"""Use cases shared by the HTTP routers and the MCP tools: load and cache a
tenant's graph, scan a repo server-side, shape a project's graph, run an
ask turn, manage workspaces, previews and test databases, bill hosted models.

Routers and tools stay thin and call into here; services take a ``Store``
and return data, never a FastAPI response.
"""
