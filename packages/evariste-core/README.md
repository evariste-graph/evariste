# evariste-core

Single shared core engine for **Évariste** (Apache-2.0), consumed identically by:

- **`evariste-oss/evariste`** (open-source single-workspace server, CLI, and MCP server)
- **`evariste-backend`** (hosted multi-tenant SaaS gateway)

Contains the pure engine packages (`graph`, `scanner`, `analysis`, `agent`, `mcp`, `runtime`) with zero dependency on host-app auth, billing, teams, or database schemas. Host apps inject runtime hooks via `evariste_core.ports.configure_hooks(...)`.
