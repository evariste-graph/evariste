# Contributing to Évariste

Thank you for contributing to Évariste!

## Development Setup

1. **Backend (`evariste-backend`)**:
   ```bash
   cd evariste-backend
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev,databases]"
   pytest -q -k "not test_dotnet_launch_isolates"
   ```
2. **Frontend (`evariste-frontend`)**:
   ```bash
   cd evariste-frontend
   npm install
   npm test
   npm run build
   ```

## Architectural Rules

- **Package Layering (`tests/test_layers.py`)**: `core`, `graph`, `scanner`, `schemas`, `db`, `repositories`, `auth`, `runtime`, `analysis`, `agent`, `services`, and `mcp` must never import from `api` or `cli`. Only `api` imports FastAPI.
- **Database Transactions**: Multi-table writes must run inside `with store.transaction():` so partial failures roll back atomically.
- **Async Route Discipline**: Never call synchronous `store.*`, `subprocess`, or `httpx.get/post` directly on the event loop inside an `async def` FastAPI route — either declare a pure-sync route as `def` or offload blocking work via `await asyncio.to_thread(...)`.
- **Frontend Render Isolation**: Keep high-frequency input state (like the chat composer draft) isolated from heavy Markdown/SVG trees and add a Vitest test under `src/**/__tests__/` for new UI behaviors.

## License Agreement

By submitting a pull request, you agree that your contribution is provided under the project's [PolyForm Noncommercial License 1.0.0](./LICENSE) and grant the project maintainers the right to distribute your contribution under both the non-commercial license and commercial licenses.
