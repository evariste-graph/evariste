<div align="center">

<img src="assets/logo.png" alt="Évariste Logo" width="96" height="96" />

# Évariste

### Code-Graph GPS, MCP Server, and Local Workbench for AI Coding Agents

Give your coding agent a complete map of your codebase **before** it opens a single file.

[Real Numbers & Benchmarks](#real-numbers--benchmark-disclaimer) · [Why Évariste](#why-évariste-exists) · [MCP Tools & Workflow](#mcp-tools--typical-workflow) · [Visual Workbench](#visual-workbench-evariste-ui) · [Quick Install](#quick-install) · [Languages & Limitations](#languages-supported--current-limitations) · [License](#license)

[![License: FSL-1.1-ALv2](https://img.shields.io/badge/License-FSL--1.1--ALv2-d4a72c?style=flat-square)](./LICENSE)
[![Package: evariste](https://img.shields.io/badge/pip-evariste-2563eb?style=flat-square)](https://github.com/evariste-graph/evariste)
[![UI: evariste-ui](https://img.shields.io/badge/Workbench-evariste--ui-0ea5e9?style=flat-square)](https://github.com/evariste-graph/evariste-ui)
[![MCP Tools: 11](https://img.shields.io/badge/MCP_Tools-11-10b981?style=flat-square)](#mcp-tools--typical-workflow)
[![Platforms: macOS | Linux | Windows](https://img.shields.io/badge/Platform-macOS_%7C_Linux_%7C_Windows-64748b?style=flat-square)](#quick-install)

[![Claude Code](https://img.shields.io/badge/Claude_Code-D97757?style=flat-square&logo=anthropic&logoColor=white)](#quick-install)
[![Cursor](https://img.shields.io/badge/Cursor-000000?style=flat-square)](#quick-install)
[![Codex](https://img.shields.io/badge/Codex-10A37F?style=flat-square&logo=openai&logoColor=white)](#quick-install)
[![Windsurf](https://img.shields.io/badge/Windsurf-09B6A2?style=flat-square)](#quick-install)
[![Gemini CLI](https://img.shields.io/badge/Gemini_CLI-4285F4?style=flat-square&logo=google&logoColor=white)](#quick-install)
[![GitHub Copilot](https://img.shields.io/badge/GitHub_Copilot-24292F?style=flat-square&logo=github&logoColor=white)](#quick-install)

<br />

<img src="assets/demo.gif" alt="Évariste MCP Tools & Workbench in Action" width="100%" />

</div>

---

## Real Numbers & Benchmark Disclaimer

> **Disclaimer on real numbers:** The numbers below come from real benchmarks on production repositories, not synthetic demos. Savings are largest on multi-file and cross-repo tasks where an agent would otherwise `grep` and read 5–15 files. On a small single-file edit where you already name the file in your prompt, savings are smaller (`~50–75%`), and accuracy varies by language maturity (see [Languages & Limitations](#languages-supported--current-limitations)).

| Benchmark | Without Évariste | With Évariste (`recall`) | Notes |
|---|---|---|---|
| **Cross-Repo Task A/B** (`claude-sonnet-4-5`, `1,807` nodes) | **`9,071` input tokens** · `27.7 s` · `0/7` symbols found (hit step limit) | **`700` input tokens (`-92%`)** · **`5.4 s` (`5.1×` faster)** · `4/7` symbols on Turn 0 (F1 `0.67`) | Tracing a 7-symbol change across a Python API route and React frontend caller. |
| **Commit Replay: Python** (`40` real commits) | **`~20k–80k` raw file tokens** to read modified files in full | **`90%` commit hit rate** (`56%` symbol recall, `68%` area touch) in **`~2.2k` tokens** | Evaluated on the parent tree (`<sha>~1`) using only the commit message as the prompt. |
| **Commit Replay: C# & TS** (`47` C# + `44` TS commits) | **`~15k–60k` raw file tokens** | **C#**: **`60%` hit rate** (`30%` symbol recall)<br/>**TS**: **`55%` hit rate** (`28%` symbol recall) | Lower than Python today because C# uses a v0 static parser (no DI wiring) and runtime tracing is Python-only. |
| **24-Turn Multi-Repo Session** (`5,468` nodes, `assets/savings.png`) | **`168k` tokens** (raw size of touched files) | **`3k` tokens sent (`165k` saved, `-98%`)** | Compressed Change Maps + AST skeletons + session deduplication across 24 prompts. |

### Test It Yourself on Any Real Git Commit (`evariste bench`)

You can benchmark Turn-0 `recall` against any real commit in your own repository. `evariste bench` checks out the commit's parent tree (`<sha>~1`), runs `recall` using the commit subject as the prompt, and compares the Change Map against the commit's actual diff hunks:

```bash
# Benchmark a specific commit SHA (evaluates on parent tree <sha>~1)
evariste bench <commit-sha> --root /path/to/repo

# Or replay and average across your last 10 non-merge code commits
evariste bench --last 10 --root /path/to/repo
```

```text
$ evariste bench 9913330632 --sub src
Évariste Commit Benchmark — 9913330632 (parent-tree diff (<sha>~1 → <sha>))
  Query           : feat(audit): TSX / JS / JSX smell detectors — audit works on frontend files
  Graph size      : 1,363 nodes · 3,740 edges (recall in 887.9 ms)
  Complexity gate : tier=medium (score=49, p=0.71, motif=contract_route, p_seed=0.47, p_diff=0.99, p_motif=1.00)
  File recall     : 1/1 (100.0%) — src/evariste/audit.py
  Symbol recall   : 1/1 (100.0%) across 27 Change Map places
  Token budget    : 2,028 tokens (8,112 chars) vs 8,334 raw file tokens (33,337 chars) → 75.7% reduction
```

---

## Why Évariste Exists

When you ask an AI coding agent to build a feature or fix a bug, it usually starts **blind**. It spends 15 to 30 turns running text searches (`grep`), listing folders, and reading entire files just to figure out how your app is wired together. That burns tens of thousands of tokens, slows down every answer, and still misses connections when a frontend repository calls a backend repository over HTTP.

**Évariste replaces blind searching with a live map of your code.** It scans your local repositories in milliseconds—at **$0 token cost**—and connects every UI screen, API client call, backend route, service function, and database table into a single graph on your machine.

---

## MCP Tools & Typical Workflow

Évariste exposes **11 lightweight Model Context Protocol (MCP) tools** to your coding agent. Instead of reading whole files, the agent orders only the exact slice of context each step requires.

### The 11 MCP Tools at a Glance

| Tool | Plain-English Role | What It Gives the Agent |
|---|---|---|
| **`recall`** | **Start here (Turn 0)** | The complete **Change Map** for the user's request: exact file & line ranges, complexity score, cross-repo API contracts, blast radius (`can break:`), saved memory notes, and short code snippets. |
| **`excerpt`** | **Read a symbol's code** | Only the exact lines of 1–12 functions or classes from the map (or a compact signature skeleton for large files), with automatic session deduplication so the same code is never sent twice. |
| **`contracts`** | **Check API shapes** | Every route path, request body, and response field for a router—so frontend TypeScript types and backend schemas stay in sync. |
| **`inspect`** | **See who calls what** | A symbol's direct callers, callees, frontend `http_callers`, and the unit tests that cover it. |
| **`trace`** | **Prepare for a rename** | Every call site across the workspace with exact line numbers before changing a function's parameters. |
| **`anticipate`** | **Place new code** | The best file and neighboring functions when adding a brand-new route, class, or helper. |
| **`seek`** | **Spot-search a symbol** | Top 8 matching symbols across the graph if the agent needs to look up an extra helper. |
| **`react_hooks`** | **Validate React edits** | Checks `useEffect`, `useMemo`, and `useCallback` dependency rules after editing `.tsx` / `.jsx` files. |
| **`rescan`** | **Refresh the map** | Re-indexes edited files in milliseconds so verification checks run against the latest code. |
| **`annotate`** | **Save team memory** | Pins a persistent one-line note onto a function or route that future Change Maps will display automatically. |
| **`flag`** | **Report a blind spot** | Logs a note if a dynamic call or route couldn't be linked statically. |

### Typical Agent Workflow on a Single Request

```mermaid
flowchart LR
    A["1. Understand<br/>recall"] --> B["2. Zoom In<br/>excerpt · inspect · trace"]
    B --> C["3. Edit Code<br/>in target line ranges"]
    C --> D["4. Verify & Remember<br/>rescan · contracts · react_hooks · annotate"]
```

1. **Map the task via Probability Diffusion & Runtime Tracing (`recall`)**
   Before opening a file, **`recall`** finds the symbols matching your prompt and **diffuses relevance probability (`p`)** across function calls, database reads/writes, and cross-repo HTTP links (6 steps of Personalized PageRank). This surfaces connected schemas, middleware, and UI callers even when they share **zero words** with your prompt.
   - **Runtime execution boost**: When you run tests or your app with `evariste run -- pytest`, Évariste uses Python's low-overhead `sys.monitoring` (zero code changes) to record which functions actually called each other at runtime, what dictionary keys they passed, and where exceptions occurred—blending real execution paths into the diffusion graph.
   - **Confidence & complexity gate**: `recall` scores how well the map covers the task (`p=0.71`) and classifies difficulty (`small`, `medium`, `hard`) so simple edits can use fast models while complex cross-repo changes use frontier models.

2. **Zoom in with Built-In Tool Compression (`excerpt`, `contracts`, `inspect`, `trace`)**
   Instead of reading 600-line files, Évariste compresses tool outputs in four ways:
   - **Budget-capped Change Map**: `recall` fits its output inside ~2,000 tokens—including full code only for short functions ($\le 15$ lines), **AST Skeletons** for larger functions, and 1-line `file:line` pointers for the rest.
   - **AST Skeletons (`excerpt(skeleton=true)`)**: Strips long implementation bodies into `# … (N lines)` while keeping signatures, types, docstrings, `return` statements, and outgoing calls.
   - **Session Deduplication**: Every snippet sent in a session is SHA-1 hashed. If the agent requests `excerpt` on unchanged code it already saw in `recall`, Évariste returns a 1-line reminder instead of sending the code a second time.
   - **Compact Contract Tables (`contracts`, `inspect`)**: Groups shared router prefixes and summarizes routes, request bodies, response fields, and callers into a short table instead of raw OpenAPI JSON.

3. **Edit code in the target line ranges**
   The agent edits the exact lines identified on the map, calling **`trace`** first if it needs to see every call site before changing a function's parameters.

4. **Verify the front-to-back link and save memory (`rescan`, `contracts`, `react_hooks`, `annotate`)**
   After editing, **`rescan`** refreshes modified files in milliseconds, **`contracts`** and **`inspect`** confirm frontend `fetch` calls still match backend routes, **`react_hooks`** validates edited React components, and **`annotate`** saves a one-line verified note on the symbol (`.evariste/memory.json`) that boosts it on future tasks.

---

## Visual Workbench (`evariste-ui`)

Running `evariste up` launches a pre-bundled local web workbench at **[http://localhost:8080/app](http://localhost:8080/app)** (source repo: **[evariste-graph/evariste-ui](https://github.com/evariste-graph/evariste-ui)**) that opens straight into your local project—no login or cloud setup required:

<div align="center">
<img src="assets/workbench.png" alt="Évariste Local Single-Project Workbench — Architecture Map" width="100%" />
<br /><br />
<img src="assets/savings.png" alt="Évariste Overview — Token Savings & Knowledge Graph Stats" width="100%" />
</div>

- **Layered Architecture Map**: Visualizes your entire application from `UI` → `Client Fetch` → `API Routes` → `Services & ORM` → `Database`, highlighting cross-repository HTTP links in real time.
- **Findings & React Hooks Inspector**: Surfaces broken API links, uncalled routes, and React Hook dependency issues.
- **Multi-Repo Git Workbench**: Switch branches, inspect uncommitted diffs, and commit across frontend and backend repositories simultaneously while checking if branch switches break any API contracts.
- **Test Database & Environment Console**: Generates a local test database from your ORM models and manages local environment variables for live previews.
- **Token Savings Ledger & ChatPane (`Cmd+K`)**: Tracks how many context tokens the graph spared on every turn and includes a built-in coding assistant supporting your own API keys (OpenRouter, Anthropic, OpenAI, Gemini).

---

## Quick Install

### Option 1: One-Line Prompt for Your Coding Agent

Paste this into **Cursor**, **Claude Code**, **Codex**, **Windsurf**, or **Gemini CLI**:

> Install Évariste (`pip install git+https://github.com/evariste-graph/evariste.git && evariste start .`) and use `evariste recall` to map this workspace before editing.

### Option 2: Terminal Install

```bash
# Install the CLI, MCP server, and bundled Workbench UI
pip install git+https://github.com/evariste-graph/evariste.git

# Inside your repo (or a parent folder containing your frontend + backend repos):
evariste up
```

- **Agent-only mode (no browser UI)**: Run `evariste start .` to wire `.cursor/mcp.json`, `.cursor/hooks.json`, `CLAUDE.md`, and `AGENTS.md` without starting the local web server.
- **Link separate folders**: Run `evariste add ../my-frontend` to combine multiple repositories into one unified cross-repo graph.
- **Record runtime paths (Python)**: Run `evariste run -- pytest` to feed real execution traces into `recall`.

---

## Languages Supported & Current Limitations

Évariste scans **6 languages** into a shared cross-repo graph. Depth of analysis currently differs between **Tier 1 (Python, TypeScript/JS)** and **Tier 2 static Tree-Sitter parsers (C#, Java, Dart)**:

| Language | What Works Today | Current Limitations |
|---|---|---|
| **Python** | FastAPI, Flask, Django routes; FastAPI `Depends` DI chains; Pydantic schemas; SQLAlchemy & Django ORM `reads`/`writes`; `pytest` reachability; **PEP 669 (`sys.monitoring`) runtime tracing**. | Dynamic `importlib` imports and raw SQL strings outside ORM models are only linked when exercised under `evariste run`. |
| **TypeScript & JavaScript** | React components & custom hooks (`renders`, `uses_hook`), `react_hooks` static validator, Express / NestJS / Fastify routes, `fetch` / `axios` / client wrapper cross-repo HTTP links. | **No Node.js runtime tracer yet** (`evariste run` is Python-only today); dynamically computed URL strings without templates may require `flag`. |
| **C# (.NET)** | Namespaces, classes/interfaces/structs/records, methods, constructor calls (`new Foo()`), and ASP.NET Core Controller attributes (`[Route]`, `[HttpGet]`, `[HttpPost]`, etc.). | **v0 static parser**: Minimal API lambdas (`app.MapGet`), DI container bindings (`AddScoped<IFoo, Foo>()`), generic type resolution, and CLR runtime tracing are not wired yet. |
| **Java** | Packages, classes/interfaces/enums/records, methods, constructor calls, and Spring Boot `@RestController` / `@RequestMapping` (`@GetMapping`, `@PostMapping`, etc.) endpoints. | **v0 static parser**: Spring `@Autowired` DI resolution, generic type call resolution, JAX-RS / Quarkus / Micronaut routes, and JVM runtime tracing are not wired yet. |
| **Dart / Flutter** | Classes/mixins/enums, `StatelessWidget` / `StatefulWidget` / `Bloc` widget trees, `GoRoute` / `Navigator` screen navigation edges, and `Dio` / `http` mobile-to-backend links. | Generated `.g.dart` / `.freezed.dart` files must be present on disk to be indexed; no Dart VM runtime tracer yet. |

---

## License

Évariste is source-available under the **[Functional Source License, Version 1.1, Apache 2.0 Future License (`FSL-1.1-ALv2`)](./LICENSE)** ([fsl.software](https://fsl.software)).

- **Free for internal & personal use**: Use, modify, and self-host Évariste for personal projects, internal company engineering, education, and non-competing research. Every release automatically converts to **Apache 2.0** two years after publication.
- **Non-competing condition**: Offering a commercial product or hosted service that substitutes for Évariste is not permitted under `FSL-1.1-ALv2`. For hosted team workspaces visit **[evariste.co](https://evariste.co)** or contact **[licensing@evariste.co](mailto:licensing@evariste.co)**.
