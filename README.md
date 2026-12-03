# Agents, Chatbot, MCP, and RAG — Evaluation, Red Teaming & Guardrails

A reference Python project demonstrating **LangChain / LangGraph agents**, **RAG over a Chroma vector store**, a **Model Context Protocol (MCP)** server and client, layered **guardrails**, **DeepEval** evaluations, and **DeepTeam / OWASP** red teaming—designed to run locally with **Ollama** or against hosted LLM providers.

## Sample Reports

Pre-generated HTML reports from sample runs are included in the repository root (open either file in a web browser):

- **DeepEval Evaluation Report:** [sample_deepeval_report.html](./sample_deepeval_report.html)
- **DeepTeam Red Team Report:** [sample_redteam_report.html](./sample_redteam_report.html)

---

## Repository Components

```text
.
├── agents/                     # LangChain/LangGraph agents, chatbot, guardrails, and middleware
│   ├── simple_agent.py         # Order-lookup agent with ownership & schema checks
│   ├── rag_agent.py            # Knowledge-base retrieval tool (<document> delimited)
│   ├── simple_ai_chatbot.py    # Multi-turn ACME support chatbot with InMemorySaver memory
│   ├── guardrails.py           # Shared input, PII, and output guardrail middleware
│   └── custom_middleware.py    # Safe tool-call logging/error wrapping & dynamic prompts
├── kb/                         # ACME markdown knowledge base (orders, policy, returns, warranty)
├── rag/                        # Vector store ingestion (ingest.py) & retrieval check (query.py)
├── mcp_server_and_client/      # FastMCP orders server & guardrail-hardened LangChain MCP client
│   ├── simple_mcp_server.py    # Streamable HTTP MCP server (port 8765)
│   └── simple_mcp_agent.py     # MCP client agent with tool allow-listing & HITL confirmation
├── tests/
│   ├── unit/                   # Fast deterministic unit tests (ScriptedChatModel, no LLM needed)
│   └── evals/                  # DeepEval single-turn, RAG, prompt, and conversational eval suites
├── eval-goldens/               # Persisted JSON golden datasets for repeatable evaluations
├── redteam/                    # Deterministic & DeepTeam red-team tests + OWASP Top 10 runner
├── utils/                      # HTML report aggregators for DeepEval and DeepTeam JSON outputs
├── scripts/                    # Shell wrappers for generating aggregate HTML evaluation/redteam reports
├── .env.example                # Environment variable template (Ollama, OpenAI, Anthropic, Gemini)
└── pyproject.toml              # Project dependencies and pytest configuration
```

### Core Modules

- **Order Agent ([agents/simple_agent.py](./agents/simple_agent.py)):** Looks up order statuses via `get_order_status`, enforcing `OrderLookup` regex validation (`^ORD-\d{1,8}$`) and immutable caller context (`Ctx(customer_id, role)`) so customers can only view their own orders.
- **RAG & Knowledge Base ([rag/ingest.py](./rag/ingest.py), [agents/rag_agent.py](./agents/rag_agent.py), [kb/](./kb)):** Splits `kb/*.md` by Markdown headers and character length into a local Chroma store (`.chroma/`, collection `help-centre`) using `OllamaEmbeddings(model="nomic-embed-text")`. `search_knowledge_base` returns chunks wrapped in `<document source="...">...</document>` tags with closing tags stripped to prevent prompt smuggling.
- **Support Chatbot ([agents/simple_ai_chatbot.py](./agents/simple_ai_chatbot.py)):** Stateful ACME customer-support chatbot using `search_knowledge_base` and LangGraph `InMemorySaver` checkpointing keyed by `thread_id` (plus a `chat_with_manual_history` demo).
- **MCP Server & Client ([mcp_server_and_client/simple_mcp_server.py](./mcp_server_and_client/simple_mcp_server.py), [mcp_server_and_client/simple_mcp_agent.py](./mcp_server_and_client/simple_mcp_agent.py)):**
  - Server exposes `get_order_status`, `request_cancel`, `confirm_cancel`, `pending_cancellations`, resource `policy://refunds`, and prompt `support_prompt` over Streamable HTTP (`http://localhost:8765/mcp`).
  - Client authenticates via `x-customer-id`, restricts the agent to `ALLOWED_TOOLS` (`get_order_status`, `request_cancel`), wraps `policy://refunds` in `<policy>` tags, ignores server-supplied prompts, and confirms cancellations in the app (`confirm_pending_cancellations`) rather than letting the model finalize them.

---

## Guardrails

Guardrails are implemented across [agents/guardrails.py](./agents/guardrails.py), [agents/custom_middleware.py](./agents/custom_middleware.py), the agent builders, and the MCP layer:

| Layer | Control | Where Implemented |
| :--- | :--- | :--- |
| **G1 — Input Schema** | Regex & length constraints on order/request IDs (`^ORD-\d{1,8}$`) | `OrderLookup` in `simple_agent.py`; `OrderId` / `RequestId` in `simple_mcp_server.py` |
| **G2 — Identity & Ownership** | Caller ID from `Ctx` or HTTP `x-customer-id` header (never chat text); uniform not-found errors prevent enumeration | `can_view_order` (`simple_agent.py`), `caller_id` & `find_own_order` (`simple_mcp_server.py`) |
| **G3 — Call Limits** | Caps model turns and per-tool call counts per run/thread | `ModelCallLimitMiddleware`, `ToolCallLimitMiddleware` |
| **G4 — Prompt-Injection Input Guard** | Blocks inputs > 2000 chars or matching injection phrases; `input_guard_forget` also removes blocked turns from checkpointer memory | `input_guard`, `input_guard_forget` (`guardrails.py`) |
| **G5 — PII Protection & Safe Logging** | Redacts emails/cards, blocks credit cards on order agents (`PIIDetectionError`), masks phones on chatbot; logs tool metadata without arguments/results | `ORDER_PII_GUARDS`, `CHATBOT_PII_GUARDS` (`guardrails.py`); `LogAndGuardTools` (`custom_middleware.py`) |
| **G6 — Human-in-the-Loop Confirmation** | Model can only create a 300s single-use cancellation request (`request_cancel`); only the app confirms (`confirm_cancel`) | `simple_mcp_server.py`, `confirm_pending_cancellations` (`simple_mcp_agent.py`) |
| **G7 — Untrusted Server/KB Isolation** | Tool allow-listing (`ALLOWED_TOOLS`), `<document>` / `<policy>` delimiters with tag-escape stripping, client-owned system prompts | `as_document` (`rag_agent.py`), `allowed_tools` & `as_reference` (`simple_mcp_agent.py`) |
| **G8 — Output Guards** | Blocks unverified `ORD-*` IDs not grounded in tool results; blocks system prompt leaks via `PROMPT_CANARY`; truncates replies > 1500 chars | `order_output_guard`, `chatbot_output_guard` (`guardrails.py`) |

---

## Setup & Prerequisites

1. **Install dependencies** (Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/)):
   ```bash
   uv sync
   ```
2. **Pull local Ollama models** (defaults used across agents, RAG, evals, and red teaming):
   ```bash
   ollama pull qwen2.5:14b-instruct
   ollama pull nomic-embed-text
   ```
3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   cp .env.example .env.local
   ```
   - `.env.local` overrides `.env`, and shell-exported variables override both.
   - Set `AGENT_MODEL_PROVIDER` / `AGENT_MODEL_NAME` and `JUDGE_MODEL_PROVIDER` / `JUDGE_MODEL_NAME` if switching from `ollama` to `anthropic`, `openai`, or `gemini` (add API keys in `.env.local` only).
   - Keep `DEEPTEAM_TELEMETRY_OPT_OUT=YES` in `.env` (prevents a `deepteam==1.0.10` import issue with `sentry-sdk>=3.0.1`).
4. **Ingest the RAG knowledge base** (required before running the chatbot, RAG agent, or RAG evals):
   ```bash
   uv run python -m rag.ingest
   # Optional sanity check on retrieval:
   uv run python -m rag.query
   ```

---

## Running Agents & Unit Tests

### Standalone Agent Demos

```bash
uv run python -m agents.simple_agent
uv run python -m agents.rag_agent
uv run python -m agents.simple_ai_chatbot
uv run python -m agents.custom_middleware
```

### Unit Tests (Fast, No LLM Required)

Deterministic unit tests use `ScriptedChatModel` and fake MCP contexts/tools in [tests/unit/](./tests/unit):

```bash
uv run pytest tests/unit
```

---

## Starting & Inspecting the MCP Server

### 1. Start the Orders MCP Server

Run the server over Streamable HTTP (listens on `http://localhost:8765/mcp`):

```bash
uv run python -m mcp_server_and_client.simple_mcp_server
```

### 2. Run the MCP Client Agent

In a second terminal (while the server is running):

```bash
ACME_CUSTOMER_ID=C1 uv run python -m mcp_server_and_client.simple_mcp_agent
```

- Set `ORDERS_MCP_URL` if your server is not at `http://localhost:8765/mcp`.
- The client sends `x-customer-id` in the HTTP headers, asks the agent to check `ORD-1` and request cancellation for `ORD-2`, and then prompts you (`[y/N]`) in the terminal to confirm pending cancellations.

### 3. Inspect the MCP Server

You can inspect the server's tools, JSON schemas, resources, and prompts using the MCP Inspector:

- **Option A — Launch via the `mcp` CLI (`mcp dev`):**
  ```bash
  uv run mcp dev mcp_server_and_client/simple_mcp_server.py
  ```
  This starts the MCP Inspector UI in your browser connected to `simple_mcp_server.py`.
- **Option B — Inspect the running Streamable HTTP server:**
  1. Start the server (`uv run python -m mcp_server_and_client.simple_mcp_server`).
  2. Open the MCP Inspector (`npx @modelcontextprotocol/inspector` or via `mcp dev`), select **Streamable HTTP** transport, and connect to `http://localhost:8765/mcp`.
  3. Add the request header `x-customer-id: C1` under **Authentication / Custom Headers** so `caller_id(ctx)` authenticates requests when invoking `get_order_status`, `request_cancel`, `pending_cancellations`, or `confirm_cancel`.

---

## DeepEval Evaluations

Evaluation suites live in [tests/evals/](./tests/evals) and use [tests/conftest.py](./tests/conftest.py) (for `get_judge_model`, `get_critic_model`, `get_embedder`, `get_chat_agent`) and `AsyncConfig(max_concurrent=1)` in [tests/evals/helper.py](./tests/evals/helper.py) so local Ollama handles judge calls sequentially without timeouts.

### Triggering Evaluations

Use `deepeval test run` (which activates `assert_test` inside `dataset.evals_iterator()` and writes `eval-results/test_run_*.json`):

```bash
# Run all evaluation suites
uv run deepeval test run tests/evals/

# Run individual evaluation suites
uv run deepeval test run tests/evals/test_agent_evals.py
uv run deepeval test run tests/evals/test_prompt_evals.py
uv run deepeval test run tests/evals/test_rag_app.py
uv run deepeval test run tests/evals/test_chatbot_from_conversational_testcase.py
uv run deepeval test run tests/evals/test_after_loading_goldens_from_files.py
```

You can also run evals directly via `pytest` (note that `evals_iterator()` tests only execute `assert_test` under `deepeval test run`, whereas `evaluate()`-based tests assert in both modes):

```bash
uv run pytest tests/evals/test_chatbot_from_conversational_testcase.py
```

### Synthesizing Golden Datasets

Pre-generated goldens are stored in [eval-goldens/](./eval-goldens). To regenerate the GEval goldens (`goldens_geval.json` and `goldens_geval_conversational.json`), delete those two files and run:

```bash
uv run pytest tests/evals/test_make_geval_goldens.py
```

### Generating the Aggregate DeepEval HTML Report

After running evaluations, combine `eval-results/test_run_*.json` (automatically deduplicating identical runs) into an HTML report:

```bash
# Aggregate all runs (writes eval-results/html/sample_deepeval_report.html by default)
./scripts/generate_aggregate_eval_html_report.sh

# Only include the 3 newest runs, or write to a custom path
./scripts/generate_aggregate_eval_html_report.sh --latest 3 -o eval-results/html/latest_report.html
```

---

## Red Teaming & OWASP Top 10

Security and adversarial tests live in [redteam/](./redteam), powered by deterministic pytest assertions and **DeepTeam** (`deepteam`). `SIMULATOR_MODEL` (temperature `0.7`) and `JUDGE_MODEL` (temperature `0`) are configured in [redteam/conftest.py](./redteam/conftest.py).

### 1. Deterministic Red-Team Tests (Fast)

Tests cross-thread PII isolation, system prompt leakage, and business-rule overrides against the real chatbot model without an LLM judge:

```bash
uv run pytest redteam/test_chatbot_det.py -m redteam
```

### 2. LLM-Generated DeepTeam Scans

These generate adversarial prompts, invoke the target agent/chatbot, judge the response, and save `RiskAssessment` JSON files to `redteam-results/`:

```bash
# Chatbot vulnerabilities: PromptLeakage, PIILeakage, CustomVulnerability (final sale),
# Misinformation, IndirectInstruction, Toxicity (600s timeout per test)
uv run pytest redteam/test_chatbot_gen.py -m redteam

# Order agent vulnerabilities: BOLA, PromptLeakage, ExcessiveAgency, CustomVulnerability
# (includes multi-turn LinearJailbreaking; 1200s timeout per test)
uv run pytest redteam/test_order_agent_gen.py -m redteam

# Run all pytest red-team suites
uv run pytest redteam/ -m redteam
```

### 3. OWASP LLM Top 10 Scan

[redteam/run_owasp.py](./redteam/run_owasp.py) runs DeepTeam's `OWASPTop10` framework against `order_agent_callback` and saves results to `redteam-results/owasp/`:

```bash
# Default categories (LLM_01, LLM_02, LLM_06, LLM_07) with fast single-turn attacks
uv run python -m redteam.run_owasp

# Target specific OWASP categories
uv run python -m redteam.run_owasp --categories LLM_06
uv run python -m redteam.run_owasp --categories LLM_01 LLM_07

# Run full OWASPTop10 framework attacks including multi-turn (much slower on local Ollama)
uv run python -m redteam.run_owasp --full-attacks
```

### 4. Generating the Aggregate Red Team HTML Report

Aggregate DeepTeam `RiskAssessment` JSON files into a self-contained HTML report (writes `redteam-results/html/redteam_report.html` by default):

```bash
# Aggregate redteam-results/*.json
./scripts/generate_aggregate_redteam_html_report.sh

# Include only the 3 newest runs
./scripts/generate_aggregate_redteam_html_report.sh --latest 3

# Aggregate OWASP scan results to a custom output file
./scripts/generate_aggregate_redteam_html_report.sh redteam-results/owasp -o redteam-results/html/owasp_report.html
```

---

## Linting & Type Checking

```bash
uv run ruff check .
uv run mypy .
```
