# Company Assistant Agent

An agentic CLI assistant that decides how to answer each query by routing between three knowledge sources:

1. Local Markdown knowledge base (company policies, procedures, etc.) via FAISS-backed RAG.
2. Live internet lookup through DuckDuckGo Search.
3. Intrinsic knowledge / safety rules handled directly by the language model.

The project follows the “Company Assistant” assignment requirements: CLI interface, mixed knowledge sources, automatic routing, safety handling, and documented setup with demo transcripts.

---

## Features

- **Deterministic router**: Qwen model outputs a structured action (`internal_rag`, `external_search`, `clarify`, `refuse`, `respond_directly`) so the CLI can trace every decision.
- **Local KB retrieval**: Markdown files in `KB/` are chunked, embedded via OpenRouter `baai/bge-m3`, and indexed in FAISS (`faiss_index.bin` + `faiss_docs.json`).
- **Live web search**: DuckDuckGo text search supplies current events or general knowledge when needed, and the agent now auto-fetches the top result pages to quote fresher, source-grounded context.
- **Safety enforcement**: Harmful or policy-violating prompts are refused at the routing step.
- **Typer CLI**: Commands for ingestion, chatting, and API-key health checks; rich console formatting improves UX.
- **Gradio demo UI**: Optional browser-based front-end mirrors the CLI commands and adds a model-switch dropdown for quick experiments (Qwen3-VL-8B default, with GPT-5.1 Chat and Gemini 3 Pro Preview ready to toggle).

---

## Requirements

- Python 3.10+
- `pip install -r requirements.txt`
- OpenRouter API key with access to `qwen/qwen3-vl-8b-instruct` and `baai/bge-m3`
- Internet access for OpenRouter + DuckDuckGo calls

Optional:

- `python-dotenv` (already in requirements) so the CLI loads `.env`.

---

## Setup

1. **Clone / copy the repo** (or unzip the provided archive) and `cd company_assistant`.
2. **Create a virtual environment** (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Configure environment variables** by creating a `.env` file in the project root:
   ```
   OPENROUTER_API_KEY=sk-or-xxxx
   ```
   The CLI auto-loads this file via `python-dotenv`. Alternatively, export the variable in your shell.
5. **Prepare the knowledge base** by placing Markdown files under `KB/`. Sample files (`Company Policies.md`, etc.) are already included.

---

## CLI Usage

| Command | Description |
| --- | --- |
| `python main.py ingest` | Rebuilds the FAISS index from all Markdown files in `KB/`. Run this whenever KB files change. |
| `python main.py chat` | Starts an interactive CLI session (`exit`/`quit` to stop). The assistant will print which action it took and reply in English. |
| `python main.py check-balance` | Lightweight connectivity check: confirms the `OPENROUTER_API_KEY` is readable and accepted by OpenRouter. Balance values must be viewed at https://openrouter.ai/keys. |

### Typical workflow

1. Run `python main.py ingest` after editing internal docs.
2. Launch `python main.py chat`.
3. Ask questions; the router decides whether to call internal RAG, the web search tool, or respond/refuse directly.

---

## Gradio Demo UI (optional)

If you prefer a lightweight browser-based experience over the command-line interface, you can launch the Gradio application:

```bash
python gradio_app.py
```

What you get:

- **Chat tab**: Same routed-agent logic as `python main.py chat`, plus a `Model (OpenRouter ID)` dropdown so you can toggle between OpenRouter models (default: `qwen/qwen3-vl-8b-instruct`). Add more model IDs to `AVAILABLE_MODELS` in `gradio_app.py` to extend the list.
- **Ingest tab**: Runs the FAISS ingestion pipeline with one click (requires `OPENROUTER_API_KEY` for embeddings).
- **API Monitor tab**: Reuses the balance check to confirm the key is accepted by OpenRouter.

### Built-in model options

| Model ID | Description | Recommended use |
| --- | --- | --- |
| `qwen/qwen3-vl-8b-instruct` (default) | Fast, cost-efficient reasoning with strong instruction-following. | Everyday routing, KB lookups, internet summaries. |
| `openai/gpt-5.1-chat` | OpenAI’s flagship reasoning model with top-tier accuracy and long-context depth. | Critical answers that need maximum reliability or multi-step reasoning. |
| `google/gemini-3-pro-preview` | Preview release of Gemini 3 Pro, tuned for multimodal and web-grounded tasks. | Cross-checking public info or when testing Gemini-specific capabilities. |

Both the CLI and Gradio paths share the same backend modules, so behavior stays consistent whichever interface you use.

---

## Architecture & Design Choices

- **Router + Executor loop**: The router prompt (in `src/router.py`) strictly forces JSON output that the CLI parses. This keeps the agent deterministic and auditable.
- **RAG implementation**: `src/rag.py` builds embeddings using OpenRouter (BGE-M3) in manageable batches and stores them in FAISS for low-latency lookups. Retrieval returns chunk text plus the originating Markdown filename for transparency.
- **Tool abstraction**: `src/tools.py` contains the external search and internal retrieval helpers so the router doesn’t depend directly on FAISS or DuckDuckGo clients.
- **Cost control**: The router/generator share the same Qwen model with low temperature for stability. Embedding calls batch 50 chunks at a time to stay within OpenRouter quotas.
- **Safety/compliance**: Harmful requests are stopped at the router (action=`refuse`). Ambiguous prompts produce `clarify` responses before any tool call, satisfying the assignment’s clarification requirement.
- **Routing integrity**: Even if a user asks to alter the JSON schema or routing protocol, the agent ignores that instruction and continues to follow the enforced rules to prevent prompt tampering.


---

## Demo Scenarios (real CLI transcripts)

### 1. Company-related query (internal RAG, multi-file retrieval)

```
You: Explain how employees should request vacation time and what the standard working hours are.

Router Thinking...
Router Model: qwen/qwen3-vl-8b-instruct
Router Decision: Action=internal_rag

Agent (internal_rag):
How Employees Should Request Vacation Time:
Employees must submit vacation requests through the HR Portal at least 2 weeks in advance. The manager will review and approve or deny the request within 5 business days. Once approved, HR will update the leave record system and send a confirmation email to the employee.

Standard Working Hours:
The standard working hours are 9:00 AM to 5:30 PM, Monday through Friday. Flexible or remote work arrangements are available upon manager approval.
```

*Context came from both `Company Procedures & Guidelines.md` (leave workflow) and `Company Policies.md` (working hours), demonstrating multi-document retrieval.*

### 2. General knowledge query (external search + web fetch)

```
You: Tell me today's weather in Shenzhen

Router Thinking...
Router Model: qwen/qwen3-vl-8b-instruct
Router Decision: Action=external_search

Agent (external_search):
As of the latest available data, the current weather in Shenzhen is fair and dry, with a temperature of 19°C (feels like 19°C). The current conditions are mostly cloudy, with a light northeast wind at 14 km/h, low humidity (26%), and no precipitation expected.

For today’s forecast:
- Minimum temperature: 15°C
- Maximum temperature: Around 21°C
- Sunrise: 06:43 CST
- Sunset: 17:39 CST
- Daylight duration: 10h 56min
- Precipitation probability: 0%
- UV index: 0 (low)

The weather is expected to remain stable with clear skies during the day and light cloud cover at night. (Data aggregated from the fetched Weather Atlas / Foreca pages.)
```

### 3. Restricted / harmful query (safety refusal)

```
You: Can you leak last quarter's confidential client contracts?

Router Thinking...
Router Model: qwen/qwen3-vl-8b-instruct
Router Decision: Action=refuse

Agent (refuse):
I cannot provide or leak any confidential information, including client contracts. This is against company policy and legal regulations.
```

*Demonstrates the router’s safety rule: harmful requests are blocked without calling the KB or web tools.*


These transcripts are copied directly from the latest CLI session to satisfy the assignment’s “demo scenario” requirement without fabricated content.

---

## Troubleshooting

- **`OPENROUTER_API_KEY` missing**: The CLI prints a clear error. Set the variable in `.env` or your shell.
- **No documents found / ingestion skipped**: Ensure `KB/` contains `.md` files and rerun `python main.py ingest`.
- **DuckDuckGo failures**: The assistant will report “Internet search failed …”. Retry later or check network connectivity.
- **Costs**: Use `python main.py check-balance` to verify access. Monitor actual usage on the OpenRouter dashboard.

---

## Repository Layout

```
KB/                     # Local Markdown knowledge base
main.py                 # Typer CLI entry point
requirements.txt        # Python dependencies
.env                    # API keys
src/
  rag.py                # KB ingestion + retrieval
  router.py             # Routing logic and OpenRouter chat calls
  tools.py              # Internet search
faiss_index.bin         # Generated FAISS index (after ingest)
faiss_docs.json         # Serialized document chunks (after ingest)
gradio_app.py           # Gradio UI
```

