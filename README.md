# data-retrieval-components

Local LLM building blocks for data retrieval and search, running **Gemma 4 12B (QAT Q4_0, GGUF)**
on-device through [llama.cpp](https://github.com/ggml-org/llama.cpp) via `llama-cpp-python`.

```
src/
├── model_wrapper/        # LocalLLM, ModelConfig, SamplingParams, Conversation
│   ├── llm.py
│   ├── gemma_format.py   # parses Gemma 4 output: thinking channel + native tool calls
│   └── strands_provider.py  # GemmaStrandsModel: Strands Agents provider (in-process, offline)
├── utils/
│   └── telemetry.py      # token usage + latency, OTel-compatible JSON logs / spans / metrics
└── run-examples.py       # user ↔ LLM conversation round example
data/models/              # GGUF weights (git-ignored)
```

## Model download

Weights are not committed (`data/models/*` is in `.gitignore`). Download them from
[google/gemma-4-12B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf):

```bash
mkdir -p data/models && cd data/models

REV=c8a3b77b434239e95d71f989c8969b7ae78d266b
BASE=https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/resolve/$REV

# Language model (~7 GB)
curl -L -o gemma-4-12b-it-qat-q4_0.gguf        "$BASE/gemma-4-12b-it-qat-q4_0.gguf"
# Vision projector (only needed for image input; not used by the text wrapper yet)
curl -L -o mmproj-gemma-4-12b-it-qat-q4_0.gguf "$BASE/mmproj-gemma-4-12b-it-qat-q4_0.gguf"
cd -
```

If the repo is gated, accept the license on Hugging Face and add
`-H "Authorization: Bearer $HF_TOKEN"` to the `curl` commands.

Verify the downloads are real GGUF files (not an HTML error page) — both must print `GGUF`:

```bash
head -c 4 data/models/gemma-4-12b-it-qat-q4_0.gguf; echo
head -c 4 data/models/mmproj-gemma-4-12b-it-qat-q4_0.gguf; echo
```

## Environment setup (uv)

Install [uv](https://docs.astral.sh/uv/) if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the virtual environment and install dependencies:

```bash
uv venv --python 3.12          # creates .venv/
```

**GPU (NVIDIA CUDA) build** — recommended; compiles llama.cpp with CUDA (takes a few minutes):

```bash
export PATH=/usr/local/cuda/bin:$PATH
CMAKE_ARGS="-DGGML_CUDA=on" uv sync --extra otel
```

**CPU-only build:**

```bash
uv sync --extra otel
```

`--extra otel` adds the optional OpenTelemetry SDK + OTLP exporter; omit it if you only want JSON logs.
To force a rebuild of `llama-cpp-python` (e.g. after switching CPU → GPU):
`CMAKE_ARGS="-DGGML_CUDA=on" uv sync --extra otel --reinstall-package llama-cpp-python`.

## Run the example

```bash
uv run python src/run-examples.py
```

Configuration via environment variables:

| Variable                       | Default                                     | Meaning                                  |
|--------------------------------|---------------------------------------------|------------------------------------------|
| `LLM_MODEL_PATH`               | `data/models/gemma-4-12b-it-qat-q4_0.gguf`  | GGUF file to load                        |
| `LLM_N_CTX`                    | `8192`                                      | Context window                           |
| `LLM_N_GPU_LAYERS`             | `-1` (all)                                  | Layers offloaded to GPU (`0` = CPU only) |
| `LLM_N_THREADS`                | auto                                        | CPU threads                              |
| `LLM_VERBOSE`                  | `0`                                         | `1` = llama.cpp native logging           |
| `LOG_LEVEL`                    | `INFO`                                      | Telemetry log level                      |
| `LLM_TELEMETRY_LOG_FILE`       | unset                                       | Also write JSON logs to this file        |
| `OTEL_SERVICE_NAME`            | `data-retrieval-components`                 | `service.name` resource attribute        |
| `OTEL_EXPORTER_OTLP_ENDPOINT`  | unset                                       | e.g. `http://localhost:4317` → enables OTLP export |

Run one group only with `uv run python src/run-examples.py wrapper` or `... strands`.

The wrapper examples run three rounds: (1) a blocking answer, (2) a streamed follow-up with thinking
on, and (3) a tool-calling retrieval round against a toy in-memory index.
Use `2>/dev/null` to hide the telemetry lines and see only the dialogue.

## Usage

```python
from model_wrapper import Conversation, LocalLLM

llm = LocalLLM()
convo = Conversation(llm, system_prompt="You are a helpful search assistant.")
reply = convo.ask("What is BM25?", max_tokens=200)
print(reply.content, reply.input_tokens, reply.output_tokens, reply.latency_ms)
```

### Sampling defaults

Sampling follows the [model card](https://huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf):
`temperature=1.0, top_p=0.95, top_k=64`. The values are read from the GGUF metadata
(`general.sampling.*`) when the model loads (`llm.sampling`). `min_p` is set to `0` because
llama-cpp-python defaults to `0.05`. You can override any of them per call:

```python
llm.chat(messages, temperature=0.2)   # e.g. more deterministic extraction
```

### Thinking mode

Gemma 4 is a reasoning model. Thinking is **off by default** because it costs several times
more output tokens. Turn it on per call or per conversation:

```python
r = llm.chat(messages, thinking=True, max_tokens=2048)   # reasoning counts against max_tokens
r.reasoning          # the model's thoughts (None when off)
r.content            # final answer only
r.reasoning_tokens, r.answer_tokens

Conversation(llm, system_prompt="...", thinking=True)
```

- This uses the chat template's `enable_thinking` flag. Putting `<|think|>` in the system prompt
  does **not** work with this GGUF, because the template pre-fills an empty thought block unless
  `enable_thinking` is set.
- `Conversation` stores only the final answer in the history, as the card requires. The
  exception is tool-call turns, where the reasoning is kept.

Streaming yields `OutputDelta` objects so reasoning and answer can be shown separately:

```python
for d in llm.stream_chat(messages, thinking=True):
    if d.kind == "reasoning": ...      # thought text
    elif d.kind == "content": ...      # answer text
    elif d.kind == "tool_call": d.tool_call
```

### Tool calling (retrieval)

Pass OpenAI-style tool schemas. `gemma_format.py` parses the model's native
`<|tool_call>call:name{...}<tool_call|>` output into `ToolCall(name, arguments, id)`.
If you give `Conversation` Python handlers, it runs the tool loop for you:

```python
def search_documents(query: str, top_k: int = 3) -> list[dict]: ...

rag = Conversation(
    llm,
    system_prompt="Use search_documents, answer only from the results.",
    tools=[{"type": "function", "function": {
        "name": "search_documents",
        "description": "Search the document index.",
        "parameters": {"type": "object",
                       "properties": {"query": {"type": "string"}, "top_k": {"type": "integer"}},
                       "required": ["query"]}}}],
    tool_handlers={"search_documents": search_documents},
)
reply = rag.ask("What do we have on vector databases?")   # call → execute → answer
```

- The loop stops after `max_tool_rounds` (default 5). The final round is sent without tools, so
  the model has to answer in text.
- Tool errors and unknown tools are sent back to the model as `{"error": ...}` instead of raising.
- To handle tool calls yourself, leave out `tool_handlers`. Then read `reply.tool_calls`, call
  `rag.add_tool_result(call, result)`, and call `rag.resume()`.
- `tool_choice="none"` disables tools for a call. Forcing a specific tool isn't supported:
  llama-cpp-python would constrain the output to JSON, which conflicts with Gemma's native format.

## Strands Agents

`GemmaStrandsModel` connects [Strands Agents](https://strandsagents.com) to the local model.
It runs in-process, with no HTTP server and no network access, and uses the same Gemma 4
handling as `LocalLLM`: chat template, thinking switch, tool-call parsing and telemetry.

```python
from strands import Agent, tool
from model_wrapper import LocalLLM
from model_wrapper.strands_provider import GemmaStrandsModel

@tool
def search_index(query: str, year: int | None = None, top_k: int = 3) -> list[dict]:
    """Search the document index.

    Args:
        query: Search keywords.
        year: Only documents from this year.
        top_k: Maximum number of results.
    """
    ...

llm = LocalLLM()   # load the weights once and share them between agents

search_agent = Agent(model=GemmaStrandsModel(llm), tools=[search_index],
                     system_prompt="Use search_index and cite titles.")
chat_agent = Agent(model=GemmaStrandsModel(llm, thinking=True, params={"max_tokens": 2048}))
summary_agent = Agent(model=GemmaStrandsModel(llm, params={"temperature": 0.3}))

search_agent("Which 2024 docs cover vector databases?")
result = summary_agent("Summarise: ...", structured_output_model=MyPydanticModel)
result.structured_output
```

Provider config (passed to the constructor or `update_config()`):

| Key | Default | Meaning |
|---|---|---|
| `thinking` | `False` | Gemma 4 thinking mode for this agent's requests (streamed as Strands `reasoningContent`) |
| `params` | `{"max_tokens": 1024}` | `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty` (unset values use the model-card defaults) |
| `model_id` | GGUF file stem | Name Strands reports for the model |
| `context_window_limit` | `LLM_N_CTX` | Used by Strands conversation managers |

How it works:
- **Message conversion:** Strands messages are mapped to the OpenAI-style format the Gemma
  template expects. `toolUse` becomes `tool_calls`, and `toolResult` becomes a `role: tool`
  message. Reasoning is kept only on tool-call turns, as the model card requires.
- **Tool schemas:** Pydantic/`@tool` schemas are flattened for Gemma's declaration format.
  `Optional[X]` becomes `X` with `nullable`, and `$ref` references are inlined.
- **Forced tool choice:** Strands' "must call a tool" and "must call tool X" settings (used for
  `structured_output_model`) are done with a system-prompt instruction. A grammar would clash
  with Gemma's tool-call format.
- **Legacy `agent.structured_output()`:** this uses a llama.cpp JSON-schema grammar instead.
- **Blocking work:** generation runs in a worker thread, so Strands' async loop isn't blocked,
  and it honours Strands' `cancel_signal`.
- **Shared model:** agents that share one `LocalLLM` take turns, because a lock serialises
  generation. Requests are processed one at a time, not in parallel.
- **Text only:** image, document and audio content blocks are skipped with a warning. Image
  input needs the mmproj file and isn't wired up yet.

Telemetry: the wrapper's JSON logs and spans (see below) are still emitted for every model
call and tool run. Strands adds its own OpenTelemetry traces for agent cycles and tool calls,
and both export through the same OTel SDK set up by `setup_otel()`.

## Telemetry

Every model load and chat call emits one structured JSON line (stderr, optionally a file) in the
[OpenTelemetry Logs Data Model](https://opentelemetry.io/docs/specs/otel/logs/data-model/) shape,
using [GenAI semantic convention](https://opentelemetry.io/docs/specs/semconv/gen-ai/) attribute names:

```json
{
  "timestamp": "2026-12-30T12:00:00.123456+00:00",
  "time_unix_nano": 1798632000123456000,
  "severity_text": "INFO",
  "severity_number": 9,
  "body": "gen_ai.chat completed",
  "trace_id": "4bf92f3577b34da6a3ce929d0e0e4736",
  "span_id": "00f067aa0ba902b7",
  "attributes": {
    "gen_ai.system": "llama.cpp",
    "gen_ai.operation.name": "chat",
    "gen_ai.request.model": "gemma-4-12b-it-qat-q4_0",
    "gen_ai.request.max_tokens": 256,
    "gen_ai.request.temperature": 0.3,
    "gen_ai.response.finish_reasons": ["stop"],
    "gen_ai.usage.input_tokens": 42,
    "gen_ai.usage.output_tokens": 57,
    "llm.usage.total_tokens": 99,
    "llm.latency_ms": 1830.4,
    "llm.time_to_first_token_ms": 210.7,
    "llm.output_tokens_per_second": 35.2,
    "event.name": "gen_ai.client.chat"
  },
  "resource": {"service.name": "data-retrieval-components", "host.name": "...", "process.pid": 1234},
  "instrumentation_scope": {"name": "llm.telemetry"}
}
```

Extra attributes added by the wrapper:

| Attribute | When |
|---|---|
| `gen_ai.request.top_k`, `gen_ai.request.min_p`, … | every chat call (the sampling actually used) |
| `llm.request.thinking` | every chat call |
| `llm.usage.reasoning_tokens`, `llm.usage.answer_tokens` | the model produced reasoning |
| `llm.request.tool_names`, `llm.response.tool_calls` | tools offered / called (`finish_reasons` = `["tool_calls"]`) |
| `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.tool.call.id` | each tool execution in `Conversation` |
| `llm.sampling_defaults` | model load |
| `llm.response.cancelled` | the consumer stopped a stream early |

The `llm.*` names are project-specific, because the OTel GenAI conventions don't define them yet.

- **Collector-ready:** ship the JSONL file with the OTel Collector `filelog` receiver + `json_parser`,
  or with Fluent Bit / Vector / Loki.
- **Native OTel:** with `--extra otel` and `OTEL_EXPORTER_OTLP_ENDPOINT` set, `setup_otel()` also
  exports a span per call plus the semconv histograms `gen_ai.client.token.usage` and
  `gen_ai.client.operation.duration` over OTLP/gRPC; log lines then carry the real trace/span ids.
- Instrument any other call with the context manager:

  ```python
  from utils.telemetry import track_llm_call
  with track_llm_call("embeddings", model="my-embedder") as rec:
      vecs = embed(texts)
      rec.input_tokens = n_tokens
  ```
