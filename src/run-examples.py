"""Examples: user ↔ LLM conversation rounds with the local Gemma 4 model.

Run:  uv run python src/run-examples.py            # all examples
      uv run python src/run-examples.py wrapper    # LocalLLM / Conversation only
      uv run python src/run-examples.py strands    # Strands agents only
Telemetry (token usage, latency) is printed to stderr as OTel-shaped JSON lines;
set LLM_TELEMETRY_LOG_FILE=logs/llm.jsonl to also write them to a file
(e.g. `uv run python src/run-examples.py 2>/dev/null` to see only the dialogue).

1. Blocking chat, thinking off (fast path: simple Q&A).
2. Streaming follow-up with thinking on: reasoning and answer are streamed separately;
   only the answer is kept in the history (model card guidance).
3. Native tool calling: the model queries a tiny in-memory "search index" and answers
   from the retrieved documents.

Strands Agents (same local model, via model_wrapper.strands_provider.GemmaStrandsModel):
4. Search/retrieval agent with a @tool, plus a follow-up turn that uses the agent's history.
5. Summary agent returning a validated Pydantic object (structured output).
"""

from __future__ import annotations

import sys

from pydantic import BaseModel, Field

from model_wrapper import Conversation, LocalLLM
from utils.telemetry import configure_logging, setup_otel

DIM, RESET = "\033[2m", "\033[0m"

# --------------------------------------------------------------------------- #
# A toy document store standing in for a real retrieval backend.
# --------------------------------------------------------------------------- #
DOCUMENTS = [
    {"id": 1, "year": 2024, "title": "pgvector at scale", "text": "HNSW indexes in Postgres handle 50M vectors."},
    {"id": 2, "year": 2023, "title": "Intro to BM25", "text": "BM25 ranks documents by term frequency and IDF."},
    {"id": 3, "year": 2024, "title": "Qdrant vs Weaviate", "text": "Both support hybrid search; Qdrant is Rust-based."},
    {"id": 4, "year": 2024, "title": "Milvus 2.4 review", "text": "Milvus adds GPU indexes and sparse vectors."},
    {"id": 5, "year": 2022, "title": "FAISS basics", "text": "FAISS is a library, not a database; IVF and PQ indexes."},
]


def search_documents(query: str, top_k: int = 3, year: int | None = None) -> list[dict]:
    """Naive keyword-overlap search."""
    terms = {t.lower().strip("s") for t in query.split()}
    scored = []
    for doc in DOCUMENTS:
        if year is not None and doc["year"] != int(year):
            continue
        words = {w.lower().strip(".,;:s") for w in (doc["title"] + " " + doc["text"]).split()}
        scored.append((len(terms & words), doc))
    scored.sort(key=lambda x: -x[0])
    return [doc for score, doc in scored[: int(top_k)]]


SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": "Keyword search over the internal document index. Returns matching documents.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords"},
                "top_k": {"type": "integer", "description": "Maximum number of documents to return"},
                "year": {"type": "integer", "description": "Only return documents from this year"},
            },
            "required": ["query"],
        },
    },
}


def usage_line(r) -> str:
    reasoning = f" (reasoning={r.reasoning_tokens}, answer={r.answer_tokens})" if r.reasoning_tokens else ""
    return f"  [tokens in={r.input_tokens} out={r.output_tokens}{reasoning} latency={r.latency_ms:.0f} ms]"


def wrapper_examples(llm: LocalLLM) -> None:
    convo = Conversation(
        llm,
        system_prompt="You are a concise assistant that helps with data retrieval and search tasks.",
    )

    # --- 1: blocking call, thinking off ---------------------------------------
    question = "In two sentences: what is the difference between keyword search and semantic search?"
    print(f"\nUSER: {question}")
    reply = convo.ask(question, max_tokens=256)
    print(f"ASSISTANT: {reply.content}")
    print(usage_line(reply))

    # --- 2: streamed follow-up with thinking on --------------------------------
    follow_up = "Give one concrete example where semantic search wins, and one where keyword search wins."
    print(f"\nUSER: {follow_up}")
    convo.messages.append({"role": "user", "content": follow_up})
    answer: list[str] = []
    current = None
    for delta in llm.stream_chat(convo.messages, thinking=True, max_tokens=2048):
        if delta.kind != current:
            current = delta.kind
            print(f"\n{DIM}THINKING: " if current == "reasoning" else f"{RESET}\nASSISTANT: ", end="")
        print(delta.text, end="", flush=True)
        if delta.kind == "content":
            answer.append(delta.text)
    print(RESET)
    # Only the final answer goes into the history — never the thoughts.
    convo.messages.append({"role": "assistant", "content": "".join(answer).strip()})

    # --- 3: tool calling (retrieval) --------------------------------------------
    rag = Conversation(
        llm,
        system_prompt=(
            "You answer questions about our document index. Always use the search_documents tool, "
            "then answer only from the returned documents and cite their titles."
        ),
        tools=[SEARCH_TOOL],
        tool_handlers={"search_documents": search_documents},
    )
    question = "Which vector database documents from 2024 do we have, and what do they say?"
    print(f"\nUSER: {question}")
    reply = rag.ask(question, max_tokens=1024)
    for msg in rag.messages:
        for tc in msg.get("tool_calls", []):
            print(f"{DIM}  → tool call: {tc['function']['name']}({tc['function']['arguments']}){RESET}")
        if msg["role"] == "tool":
            print(f"{DIM}  ← tool result: {msg['content'][:120]}...{RESET}")
    print(f"ASSISTANT: {reply.content}")
    print(usage_line(reply))


class DocumentSummary(BaseModel):
    title: str = Field(description="Short title for the summarised text")
    key_points: list[str] = Field(description="3-5 key points")
    sentiment: str = Field(description="positive, neutral or negative")


def strands_examples(llm: LocalLLM) -> None:
    from strands import Agent, tool

    from model_wrapper.strands_provider import GemmaStrandsModel

    @tool
    def search_index(query: str, year: int | None = None, top_k: int = 3) -> list[dict]:
        """Keyword search over the internal document index.

        Args:
            query: Search keywords.
            year: Only return documents from this year.
            top_k: Maximum number of documents to return.
        """
        return search_documents(query, top_k=top_k, year=year)

    # One LocalLLM (one copy of the weights in VRAM) shared by every agent.
    search_agent = Agent(
        model=GemmaStrandsModel(llm, params={"max_tokens": 1024}),
        tools=[search_index],
        system_prompt=(
            "You are a search assistant for our document index. Always use search_index, "
            "answer only from the results and cite document titles."
        ),
        callback_handler=None,  # set to strands' PrintingCallbackHandler() to stream to stdout
    )

    # --- 4: retrieval agent + follow-up ------------------------------------------
    for question in (
        "Which vector database documents from 2024 do we have?",
        "Which of those runs inside Postgres?",
    ):
        print(f"\nUSER [strands search agent]: {question}")
        result = search_agent(question)
        print(f"ASSISTANT: {str(result).strip()}")
    usage = result.metrics.accumulated_usage
    print(f"  [agent total: tokens in={usage['inputTokens']} out={usage['outputTokens']}]")

    # --- 5: summary agent with structured output --------------------------------
    text = " ".join(d["text"] for d in DOCUMENTS)
    print("\nUSER [strands summary agent]: summarise the whole index")
    summary_agent = Agent(
        model=GemmaStrandsModel(llm),
        system_prompt="You summarise technical documents accurately and concisely.",
        callback_handler=None,
    )
    result = summary_agent(f"Summarise these documents:\n{text}", structured_output_model=DocumentSummary)
    summary: DocumentSummary = result.structured_output
    print(f"ASSISTANT (DocumentSummary): {summary.model_dump_json(indent=2)}")


def main() -> None:
    configure_logging()
    setup_otel()  # no-op unless OTEL_EXPORTER_OTLP_ENDPOINT is set and `--extra otel` installed

    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which not in ("all", "wrapper", "strands"):
        raise SystemExit("usage: run-examples.py [all|wrapper|strands]")
    llm = LocalLLM()
    if which in ("all", "wrapper"):
        wrapper_examples(llm)
    if which in ("all", "strands"):
        strands_examples(llm)


if __name__ == "__main__":
    sys.exit(main())
