"""Thin wrapper around a local Gemma 4 GGUF model (llama.cpp) with built-in telemetry.

Follows the model card's best practices:
* sampling defaults come from the GGUF metadata (card: temperature=1.0, top_p=0.95, top_k=64);
* thinking mode is toggled with the chat template's ``enable_thinking`` flag, and the
  reasoning is split from the answer and kept out of the conversation history
  (except on tool-call turns, where the card says it must be preserved);
* native function calling via ``tools=`` (OpenAI-style tool schemas).
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Literal

from model_wrapper.gemma_format import OutputDelta, OutputSplitter, ToolCall, split_output
from utils.telemetry import track_llm_call

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "data" / "models" / "gemma-4-12b-it-qat-q4_0.gguf"

# A message is an OpenAI-style dict: {"role": "system"|"user"|"assistant"|"tool", "content": ...}
# plus optional "tool_calls" / "tool_call_id" / "reasoning".
Message = dict[str, Any]
Tool = dict[str, Any]
ToolChoice = Literal["auto", "none"]


@dataclass
class ModelConfig:
    """Runtime settings. Every field can be overridden with an ``LLM_*`` env var."""

    model_path: Path = field(default_factory=lambda: Path(os.getenv("LLM_MODEL_PATH", DEFAULT_MODEL_PATH)))
    n_ctx: int = field(default_factory=lambda: int(os.getenv("LLM_N_CTX", "8192")))
    # -1 = offload all layers to the GPU (12B Q4_0 ≈ 7 GB fits a 12 GB card); 0 = CPU only.
    n_gpu_layers: int = field(default_factory=lambda: int(os.getenv("LLM_N_GPU_LAYERS", "-1")))
    n_threads: int | None = field(default_factory=lambda: int(v) if (v := os.getenv("LLM_N_THREADS")) else None)
    seed: int = field(default_factory=lambda: int(os.getenv("LLM_SEED", "-1")))
    verbose: bool = field(default_factory=lambda: os.getenv("LLM_VERBOSE", "0") == "1")

    @property
    def model_name(self) -> str:
        return self.model_path.stem


@dataclass
class SamplingParams:
    """Defaults = Gemma 4 model card; overwritten by the GGUF ``general.sampling.*`` metadata."""

    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.0  # llama-cpp-python defaults to 0.05; the card's setup implies no min-p
    repeat_penalty: float = 1.0

    @classmethod
    def from_gguf_metadata(cls, metadata: dict[str, str]) -> "SamplingParams":
        p = cls()
        if (v := metadata.get("general.sampling.temp")) is not None:
            p.temperature = float(v)
        if (v := metadata.get("general.sampling.top_p")) is not None:
            p.top_p = float(v)
        if (v := metadata.get("general.sampling.top_k")) is not None:
            p.top_k = int(float(v))
        return p

    def merged(self, **overrides: Any) -> dict[str, Any]:
        return {**asdict(self), **{k: v for k, v in overrides.items() if v is not None}}


@dataclass
class ChatResponse:
    content: str
    reasoning: str | None
    tool_calls: list[ToolCall]
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    latency_ms: float | None
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def answer_tokens(self) -> int | None:
        if self.output_tokens is None:
            return None
        return self.output_tokens - (self.reasoning_tokens or 0)

    def to_history_message(self) -> Message:
        """Assistant message for the conversation history (card: no thoughts in history,
        except on tool-call turns)."""
        msg: Message = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            msg["tool_calls"] = [tc.to_message_dict() for tc in self.tool_calls]
            if self.reasoning:
                msg["reasoning"] = self.reasoning
        return msg


@dataclass
class StreamStats:
    """Filled in by :meth:`LocalLLM.stream_chat` when the stream completes."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    finish_reason: str | None = None
    latency_ms: float | None = None
    time_to_first_token_ms: float | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)


class LocalLLM:
    """Chat-completion interface over a llama.cpp GGUF model.

    The model is loaded lazily on first use. Every call is wrapped in
    :func:`utils.telemetry.track_llm_call`, which logs token usage and latency.
    """

    def __init__(self, config: ModelConfig | None = None) -> None:
        self.config = config or ModelConfig()
        self._llm = None
        self._handler = None
        self.sampling = SamplingParams()
        # llama.cpp contexts are not thread-safe; several agents may share one LocalLLM.
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ #
    def load(self):
        with self._lock:
            return self._load()

    def _load(self):
        if self._llm is None:
            if not self.config.model_path.is_file():
                raise FileNotFoundError(
                    f"Model not found at {self.config.model_path}. See README.md → 'Model download'."
                )
            from llama_cpp import Llama, llama_chat_format  # lazy: heavy native import

            with track_llm_call("load_model", self.config.model_name) as rec:
                llm = Llama(
                    model_path=str(self.config.model_path),
                    n_ctx=self.config.n_ctx,
                    n_gpu_layers=self.config.n_gpu_layers,
                    n_threads=self.config.n_threads,
                    seed=self.config.seed,
                    verbose=self.config.verbose,
                )
                self.sampling = SamplingParams.from_gguf_metadata(llm.metadata)
                # Call the chat handler directly: Llama.create_chat_completion() does not
                # forward extra template variables such as `enable_thinking`.
                self._handler = (
                    llm.chat_handler
                    or llm._chat_handlers.get(llm.chat_format)
                    or llama_chat_format.get_chat_completion_handler(llm.chat_format)
                )
                self._llm = llm
                rec.extra.update(
                    {
                        "llm.n_ctx": self.config.n_ctx,
                        "llm.n_gpu_layers": self.config.n_gpu_layers,
                        "llm.chat_format": llm.chat_format,
                        "llm.sampling_defaults": json.dumps(asdict(self.sampling)),
                    }
                )
        return self._llm

    def count_tokens(self, text: str) -> int:
        return len(self.load().tokenize(text.encode("utf-8"), add_bos=False, special=True))

    # ------------------------------------------------------------------ #
    def _prepare(
        self,
        max_tokens: int,
        thinking: bool,
        tools: list[Tool] | None,
        tool_choice: ToolChoice,
        sampling: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Return (handler kwargs, request params for telemetry, extra telemetry attrs)."""
        self.load()
        params = {"max_tokens": max_tokens, **self.sampling.merged(**sampling)}
        use_tools = tools if tools and tool_choice != "none" else None
        handler_kwargs = {**params, "enable_thinking": thinking, "tools": use_tools}
        extra = {"llm.request.thinking": thinking}
        if use_tools:
            extra["llm.request.tool_names"] = [t["function"]["name"] for t in use_tools]
        return handler_kwargs, params, extra

    def _record_output(self, rec, splitter: OutputSplitter) -> int | None:
        # The model emits an empty "<|channel>thought\n<channel|>" even with thinking off
        # (e.g. after a tool result); only count real reasoning.
        reasoning_tokens = (
            sum(self.count_tokens(seg) for seg in splitter.raw_reasoning_segments)
            if splitter.reasoning.strip()
            else None
        )
        if reasoning_tokens is not None:
            rec.extra["llm.usage.reasoning_tokens"] = reasoning_tokens
            if rec.output_tokens is not None:
                rec.extra["llm.usage.answer_tokens"] = max(rec.output_tokens - reasoning_tokens, 0)
        if splitter.tool_calls:
            rec.extra["llm.response.tool_calls"] = [tc.name for tc in splitter.tool_calls]
            rec.finish_reasons = ["tool_calls"]
        return reasoning_tokens

    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 1024,
        thinking: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice = "auto",
        response_format: dict[str, Any] | None = None,
        **sampling: Any,
    ) -> ChatResponse:
        """Blocking chat completion.

        ``sampling`` may override ``temperature``, ``top_p``, ``top_k``, ``min_p``,
        ``repeat_penalty``; unset values use the GGUF/model-card defaults.
        With ``thinking=True`` allow a larger ``max_tokens``: reasoning counts against it.
        ``response_format={"type": "json_object", "schema": {...}}`` constrains the output
        to JSON (via a llama.cpp grammar).
        """
        handler_kwargs, params, extra = self._prepare(max_tokens, thinking, tools, tool_choice, sampling)
        if response_format:
            handler_kwargs["response_format"] = response_format
            extra["llm.request.response_format"] = response_format.get("type")
        with self._lock, track_llm_call("chat", self.config.model_name, params) as rec:
            rec.extra.update(extra)
            out = self._handler(llama=self._llm, messages=messages, **handler_kwargs)
            usage = out.get("usage") or {}
            choice = out["choices"][0]
            rec.response_id = out.get("id")
            rec.input_tokens = usage.get("prompt_tokens")
            rec.output_tokens = usage.get("completion_tokens")
            if choice.get("finish_reason"):
                rec.finish_reasons = [choice["finish_reason"]]
            parsed = split_output(choice["message"].get("content") or "")
            reasoning_tokens = self._record_output(rec, parsed)
        return ChatResponse(
            content=parsed.content,
            reasoning=parsed.reasoning or None,
            tool_calls=parsed.tool_calls,
            finish_reason=rec.finish_reasons[0] if rec.finish_reasons else None,
            input_tokens=rec.input_tokens,
            output_tokens=rec.output_tokens,
            reasoning_tokens=reasoning_tokens,
            latency_ms=rec.latency_ms,
            raw=out,
        )

    def stream_chat(
        self,
        messages: list[Message],
        *,
        max_tokens: int = 1024,
        thinking: bool = False,
        tools: list[Tool] | None = None,
        tool_choice: ToolChoice = "auto",
        stats: StreamStats | None = None,
        **sampling: Any,
    ) -> Iterator[OutputDelta]:
        """Streaming chat completion.

        Yields :class:`OutputDelta` items with ``kind`` = ``"reasoning"``, ``"content"`` or
        ``"tool_call"``. Telemetry includes time-to-first-token. Pass a :class:`StreamStats`
        to receive token usage / latency once the stream is exhausted.
        """
        handler_kwargs, params, extra = self._prepare(max_tokens, thinking, tools, tool_choice, sampling)
        with self._lock, track_llm_call("chat", self.config.model_name, {**params, "stream": True}) as rec:
            rec.extra.update(extra)
            splitter = OutputSplitter()
            n_chunks = 0
            for chunk in self._handler(llama=self._llm, messages=messages, stream=True, **handler_kwargs):
                choice = chunk["choices"][0]
                if choice.get("finish_reason"):
                    rec.finish_reasons = [choice["finish_reason"]]
                text = choice.get("delta", {}).get("content")
                if not text:
                    continue
                rec.mark_first_token()
                n_chunks += 1
                yield from splitter.feed(text)
            yield from splitter.finish()
            # llama.cpp emits one chunk per generated token; streaming responses carry no
            # usage block, so derive it from the context size after generation.
            rec.output_tokens = n_chunks
            rec.input_tokens = max(self._llm.n_tokens - n_chunks, 0)
            reasoning_tokens = self._record_output(rec, splitter)
            if stats is not None:
                rec.end_ns = time.perf_counter_ns()  # provisional; telemetry overwrites on exit
                stats.input_tokens = rec.input_tokens
                stats.output_tokens = rec.output_tokens
                stats.reasoning_tokens = reasoning_tokens
                stats.finish_reason = rec.finish_reasons[0] if rec.finish_reasons else None
                stats.latency_ms = rec.latency_ms
                stats.time_to_first_token_ms = rec.time_to_first_token_ms
                stats.tool_calls = list(splitter.tool_calls)


ToolHandler = Callable[..., Any]


class Conversation:
    """Multi-turn user ↔ assistant history with an optional automatic tool loop.

    If ``tool_handlers`` maps tool names to Python callables, :meth:`ask` executes the
    model's tool calls, feeds the results back, and repeats until the model answers
    (or ``max_tool_rounds`` is reached).
    """

    def __init__(
        self,
        llm: LocalLLM,
        system_prompt: str | None = None,
        *,
        tools: list[Tool] | None = None,
        tool_handlers: dict[str, ToolHandler] | None = None,
        thinking: bool = False,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.tool_handlers = tool_handlers or {}
        self.thinking = thinking
        self.messages: list[Message] = []
        if system_prompt:
            self.messages.append({"role": "system", "content": system_prompt})

    def ask(self, user_message: str, *, max_tool_rounds: int = 5, **gen_kwargs: Any) -> ChatResponse:
        self.messages.append({"role": "user", "content": user_message})
        return self.resume(max_tool_rounds=max_tool_rounds, **gen_kwargs)

    def resume(self, *, max_tool_rounds: int = 5, **gen_kwargs: Any) -> ChatResponse:
        """Generate the next assistant turn from the current history (runs the tool loop)."""
        gen_kwargs.setdefault("thinking", self.thinking)
        for round_ in range(max_tool_rounds + 1):
            # On the last round, withhold tools so the model must answer in text.
            tools = self.tools if round_ < max_tool_rounds else None
            response = self.llm.chat(self.messages, tools=tools, **gen_kwargs)
            self.messages.append(response.to_history_message())
            if not response.tool_calls or not self.tool_handlers:
                return response  # final answer, or tool calls the caller handles manually
            for call in response.tool_calls:
                self.add_tool_result(call, self._run_tool(call))
        return response

    def add_tool_result(self, call: ToolCall, result: Any) -> None:
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        self.messages.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": content})

    def _run_tool(self, call: ToolCall) -> Any:
        handler = self.tool_handlers.get(call.name)
        with track_llm_call("execute_tool", self.llm.config.model_name) as rec:
            rec.extra.update({"gen_ai.tool.name": call.name, "gen_ai.tool.call.id": call.id})
            if handler is None:
                rec.extra["error.type"] = "unknown_tool"
                return {"error": f"Unknown tool: {call.name}"}
            try:
                return handler(**call.arguments)
            except Exception as exc:  # report the failure to the model instead of crashing
                rec.extra["error.type"] = type(exc).__name__
                return {"error": f"{type(exc).__name__}: {exc}"}
