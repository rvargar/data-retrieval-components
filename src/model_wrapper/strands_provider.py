"""Strands Agents model provider backed by the in-process :class:`LocalLLM` (Gemma 4 GGUF).

    from strands import Agent
    from model_wrapper.strands_provider import GemmaStrandsModel

    model = GemmaStrandsModel()                       # loads data/models/gemma-4-12b-...gguf
    agent = Agent(model=model, tools=[...], system_prompt="...")
    agent("question")

Everything runs locally: no HTTP server and no network. It reuses the wrapper's Gemma 4 handling
(chat template, thinking on/off, native tool-call parsing) and its OTel-compatible telemetry.
One :class:`LocalLLM` can be shared by several agents (search, chat, summary);
generation is serialised by a lock inside ``LocalLLM``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import AsyncGenerator, AsyncIterable
from typing import Any, TypedDict, TypeVar, cast

from pydantic import BaseModel
from strands.models.model import BaseModelConfig, Model
from strands.types.content import ContentBlock, Messages, SystemContentBlock
from strands.types.streaming import StreamEvent
from strands.types.tools import ToolChoice, ToolSpec
from typing_extensions import Unpack, override

from model_wrapper.llm import LocalLLM, Message, StreamStats

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
_DONE = object()


class GemmaStrandsModel(Model):
    """Strands ``Model`` implementation for the local Gemma 4 model."""

    class GemmaConfig(BaseModelConfig, total=False):
        """Provider configuration.

        Attributes:
            model_id: Name reported to Strands (defaults to the GGUF file stem).
            thinking: Enable Gemma 4 thinking mode for every request of this model instance.
            params: Generation params passed to ``LocalLLM``: ``max_tokens``, ``temperature``,
                ``top_p``, ``top_k``, ``min_p``, ``repeat_penalty``. Unset = model-card defaults.
        """

        model_id: str
        thinking: bool
        params: dict[str, Any] | None

    def __init__(self, llm: LocalLLM | None = None, **model_config: Unpack[GemmaConfig]) -> None:
        self.llm = llm or LocalLLM()
        self.config: dict[str, Any] = {
            "model_id": self.llm.config.model_name,
            "thinking": False,
            "params": {"max_tokens": 1024},
            "context_window_limit": self.llm.config.n_ctx,
        }
        self.update_config(**model_config)

    # ------------------------------------------------------------------ #
    # Config
    # ------------------------------------------------------------------ #
    @override
    def update_config(self, **model_config: Unpack[GemmaConfig]) -> None:  # type: ignore[override]
        unknown = set(model_config) - set(self.GemmaConfig.__annotations__) - set(BaseModelConfig.__annotations__)
        if unknown:
            raise ValueError(f"Unknown GemmaStrandsModel config keys: {sorted(unknown)}")
        self.config.update(model_config)

    @override
    def get_config(self) -> GemmaConfig:
        return cast(GemmaStrandsModel.GemmaConfig, self.config)

    # ------------------------------------------------------------------ #
    # Request formatting: Strands → OpenAI-style messages for the Gemma chat template
    # ------------------------------------------------------------------ #
    @staticmethod
    def format_messages(
        messages: Messages,
        system_prompt: str | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
    ) -> list[Message]:
        out: list[Message] = []
        system_text = (
            "\n\n".join(block["text"] for block in system_prompt_content if "text" in block)
            if system_prompt_content
            else system_prompt
        )
        if system_text:
            out.append({"role": "system", "content": system_text})

        for message in messages:
            texts: list[str] = []
            reasoning: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[Message] = []
            for block in message["content"]:
                if "text" in block:
                    texts.append(block["text"])
                elif "toolUse" in block:
                    tu = block["toolUse"]
                    tool_calls.append(
                        {
                            "id": tu["toolUseId"],
                            "type": "function",
                            "function": {"name": tu["name"], "arguments": tu.get("input") or {}},
                        }
                    )
                elif "toolResult" in block:
                    tr = block["toolResult"]
                    tool_results.append(
                        {"role": "tool", "tool_call_id": tr["toolUseId"], "content": _tool_result_text(tr)}
                    )
                elif "reasoningContent" in block:
                    text = block["reasoningContent"].get("reasoningText", {}).get("text")
                    if text:
                        reasoning.append(text)
                else:
                    kind = next(iter(block), "unknown")
                    logger.warning("content block type %r is not supported by GemmaStrandsModel; skipped", kind)

            # Tool results come right after the assistant turn that requested them.
            out.extend(tool_results)
            if message["role"] == "assistant":
                msg: Message = {"role": "assistant", "content": "\n".join(texts)}
                if tool_calls:
                    msg["tool_calls"] = tool_calls
                    # Model card: keep thinking only on tool-call turns (template enforces this too).
                    if reasoning:
                        msg["reasoning"] = "\n".join(reasoning)
                if msg["content"] or tool_calls:
                    out.append(msg)
            elif texts:
                out.append({"role": "user", "content": "\n".join(texts)})
        return out

    @staticmethod
    def format_tools(tool_specs: list[ToolSpec] | None) -> list[dict[str, Any]] | None:
        if not tool_specs:
            return None
        return [
            {
                "type": "function",
                "function": {
                    "name": spec["name"],
                    "description": spec.get("description", ""),
                    "parameters": _simplify_schema(spec["inputSchema"]["json"]),
                },
            }
            for spec in tool_specs
        ]

    @staticmethod
    def _apply_tool_choice(
        tools: list[dict[str, Any]] | None, tool_choice: ToolChoice | None, messages: list[Message]
    ) -> list[dict[str, Any]] | None:
        """Emulate ``any`` / forced-tool choice with prompting (a llama.cpp grammar would
        conflict with Gemma's native tool-call syntax)."""
        if not tools or not tool_choice or "auto" in tool_choice:
            return tools
        if "tool" in tool_choice:
            name = tool_choice["tool"]["name"]
            tools = [t for t in tools if t["function"]["name"] == name] or tools
            instruction = f"You must respond by calling the `{name}` tool."
        else:  # "any"
            instruction = "You must respond by calling one of the available tools."
        if messages and messages[0]["role"] == "system":
            messages[0] = {**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}
        else:
            messages.insert(0, {"role": "system", "content": instruction})
        return tools

    # ------------------------------------------------------------------ #
    # Streaming
    # ------------------------------------------------------------------ #
    @override
    async def stream(  # type: ignore[override]
        self,
        messages: Messages,
        tool_specs: list[ToolSpec] | None = None,
        system_prompt: str | None = None,
        *,
        tool_choice: ToolChoice | None = None,
        system_prompt_content: list[SystemContentBlock] | None = None,
        cancel_signal: threading.Event | None = None,
        **kwargs: Any,
    ) -> AsyncIterable[StreamEvent]:
        chat_messages = self.format_messages(messages, system_prompt, system_prompt_content)
        tools = self._apply_tool_choice(self.format_tools(tool_specs), tool_choice, chat_messages)
        params = dict(self.config.get("params") or {})
        thinking = bool(self.config.get("thinking"))
        stats = StreamStats()

        def generate():
            return self.llm.stream_chat(chat_messages, tools=tools, thinking=thinking, stats=stats, **params)

        yield {"messageStart": {"role": "assistant"}}
        open_block: str | None = None  # "reasoning" | "text"
        n_tool_calls = 0
        async for delta in _iterate_in_thread(generate, cancel_signal):
            if delta.kind == "tool_call":
                if open_block:
                    yield {"contentBlockStop": {}}
                    open_block = None
                call = delta.tool_call
                n_tool_calls += 1
                yield {"contentBlockStart": {"start": {"toolUse": {"name": call.name, "toolUseId": call.id}}}}
                yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(call.arguments)}}}}
                yield {"contentBlockStop": {}}
                continue
            kind = "reasoning" if delta.kind == "reasoning" else "text"
            if kind != open_block:
                if open_block:
                    yield {"contentBlockStop": {}}
                yield {"contentBlockStart": {"start": {}}}
                open_block = kind
            if kind == "reasoning":
                yield {"contentBlockDelta": {"delta": {"reasoningContent": {"text": delta.text}}}}
            else:
                yield {"contentBlockDelta": {"delta": {"text": delta.text}}}
        if open_block:
            yield {"contentBlockStop": {}}

        if cancel_signal is not None and cancel_signal.is_set():
            stop_reason = "cancelled"
        elif n_tool_calls:
            stop_reason = "tool_use"
        elif stats.finish_reason == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        yield {"messageStop": {"stopReason": stop_reason}}

        input_tokens, output_tokens = stats.input_tokens or 0, stats.output_tokens or 0
        metrics: dict[str, int] = {"latencyMs": int(stats.latency_ms or 0)}
        if stats.time_to_first_token_ms is not None:
            metrics["timeToFirstByteMs"] = int(stats.time_to_first_token_ms)
        yield {
            "metadata": {
                "usage": {
                    "inputTokens": input_tokens,
                    "outputTokens": output_tokens,
                    "totalTokens": input_tokens + output_tokens,
                },
                "metrics": metrics,
            }
        }

    # ------------------------------------------------------------------ #
    # Structured output (legacy Agent.structured_output path)
    # ------------------------------------------------------------------ #
    @override
    async def structured_output(
        self, output_model: type[T], prompt: Messages, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncGenerator[dict[str, T | Any], None]:
        """JSON generation constrained by a llama.cpp grammar built from the Pydantic schema."""
        schema = output_model.model_json_schema()
        instruction = (
            "Respond only with a JSON object that matches this JSON schema:\n" + json.dumps(schema, ensure_ascii=False)
        )
        chat_messages = self.format_messages(
            prompt, f"{system_prompt}\n\n{instruction}" if system_prompt else instruction
        )
        params = dict(self.config.get("params") or {})
        response = await asyncio.to_thread(
            self.llm.chat,
            chat_messages,
            thinking=False,  # the grammar must apply to the answer, not to a thought block
            response_format={"type": "json_object", "schema": schema},
            **params,
        )
        yield {"output": output_model.model_validate_json(response.content)}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
async def _iterate_in_thread(make_iter, cancel_signal: threading.Event | None) -> AsyncIterable[Any]:
    """Run a blocking generator in a worker thread and consume it asynchronously."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    stop = threading.Event()

    def worker() -> None:
        try:
            gen = make_iter()
            try:
                for item in gen:
                    if stop.is_set() or (cancel_signal is not None and cancel_signal.is_set()):
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, item)
            finally:
                gen.close()
            loop.call_soon_threadsafe(queue.put_nowait, _DONE)
        except BaseException as exc:  # surface errors in the async consumer
            loop.call_soon_threadsafe(queue.put_nowait, exc)

    thread = threading.Thread(target=worker, name="gemma-strands-stream", daemon=True)
    thread.start()
    try:
        while True:
            item = await queue.get()
            if item is _DONE:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        await asyncio.to_thread(thread.join)


def _tool_result_text(tool_result: dict[str, Any]) -> str:
    parts: list[str] = []
    for block in tool_result.get("content", []):
        if "text" in block:
            parts.append(block["text"])
        elif "json" in block:
            parts.append(json.dumps(block["json"], ensure_ascii=False, default=str))
        else:
            logger.warning("tool result block %r is not supported; skipped", next(iter(block), "unknown"))
    text = "\n".join(parts)
    if tool_result.get("status") == "error":
        return json.dumps({"error": text}, ensure_ascii=False)
    return text


def _simplify_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Normalise a JSON schema for Gemma's tool-declaration template.

    The template understands ``type`` / ``properties`` / ``required`` / ``items`` / ``enum`` /
    ``nullable`` / ``description``. Pydantic emits ``anyOf: [{type: X}, {type: null}]`` for
    ``Optional[X]`` and ``$ref`` for nested models, so these are rewritten.
    """
    defs = schema.get("$defs", {}) or schema.get("definitions", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, list):
            return [resolve(n) for n in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            target = defs.get(node["$ref"].rsplit("/", 1)[-1], {})
            return resolve({**target, **{k: v for k, v in node.items() if k != "$ref"}})
        node = dict(node)
        for key in ("anyOf", "oneOf"):
            if key in node:
                raw = node.pop(key)
                options = [o for o in raw if o.get("type") != "null"]
                if options:  # Gemma declarations have no unions: keep the first non-null option
                    node = {**resolve(options[0]), **node}
                if len(options) < len(raw):
                    node["nullable"] = True
        node.pop("$defs", None)
        node.pop("definitions", None)
        node.pop("title", None)
        node.pop("additionalProperties", None)
        if "properties" in node:
            node["properties"] = {k: resolve(v) for k, v in node["properties"].items()}
        if "items" in node:
            node["items"] = resolve(node["items"])
        if "type" not in node and "properties" in node:
            node["type"] = "object"
        if "type" not in node:
            node["type"] = "string"
        if isinstance(node["type"], list):  # e.g. ["integer", "null"]
            types = [t for t in node["type"] if t != "null"]
            node["nullable"] = len(types) < len(node["type"])
            node["type"] = types[0] if types else "string"
        if not node.get("nullable"):
            node.pop("nullable", None)
        return node

    return resolve(schema)
