"""Parsing of Gemma 4 raw output: thinking channel + native tool calls.

Gemma 4 emits (see the model card, "Thinking Mode Configuration"):

    <|channel>thought\\n ...reasoning... <channel|> final answer
    <|tool_call>call:search{query:<|"|>vector db<|"|>,top_k:3}<tool_call|>

The chat template in the GGUF renders requests; this module handles the response side.
:class:`OutputSplitter` is incremental, so the same code serves blocking and streaming calls.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

THOUGHT_OPEN = "<|channel>thought"
THOUGHT_CLOSE = "<channel|>"
TOOL_OPEN = "<|tool_call>"
TOOL_CLOSE = "<tool_call|>"
STR_DELIM = '<|"|>'

_OPENERS = (THOUGHT_OPEN, TOOL_OPEN)


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")

    def to_message_dict(self) -> dict[str, Any]:
        """OpenAI-style ``tool_calls`` entry, which the Gemma chat template understands."""
        return {"id": self.id, "type": "function", "function": {"name": self.name, "arguments": self.arguments}}


@dataclass
class OutputDelta:
    kind: Literal["reasoning", "content", "tool_call"]
    text: str = ""
    tool_call: ToolCall | None = None


class OutputSplitter:
    """Incrementally split raw model text into reasoning / content / tool-call parts.

    Holds back any trailing text that could be the start of a marker, so markers split
    across stream chunks are still recognised.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._mode: Literal["content", "reasoning", "tool"] = "content"
        self._strip_next = False  # drop whitespace right after a marker
        self.reasoning = ""
        self.content = ""
        self.tool_calls: list[ToolCall] = []
        self.raw_reasoning_segments: list[str] = []  # incl. markers, for token accounting

    # ------------------------------------------------------------------ #
    def feed(self, text: str) -> list[OutputDelta]:
        self._buf += text
        out: list[OutputDelta] = []
        while True:
            if self._strip_next:
                stripped = self._buf.lstrip()
                if not stripped:
                    break  # wait for non-whitespace
                self._buf, self._strip_next = stripped, False

            if self._mode == "content":
                idx, marker = _find_first(self._buf, _OPENERS)
                if marker:
                    self._emit(out, "content", self._buf[:idx])
                    self._buf = self._buf[idx + len(marker):]
                    self._mode = "reasoning" if marker == THOUGHT_OPEN else "tool"
                    if marker == THOUGHT_OPEN:
                        self.raw_reasoning_segments.append(THOUGHT_OPEN)
                    self._strip_next = marker == THOUGHT_OPEN
                    continue
                safe = len(self._buf) - _partial_suffix(self._buf, _OPENERS)
                self._emit(out, "content", self._buf[:safe])
                self._buf = self._buf[safe:]
                break

            if self._mode == "reasoning":
                idx = self._buf.find(THOUGHT_CLOSE)
                if idx >= 0:
                    self._emit(out, "reasoning", self._buf[:idx])
                    self.raw_reasoning_segments[-1] += self._buf[: idx + len(THOUGHT_CLOSE)]
                    self._buf = self._buf[idx + len(THOUGHT_CLOSE):]
                    self._mode, self._strip_next = "content", True
                    continue
                safe = len(self._buf) - _partial_suffix(self._buf, (THOUGHT_CLOSE,))
                self._emit(out, "reasoning", self._buf[:safe])
                self.raw_reasoning_segments[-1] += self._buf[:safe]
                self._buf = self._buf[safe:]
                break

            # tool mode: wait for the full call
            idx = self._buf.find(TOOL_CLOSE)
            if idx < 0:
                break
            call = parse_tool_call(self._buf[:idx])
            if call:
                self.tool_calls.append(call)
                out.append(OutputDelta("tool_call", tool_call=call))
            self._buf = self._buf[idx + len(TOOL_CLOSE):]
            self._mode, self._strip_next = "content", True
        return out

    def finish(self) -> list[OutputDelta]:
        """Flush what is left (e.g. output truncated by ``max_tokens``)."""
        out: list[OutputDelta] = []
        rest, self._buf = self._buf, ""
        if self._mode == "content":
            self._emit(out, "content", rest)
        elif self._mode == "reasoning":
            self._emit(out, "reasoning", rest)
            self.raw_reasoning_segments[-1] += rest
        # an unterminated tool call is dropped: it cannot be executed reliably
        self.reasoning = self.reasoning.strip()
        self.content = self.content.strip()
        return out

    def _emit(self, out: list[OutputDelta], kind: Literal["reasoning", "content"], text: str) -> None:
        if not text:
            return
        if kind == "content":
            self.content += text
        else:
            self.reasoning += text
        out.append(OutputDelta(kind, text))


def split_output(raw: str) -> OutputSplitter:
    """Parse a complete (non-streamed) model output."""
    splitter = OutputSplitter()
    splitter.feed(raw)
    splitter.finish()
    return splitter


def _find_first(text: str, markers: tuple[str, ...]) -> tuple[int, str | None]:
    best, found = len(text), None
    for m in markers:
        i = text.find(m)
        if 0 <= i < best:
            best, found = i, m
    return best, found


def _partial_suffix(text: str, markers: tuple[str, ...]) -> int:
    """Length of the longest suffix of ``text`` that is a proper prefix of a marker."""
    longest = 0
    for m in markers:
        for n in range(min(len(m) - 1, len(text)), 0, -1):
            if text.endswith(m[:n]):
                longest = max(longest, n)
                break
    return longest


# --------------------------------------------------------------------------- #
# Tool-call argument parsing (Gemma's compact, JSON-like syntax)
# --------------------------------------------------------------------------- #
_CALL_RE = re.compile(r"^\s*call:([\w.\-]+)\s*(\{.*\})?\s*$", re.DOTALL)
_NUMBER_RE = re.compile(r"-?\d+(\.\d+)?([eE][-+]?\d+)?")


def parse_tool_call(body: str) -> ToolCall | None:
    """Parse ``call:name{k:v,...}`` (the text between the tool-call markers)."""
    m = _CALL_RE.match(body)
    if not m:
        return None
    name, args_src = m.group(1), m.group(2) or "{}"
    try:
        value, _ = _parse_value(args_src, 0)
    except (ValueError, IndexError):
        value = {"_raw": args_src}
    return ToolCall(name=name, arguments=value if isinstance(value, dict) else {"value": value})


def _skip_ws(s: str, i: int) -> int:
    while i < len(s) and s[i].isspace():
        i += 1
    return i


def _parse_value(s: str, i: int) -> tuple[Any, int]:
    i = _skip_ws(s, i)
    if s.startswith(STR_DELIM, i):
        end = s.index(STR_DELIM, i + len(STR_DELIM))
        return s[i + len(STR_DELIM): end], end + len(STR_DELIM)
    ch = s[i]
    if ch == "{":
        return _parse_object(s, i + 1)
    if ch == "[":
        return _parse_array(s, i + 1)
    if ch == '"':  # tolerate plain JSON strings
        end = s.index('"', i + 1)
        return s[i + 1: end], end + 1
    # bare scalar: read until a structural delimiter
    j = i
    while j < len(s) and s[j] not in ",}]":
        j += 1
    token = s[i:j].strip()
    low = token.lower()
    if low == "true":
        return True, j
    if low == "false":
        return False, j
    if low in ("null", "none"):
        return None, j
    if _NUMBER_RE.fullmatch(token):
        return (float(token) if any(c in token for c in ".eE") else int(token)), j
    return token, j


def _parse_object(s: str, i: int) -> tuple[dict[str, Any], int]:
    obj: dict[str, Any] = {}
    i = _skip_ws(s, i)
    if s[i] == "}":
        return obj, i + 1
    while True:
        i = _skip_ws(s, i)
        if s.startswith(STR_DELIM, i):
            end = s.index(STR_DELIM, i + len(STR_DELIM))
            key, i = s[i + len(STR_DELIM): end], end + len(STR_DELIM)
        else:
            colon = s.index(":", i)
            key, i = s[i:colon].strip().strip('"'), colon
        i = _skip_ws(s, i)
        if s[i] != ":":
            raise ValueError(f"expected ':' at {i}")
        obj[key], i = _parse_value(s, i + 1)
        i = _skip_ws(s, i)
        if s[i] == ",":
            i += 1
            continue
        if s[i] == "}":
            return obj, i + 1
        raise ValueError(f"unexpected {s[i]!r} at {i}")


def _parse_array(s: str, i: int) -> tuple[list[Any], int]:
    arr: list[Any] = []
    i = _skip_ws(s, i)
    if s[i] == "]":
        return arr, i + 1
    while True:
        value, i = _parse_value(s, i)
        arr.append(value)
        i = _skip_ws(s, i)
        if s[i] == ",":
            i += 1
            continue
        if s[i] == "]":
            return arr, i + 1
        raise ValueError(f"unexpected {s[i]!r} at {i}")
