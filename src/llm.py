"""LLM client with a persistent cache, latency and token accounting.

Every request is keyed by a hash of (model, system, user, max_tokens, temperature). A cached
response returns the latency and token counts of the original call, so reported latency is
always a real API measurement and re-running an experiment costs nothing.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cached: bool = False
    stop_reason: str | None = None


class LLMCache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, request TEXT, response TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(request: dict) -> str:
        return hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()

    def get(self, request: dict) -> LLMResponse | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM calls WHERE key=?", (self.key(request),)).fetchone()
        if row is None:
            return None
        resp = LLMResponse(**json.loads(row[0]))
        resp.cached = True
        return resp

    def put(self, request: dict, response: LLMResponse) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO calls VALUES (?,?,?)",
                               (self.key(request), json.dumps(request), json.dumps(asdict(response))))
            self._conn.commit()


class LLM:
    """Wraps a backend function with caching. Backends: Anthropic API or a test stub."""

    def __init__(self, backend: Callable[[dict], LLMResponse], cache: LLMCache | None = None):
        self.backend = backend
        self.cache = cache

    def complete(self, model: str, system: str, user: str, max_tokens: int = 700,
                 temperature: float | None = 0.0) -> LLMResponse:
        request = {"model": model, "system": system, "user": user, "max_tokens": max_tokens,
                   "temperature": temperature}
        if self.cache is not None:
            hit = self.cache.get(request)
            if hit is not None:
                return hit
        resp = self.backend(request)
        if self.cache is not None:
            self.cache.put(request, resp)
        return resp


def anthropic_backend(max_retries: int = 6) -> Callable[[dict], LLMResponse]:
    import anthropic

    client = anthropic.Anthropic(max_retries=max_retries)  # reads ANTHROPIC_API_KEY

    def call(req: dict) -> LLMResponse:
        kwargs = {"model": req["model"], "max_tokens": req["max_tokens"], "system": req["system"],
                  "messages": [{"role": "user", "content": req["user"]}]}
        if req.get("temperature") is not None:
            kwargs["temperature"] = req["temperature"]
        t0 = time.perf_counter()
        msg = client.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        return LLMResponse(text=text, model=msg.model, input_tokens=msg.usage.input_tokens,
                           output_tokens=msg.usage.output_tokens, latency_s=latency,
                           stop_reason=msg.stop_reason)

    return call


def stub_backend(fn: Callable[[str, str, str], str]) -> Callable[[dict], LLMResponse]:
    """Test double: fn(model, system, user) -> text."""

    def call(req: dict) -> LLMResponse:
        text = fn(req["model"], req["system"], req["user"])
        return LLMResponse(text=text, model=req["model"], input_tokens=len(req["user"]) // 4,
                           output_tokens=len(text) // 4, latency_s=0.001)

    return call


def make_llm(cfg: dict) -> LLM:
    return LLM(anthropic_backend(), LLMCache(cfg["paths"]["cache"]))


def parse_json_object(text: str) -> dict:
    """Extract the first JSON object from a model reply (tolerates ```json fences)."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    start = candidate.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i, ch in enumerate(candidate[start:], start=start):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(candidate[start:i + 1])
    raise ValueError("unterminated JSON object in reply")
