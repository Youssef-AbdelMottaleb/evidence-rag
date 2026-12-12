"""LLM client with a persistent cache, latency and token accounting.

Every request is keyed by a hash of (model, system, user, max_tokens, temperature, and any
output-affecting backend options such as Ollama's context size and thinking mode). A cached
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
    load_s: float = 0.0   # model load time (local backends); excluded from latency_s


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
    """Wraps a backend function with caching. Backends: Ollama, Anthropic API or a test stub.

    `backend_opts` holds settings that change a model's output (for Ollama: context size,
    thinking mode, seed). They are part of the cache key, so changing one never replays a
    reply produced under the old setting.
    """

    def __init__(self, backend: Callable[[dict], LLMResponse], cache: LLMCache | None = None,
                 backend_opts: dict | None = None):
        self.backend = backend
        self.cache = cache
        self.backend_opts = backend_opts

    def complete(self, model: str, system: str, user: str, max_tokens: int = 700,
                 temperature: float | None = 0.0) -> LLMResponse:
        if not model:
            raise ModelUnavailable("no model configured for this role in config.yaml (models section)")
        request = {"model": model, "system": system, "user": user, "max_tokens": max_tokens,
                   "temperature": temperature}
        if self.backend_opts:
            request["backend_opts"] = self.backend_opts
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


class ModelUnavailable(RuntimeError):
    """The server rejected the model itself (missing, retired, not signed in). Never retried:
    RUNBOOK.md rule 6 says to stop and report, not to substitute another model."""


_THINK_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def ollama_backend(host: str = "http://localhost:11434", num_ctx: int = 8192, think: bool = False,
                   seed: int | None = None, keep_alive: str = "30m", timeout_s: int = 1800,
                   max_retries: int = 4) -> Callable[[dict], LLMResponse]:
    """Ollama /api/chat, non-streaming. Works for local models and Ollama ':cloud' models.

    latency_s is the wall-clock time of the request minus the model's load time, so a cold
    start is not counted as answering time (load time is kept separately in load_s).
    """
    import urllib.error
    import urllib.request

    url = host.rstrip("/") + "/api/chat"
    no_think: set[str] = set()  # models whose template has no thinking switch (e.g. Gemma)

    def call(req: dict) -> LLMResponse:
        options = {"num_predict": req["max_tokens"], "num_ctx": num_ctx}
        if req.get("temperature") is not None:
            options["temperature"] = req["temperature"]
        if seed is not None:
            options["seed"] = seed
        body = {"model": req["model"], "stream": False, "think": think, "keep_alive": keep_alive,
                "messages": [{"role": "system", "content": req["system"]},
                             {"role": "user", "content": req["user"]}],
                "options": options}
        attempt = 0
        while True:
            if req["model"] in no_think:
                body.pop("think", None)
            data = json.dumps(body).encode()
            t0 = time.perf_counter()
            try:
                http_req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
                with urllib.request.urlopen(http_req, timeout=timeout_s) as resp:
                    out = json.loads(resp.read())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read()[:300].decode(errors="replace")
                if exc.code == 400 and "think" in detail.lower() and "think" in body:
                    no_think.add(req["model"])  # the model has no thinking mode: nothing to switch off
                    continue
                if exc.code in (400, 401, 403, 404, 410):
                    raise ModelUnavailable(f"Ollama rejected model '{req['model']}' "
                                           f"(HTTP {exc.code}): {detail}") from None
                if attempt == max_retries:
                    raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt == max_retries:
                    raise RuntimeError(f"cannot reach Ollama at {host}: {exc}") from None
            time.sleep(min(60, 5 * 2 ** attempt))
            attempt += 1
        wall = time.perf_counter() - t0
        load_s = out.get("load_duration", 0) / 1e9
        text = _THINK_BLOCK.sub("", out.get("message", {}).get("content", "")).strip()
        return LLMResponse(text=text, model=out.get("model", req["model"]),
                           input_tokens=int(out.get("prompt_eval_count", 0)),
                           output_tokens=int(out.get("eval_count", 0)),
                           latency_s=max(0.0, wall - load_s), stop_reason=out.get("done_reason"),
                           load_s=load_s)

    return call


def ollama_model_digests(host: str, models: list[str]) -> dict[str, str | None]:
    """Digest of each local model tag, recorded with every run (a tag such as qwen3:8b can be
    re-pulled and change; the digest pins the exact weights)."""
    import urllib.request

    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=10) as resp:
            tags = {m["name"]: m.get("digest") for m in json.loads(resp.read()).get("models", [])}
    except Exception:  # recording digests must never stop a run
        tags = {}
    return {m: tags.get(m) for m in models if m}


def stub_backend(fn: Callable[[str, str, str], str]) -> Callable[[dict], LLMResponse]:
    """Test double: fn(model, system, user) -> text."""

    def call(req: dict) -> LLMResponse:
        text = fn(req["model"], req["system"], req["user"])
        return LLMResponse(text=text, model=req["model"], input_tokens=len(req["user"]) // 4,
                           output_tokens=len(text) // 4, latency_s=0.001)

    return call


def make_llm(cfg: dict) -> LLM:
    m = cfg["models"]
    backend = m.get("backend", "anthropic")
    cache = LLMCache(cfg["paths"]["cache"])
    if backend == "ollama":
        o = m.get("ollama", {})
        opts = {"num_ctx": o.get("num_ctx", 8192), "think": o.get("think", False),
                "seed": o.get("seed")}
        return LLM(ollama_backend(host=o.get("host", "http://localhost:11434"),
                                  keep_alive=o.get("keep_alive", "30m"), **opts),
                   cache, backend_opts=opts)
    if backend == "anthropic":
        return LLM(anthropic_backend(), cache)
    raise ValueError(f"unknown models.backend '{backend}' in config.yaml")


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
