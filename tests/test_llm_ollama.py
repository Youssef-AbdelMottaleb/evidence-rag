import io
import json
import urllib.error
import urllib.request

import pytest

from src.llm import LLM, LLMCache, ModelUnavailable, make_llm, ollama_backend

REQ = {"model": "qwen3:8b", "system": "sys", "user": "hello", "max_tokens": 50, "temperature": 0.0}


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def fake_urlopen(sent: list, reply: dict):
    def urlopen(req, timeout=None):
        sent.append(json.loads(req.data))
        return FakeResp(json.dumps(reply).encode())
    return urlopen


def test_ollama_request_and_response(monkeypatch):
    sent = []
    reply = {"model": "qwen3:8b", "message": {"content": "<think>hmm</think>\nThe answer [P1]."},
             "prompt_eval_count": 120, "eval_count": 9, "load_duration": 0, "done_reason": "stop"}
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen(sent, reply))
    resp = ollama_backend(num_ctx=4096, think=False, seed=7)(REQ)
    body = sent[0]
    assert body["think"] is False and body["stream"] is False
    assert body["options"] == {"num_predict": 50, "num_ctx": 4096, "temperature": 0.0, "seed": 7}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert resp.text == "The answer [P1]."          # thinking block removed
    assert (resp.input_tokens, resp.output_tokens, resp.stop_reason) == (120, 9, "stop")


def test_load_time_excluded_from_latency(monkeypatch):
    reply = {"message": {"content": "x"}, "load_duration": int(1e12)}  # 1000 s load
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen([], reply))
    resp = ollama_backend()(REQ)
    assert resp.load_s == pytest.approx(1000.0)
    assert resp.latency_s == 0.0


def test_retired_model_stops_without_retry(monkeypatch):
    calls = []

    def urlopen(req, timeout=None):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 410, "Gone", {}, io.BytesIO(b'{"error":"retired"}'))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    with pytest.raises(ModelUnavailable, match="410"):
        ollama_backend()(REQ)
    assert len(calls) == 1


def test_unset_model_is_refused():
    llm = LLM(lambda req: pytest.fail("backend must not be called"))
    with pytest.raises(ModelUnavailable):
        llm.complete(None, "s", "u")


def test_backend_opts_are_part_of_cache_key(tmp_path, monkeypatch):
    replies = iter(["first", "second"])
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout=None: FakeResp(json.dumps(
                            {"message": {"content": next(replies)}}).encode()))
    cache = LLMCache(tmp_path / "c.sqlite")
    a = LLM(ollama_backend(num_ctx=4096), cache, backend_opts={"num_ctx": 4096})
    b = LLM(ollama_backend(num_ctx=8192), cache, backend_opts={"num_ctx": 8192})
    assert a.complete("m", "s", "u").text == "first"
    assert a.complete("m", "s", "u").cached
    assert b.complete("m", "s", "u").text == "second"   # different option: not replayed


def test_make_llm_selects_ollama(tmp_path):
    cfg = {"paths": {"cache": str(tmp_path / "c.sqlite")},
           "models": {"backend": "ollama", "ollama": {"num_ctx": 8192, "think": False, "seed": 1}}}
    llm = make_llm(cfg)
    assert llm.backend_opts == {"num_ctx": 8192, "think": False, "seed": 1}


def test_model_without_thinking_is_retried_without_think(monkeypatch):
    sent = []

    def urlopen(req, timeout=None):
        body = json.loads(req.data)
        sent.append(body)
        if "think" in body:
            raise urllib.error.HTTPError(req.full_url, 400, "Bad", {},
                                         io.BytesIO(b'{"error":"\\"judge\\" does not support thinking"}'))
        return FakeResp(json.dumps({"message": {"content": "ok"}}).encode())
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    call = ollama_backend(think=False)
    assert call(REQ).text == "ok"
    assert call(REQ).text == "ok"            # remembered: second call goes straight through
    assert ["think" in b for b in sent] == [True, False, False]
