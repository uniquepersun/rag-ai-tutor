"""Checks the exact requests sent to Gemini (embeddings) and NVIDIA (chat). No network: httpx.post is replaced."""

from app import llm
from conftest import REAL_API_CHAT, REAL_API_EMBED


class Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code, self.headers, self.text = data, code, {}, ""

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            import httpx
            raise httpx.HTTPStatusError("err", request=None, response=self)


def gem(texts):
    return {"embeddings": [{"values": [1.0, float(i)]} for i in range(len(texts))]}


def test_embed_sends_task_type(monkeypatch):
    sent = []

    def fake_post(url, json, headers, timeout):
        sent.append((url, json, headers))
        return Resp(gem(json["requests"]))

    monkeypatch.setattr(llm.C, "GEMINI_API_KEY", "gem-test")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_api_embed", REAL_API_EMBED)
    assert llm.embed(["chunk one", "chunk two"], "passage").shape == (2, 2)
    assert llm.embed(["a question"], "query").shape == (1, 2)
    (u1, j1, h1), (u2, j2, _) = sent
    assert u1.endswith("/models/gemini-embedding-001:batchEmbedContents") and h1["x-goog-api-key"] == "gem-test"
    assert [r["taskType"] for r in j1["requests"]] == ["RETRIEVAL_DOCUMENT"] * 2
    assert j2["requests"][0]["taskType"] == "RETRIEVAL_QUERY"
    assert j1["requests"][0]["content"] == {"parts": [{"text": "chunk one"}]}
    assert j1["requests"][0]["outputDimensionality"] == 768


def test_embed_rejects_unknown_kind():
    try:
        llm.embed(["x"], "document")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_chat_request_shape(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(url=url, json=json)
        return Resp({"choices": [{"message": {"content": " Hello "}}]})

    monkeypatch.setattr(llm.C, "NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_api_chat", REAL_API_CHAT)
    assert llm.chat("sys", "user") == "Hello"
    assert sent["url"].endswith("/chat/completions") and sent["json"]["temperature"] == 0.2
    assert sent["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_missing_keys_are_clear(monkeypatch):
    monkeypatch.setattr(llm.C, "GEMINI_API_KEY", "")
    monkeypatch.setattr(llm.C, "NVIDIA_API_KEY", "nvapi-REPLACE_ME")
    monkeypatch.setattr(llm, "_api_embed", REAL_API_EMBED)
    monkeypatch.setattr(llm, "_api_chat", REAL_API_CHAT)
    for call, key in ((lambda: llm.embed(["x"], "query"), "GEMINI_API_KEY"), (lambda: llm.chat("s", "u"), "NVIDIA_API_KEY")):
        try:
            call()
        except llm.LLMUnavailable as e:
            assert key in str(e)
        else:
            raise AssertionError("expected LLMUnavailable")


def test_retries_rate_limit(monkeypatch):
    calls = []

    def fake_post(url, json, headers, timeout):
        calls.append(1)
        if len(calls) < 3:
            return Resp({}, 429)
        return Resp(gem([0]))

    monkeypatch.setattr(llm.C, "GEMINI_API_KEY", "gem-test")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    monkeypatch.setattr(llm, "_api_embed", REAL_API_EMBED)
    assert llm.embed(["x"], "query").shape == (1, 2) and len(calls) == 3


def test_chat_falls_back_when_system_role_rejected(monkeypatch):
    sent = []

    def fake_post(url, json, headers, timeout):
        sent.append(json["messages"])
        if len(sent) == 1:
            return Resp({}, 400)
        return Resp({"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(llm.C, "NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_api_chat", REAL_API_CHAT)
    assert llm.chat("RULES", "QUESTION") == "ok"
    assert sent[1] == [{"role": "user", "content": "RULES\n\nQUESTION"}]


def test_error_shows_nvidia_reason(monkeypatch):
    class R404(Resp):
        text = ""
    def fake_post(url, json, headers, timeout):
        return R404({"status": 404, "title": "Not Found", "detail": "Function 'x': Not found for account 'y'"}, 404)

    monkeypatch.setattr(llm.C, "NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_api_chat", REAL_API_CHAT)
    try:
        llm.chat("sys", "user")
    except llm.LLMUnavailable as e:
        assert "HTTP 404" in str(e) and "Not found for account" in str(e)
    else:
        raise AssertionError("expected LLMUnavailable")


def test_nemotron_thinking_off_and_think_tags_removed(monkeypatch):
    sent = {}

    def fake_post(url, json, headers, timeout):
        sent.update(json)
        return Resp({"choices": [{"message": {"content": "<think>hmm</think> Sound needs a medium."}}]})

    monkeypatch.setattr(llm.C, "NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr(llm.C, "CHAT_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    monkeypatch.setattr(llm, "_api_chat", REAL_API_CHAT)
    assert llm.chat("sys", "user") == "Sound needs a medium."
    assert sent["chat_template_kwargs"] == {"enable_thinking": False}


def test_gemini_retry_delay_and_daily_quota(monkeypatch):
    class R(Resp):
        def __init__(self, text, code):
            super().__init__({}, code)
            self.text = text
    assert llm._retry_wait(R('{"retryDelay": "36s"}', 429), 0) == 37
    assert llm._retry_wait(R("Quota exceeded for metric ... EmbedContentRequestsPerDayPerProject", 429), 0) is None


def test_embed_cache_skips_repeat_calls(monkeypatch, tmp_path):
    calls = []

    def fake(texts, kind):
        calls.append(list(texts))
        return [[1.0, float(len(t))] for t in texts]

    monkeypatch.setattr(llm.C, "EMBED_CACHE", True)
    monkeypatch.setattr(llm.C, "DATA_DIR", tmp_path)
    monkeypatch.setattr(llm, "_api_embed", fake)
    llm._mem.clear()
    llm.embed(["a", "bb"], "passage")
    llm.embed(["bb", "ccc"], "passage")
    llm.embed(["a"], "query")  # same text, other kind: embedded again
    assert calls == [["a", "bb"], ["ccc"], ["a"]]
    assert (tmp_path / ".embed_cache").exists()
