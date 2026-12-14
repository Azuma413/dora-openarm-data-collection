"""Sign in with ChatGPT: the stored sign-in, the streamed Responses call, the assistant backend."""

import io
import json
import time
import urllib.error
import wave

import numpy as np
import pytest

from dora_openarm_policy import chatgpt
from dora_openarm_policy.assistant import LocalChatGPTBackend, wav_to_16k


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def sse(*events):
    out = []
    for e in events:
        out.append(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n")
    return FakeResponse("".join(out).encode())


@pytest.fixture
def auth(tmp_path):
    a = chatgpt.ChatGPTAuth(tmp_path / "chatgpt.json")
    a.record.update(client_id="oaiapp_test", refresh_token="r1", access_token="a1",
                    expires_at=time.time() + 3600, scope=chatgpt.SCOPE)
    return a


def test_the_stream_gives_the_output_text_once_completed(auth, monkeypatch):
    sent = []

    def urlopen(req, timeout=None):
        sent.append(req)
        return sse(
            {"type": "response.created"},
            {"type": "response.output_text.delta", "delta": '{"a": '},
            {"type": "response.output_text.delta", "delta": "1}"},
            {"type": "response.completed", "response": {}},
        )

    monkeypatch.setattr(chatgpt.urllib.request, "urlopen", urlopen)
    text = chatgpt.respond(auth, "gpt-6.2-sol", "inst", [{"type": "input_text", "text": "hi"}],
                           {"type": "json_schema", "name": "x", "schema": {}, "strict": True})
    assert text == '{"a": 1}'
    body = json.loads(sent[0].data)
    assert body["store"] is False and body["stream"] is True and body["text"]["format"]["name"] == "x"
    assert sent[0].get_header("Authorization") == "Bearer a1"
    assert sent[0].full_url == "https://api.openai.com/v1/responses"


def test_a_failed_stream_raises_with_its_code(auth, monkeypatch):
    monkeypatch.setattr(chatgpt.urllib.request, "urlopen", lambda req, timeout=None: sse(
        {"type": "response.output_text.delta", "delta": "x"},
        {"type": "response.failed", "response": {"error": {"code": "subscription_sharing_usage_limit_exceeded",
                                                            "message": "limit"}}},
    ))
    with pytest.raises(chatgpt.ChatGPTError) as e:
        chatgpt.respond(auth, "m", "i", [])
    assert e.value.code == "subscription_sharing_usage_limit_exceeded"


def test_the_access_token_is_refreshed_near_expiry_and_saved(auth, monkeypatch):
    auth.record["expires_at"] = time.time() + 60  # inside the 5 min margin
    posted = []

    def urlopen(req, timeout=None):
        posted.append(dict(x.split("=", 1) for x in req.data.decode().split("&")))
        return FakeResponse(json.dumps({"access_token": "a2", "refresh_token": "r2", "expires_in": 3600,
                                        "scope": chatgpt.SCOPE}).encode())

    monkeypatch.setattr(chatgpt.urllib.request, "urlopen", urlopen)
    assert auth.access_token() == "a2"
    assert posted[0]["grant_type"] == "refresh_token" and posted[0]["client_id"] == "oaiapp_test"
    assert posted[0]["refresh_token"] == "r1"
    saved = json.loads(auth.path.read_text())
    assert saved["refresh_token"] == "r2" and (auth.path.stat().st_mode & 0o777) == 0o600
    assert auth.access_token() == "a2" and len(posted) == 1  # fresh now: no second refresh


def test_a_dead_refresh_token_asks_to_sign_in_again(auth, monkeypatch):
    auth.record["expires_at"] = 0

    def urlopen(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 400, "bad", {}, io.BytesIO(b'{"error": "invalid_grant"}'))

    monkeypatch.setattr(chatgpt.urllib.request, "urlopen", urlopen)
    with pytest.raises(chatgpt.NotSignedIn):
        auth.access_token()
    assert not auth.signed_in


def test_tokens_without_the_plan_scope_are_refused(auth):
    with pytest.raises(chatgpt.ChatGPTError, match="plan was not granted"):
        auth._take_tokens({"access_token": "a", "scope": "openid profile email"})


class Speech:
    def transcribe(self, wav):
        return "もっと左"


class Tts:
    def speak(self, text):
        return b"RIFF"


def test_the_backend_falls_back_to_json_in_text_when_the_plan_refuses_json_schema(auth, monkeypatch):
    calls = []

    def respond(a, model, instructions, content, text_format=None, timeout=60.0):
        calls.append((instructions, text_format))
        if text_format is not None:
            raise chatgpt.ChatGPTError("no", "subscription_sharing_unsupported_capability", "text.format")
        return 'はい。{"action": "adjust", "dx_steps": -2}'

    monkeypatch.setattr(chatgpt, "respond", respond)
    b = LocalChatGPTBackend(auth, "gpt-6.2-sol", Speech(), Tts(), log=lambda m: None)
    schema = {"type": "object"}
    assert b.decide("inst", "prompt", b"\xff\xd8", schema, "correct") == {"action": "adjust", "dx_steps": -2}
    assert calls[0][1]["type"] == "json_schema" and calls[1][1] is None and "JSON" in calls[1][0]
    # Found out once: the next call goes straight to text.
    b.decide("inst", "prompt", b"\xff\xd8", schema, "correct")
    assert len(calls) == 3 and calls[2][1] is None
    assert b.transcribe(b"") == "もっと左" and b.speak("x") == b"RIFF"


def test_wav_is_brought_to_16_khz_mono():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes((np.sin(np.arange(24000) / 10) * 10000).astype(np.int16).tobytes())
    x = wav_to_16k(buf.getvalue())
    assert x.dtype == np.float32 and len(x) == 16000 and 0.2 < np.abs(x).max() < 0.4
