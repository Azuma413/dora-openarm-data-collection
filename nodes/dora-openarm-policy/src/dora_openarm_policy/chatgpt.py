"""Sign in with ChatGPT: the voice assistant's text model on the user's ChatGPT plan.

The open-source flow of developers.openai.com/siwc (token-sharing-open-source): a
public OAuth client registered on first sign-in (``dynamic_agent_client`` ->
an issued ``oaiapp_...`` client ID), PKCE S256, a loopback redirect on 127.0.0.1,
the plan-usage scope ``chatgpt.tokens.use.direct``. Requests then go to
POST https://api.openai.com/v1/responses with the access token as Bearer,
``store: false`` and ``stream: true``. Only the Responses route is allowed on the
plan: no transcription, no speech (those run locally, see assistant.py).

    python -m dora_openarm_policy.chatgpt login    # opens the browser once
    python -m dora_openarm_policy.chatgpt status
    python -m dora_openarm_policy.chatgpt test     # one request, lists the models
    python -m dora_openarm_policy.chatgpt logout

The credentials (refresh token: 30 days, renewed on every refresh) are kept in
~/.config/dora-openarm/chatgpt.json (mode 600), or CHATGPT_AUTH_FILE.
No third-party package: urllib only.
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import secrets
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import webbrowser
from pathlib import Path

AUTHORIZE_URL = "https://auth.openai.com/api/accounts/authorize"
TOKEN_URL = "https://auth.openai.com/api/accounts/oauth/token"
DISCOVERY_URL = "https://auth.openai.com/.well-known/openid-configuration"
RESOURCE = "https://api.openai.com/v1"
RESPONSES_URL = RESOURCE + "/responses"
MODELS_URL = RESOURCE + "/models"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPE = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
FIRST_CLIENT = "dynamic_agent_client"
APP_NAME = "OpenArm patch assistant"
CALLBACK_PATH = "/auth/callback"
DEFAULT_PORT = 1455
DEFAULT_FILE = Path.home() / ".config" / "dora-openarm" / "chatgpt.json"
# Refresh this long before the access token (1 h) expires.
REFRESH_MARGIN_S = 300.0


class ChatGPTError(RuntimeError):
    def __init__(self, message: str, code: str | None = None, param: str | None = None, status: int | None = None):
        super().__init__(message)
        self.code, self.param, self.status = code, param, status


class NotSignedIn(ChatGPTError):
    pass


def auth_file() -> Path:
    return Path(os.environ.get("CHATGPT_AUTH_FILE") or DEFAULT_FILE).expanduser()


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _jwt_claims(token: str | None) -> dict:
    """The payload of a JWT, unverified (only read for the email and expiry shown)."""
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except Exception:  # noqa: BLE001 - informational only
        return {}


def _post_form(url: str, fields: dict, timeout: float = 30.0) -> dict:
    body = urllib.parse.urlencode(fields).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            text = r.read().decode() or "{}"
            return json.loads(text)
    except urllib.error.HTTPError as e:
        raise _http_error(e) from None


def _http_error(e: urllib.error.HTTPError) -> ChatGPTError:
    raw = e.read().decode(errors="replace")
    try:
        data = json.loads(raw)
    except ValueError:
        return ChatGPTError(f"HTTP {e.code}: {raw[:300]}", status=e.code)
    err = data.get("error")
    if isinstance(err, dict):
        return ChatGPTError(
            f"HTTP {e.code} {err.get('code') or err.get('type')}: {err.get('message')}",
            err.get("code") or err.get("type"), err.get("param"), e.code,
        )
    if isinstance(err, str):  # OAuth: {"error": "invalid_grant", "error_description": ...}
        return ChatGPTError(f"HTTP {e.code} {err}: {data.get('error_description', '')}", err, None, e.code)
    return ChatGPTError(f"HTTP {e.code}: {data.get('detail') or raw[:300]}", None, None, e.code)


class ChatGPTAuth:
    """The stored sign-in: issued client ID, host ID, tokens. Thread-safe refresh."""

    # Refresh errors that mean: sign in again.
    DEAD_REFRESH = frozenset({
        "invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
        "refresh_token_invalidated", "refresh_token_reused",
    })

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else auth_file()
        self._lock = threading.Lock()
        self.record: dict = {}
        if self.path.exists():
            self.record = json.loads(self.path.read_text(encoding="utf-8"))

    # -- storage ------------------------------------------------------------

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.record, f, indent=1)
        os.replace(tmp, self.path)

    def _host_id(self) -> str:
        if not self.record.get("host_id"):
            self.record["host_id"] = f"urn:uuid:{uuid.uuid4()}"
        return self.record["host_id"]

    @property
    def signed_in(self) -> bool:
        return bool(self.record.get("refresh_token") and self.record.get("client_id"))

    @property
    def email(self) -> str | None:
        return self.record.get("email")

    def _take_tokens(self, tok: dict) -> None:
        granted = str(tok.get("scope") or "").split()
        if PLAN_SCOPE not in granted:
            raise ChatGPTError(
                f"the ChatGPT plan was not granted (scopes: {' '.join(granted) or '-'}); "
                "sign in again and allow using the plan"
            )
        self.record.update(
            access_token=tok["access_token"],
            refresh_token=tok.get("refresh_token") or self.record.get("refresh_token"),
            expires_at=time.time() + float(tok.get("expires_in") or 3600),
            scope=" ".join(granted),
        )
        if tok.get("id_token"):
            self.record["id_token"] = tok["id_token"]
            email = _jwt_claims(tok["id_token"]).get("email")
            if email:
                self.record["email"] = email
        self._save()

    # -- sign-in ------------------------------------------------------------

    def login(self, port: int = DEFAULT_PORT, open_browser: bool = True, timeout_s: float = 600.0, say=None) -> None:
        """The browser flow: a loopback listener, then the system browser."""
        say = say or (lambda m: print(m, flush=True))
        verifier = _b64url(secrets.token_bytes(48))
        challenge = _b64url(hashlib.sha256(verifier.encode()).digest())
        state, nonce = secrets.token_urlsafe(24), secrets.token_urlsafe(24)
        redirect = f"http://127.0.0.1:{port}{CALLBACK_PATH}"
        issued = self.record.get("client_id")
        params = {
            "client_id": issued or FIRST_CLIENT,
            "ext_agent_host_id": self._host_id(),
            "response_type": "code",
            "redirect_uri": redirect,
            "scope": SCOPE,
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        if issued:
            if self.record.get("id_token"):
                params["id_token_hint"] = self.record["id_token"]
        else:
            params["agent_name_hint"] = APP_NAME
        url = AUTHORIZE_URL + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
        got: dict = {}
        done = threading.Event()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):  # quiet
                pass

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                if u.path != CALLBACK_PATH:
                    self.send_response(404)
                    self.end_headers()
                    return
                q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
                ok = q.get("state") == state and "code" in q
                msg = "サインインしました。このタブは閉じてかまいません。" if ok else (
                    f"サインインできませんでした: {q.get('error_description') or q.get('error') or 'state が一致しません'}"
                )
                body = f"<!doctype html><meta charset=utf-8><title>OpenArm</title><p>{msg}</p>".encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                got.update(q)
                done.set()

        server = http.server.HTTPServer(("127.0.0.1", port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            say("ブラウザで ChatGPT にサインインして、プランの利用を許可してください:")
            say(url)
            if open_browser:
                webbrowser.open(url)
            if not done.wait(timeout_s):
                raise ChatGPTError("no answer from the browser in time")
        finally:
            server.shutdown()
        if got.get("state") != state:
            raise ChatGPTError("the callback's state did not match: try again")
        if "code" not in got:
            raise ChatGPTError(f"sign-in refused: {got.get('error')}: {got.get('error_description', '')}")
        client_id = got.get("client_id") or issued
        if not client_id or client_id == FIRST_CLIENT:
            raise ChatGPTError("the callback carried no issued client_id")
        tok = _post_form(TOKEN_URL, {
            "grant_type": "authorization_code",
            "client_id": client_id,
            "code": got["code"],
            "code_verifier": verifier,
            "redirect_uri": redirect,
            "resource": RESOURCE,
        })
        with self._lock:
            self.record["client_id"] = client_id
            self._take_tokens(tok)

    # -- tokens -------------------------------------------------------------

    def access_token(self) -> str:
        with self._lock:
            if not self.signed_in:
                raise NotSignedIn("not signed in with ChatGPT (scripts/chatgpt-login)")
            if self.record.get("access_token") and time.time() < float(self.record.get("expires_at", 0)) - REFRESH_MARGIN_S:
                return self.record["access_token"]
            try:
                tok = _post_form(TOKEN_URL, {
                    "grant_type": "refresh_token",
                    "client_id": self.record["client_id"],
                    "refresh_token": self.record["refresh_token"],
                    "resource": RESOURCE,
                })
            except ChatGPTError as e:
                if e.code in self.DEAD_REFRESH:
                    self.record.pop("refresh_token", None)
                    self.record.pop("access_token", None)
                    self._save()
                    raise NotSignedIn(f"the ChatGPT sign-in has expired ({e.code}): scripts/chatgpt-login") from None
                raise
            self._take_tokens(tok)
            return self.record["access_token"]

    def logout(self) -> None:
        with self._lock:
            token = self.record.get("refresh_token")
            if token:
                try:
                    with urllib.request.urlopen(DISCOVERY_URL, timeout=10) as r:
                        endpoint = json.loads(r.read()).get("revocation_endpoint")
                    if endpoint:
                        _post_form(endpoint, {"token": token, "token_type_hint": "refresh_token",
                                              "client_id": self.record.get("client_id", "")})
                except Exception as error:  # noqa: BLE001 - the local copy goes anyway
                    print(f"revocation failed ({error}); removing the local sign-in anyway", file=sys.stderr)
            # Keep the issued client and host IDs: the next sign-in reuses them.
            for k in ("access_token", "refresh_token", "id_token", "expires_at", "scope", "email"):
                self.record.pop(k, None)
            self._save()


def respond(auth: ChatGPTAuth, model: str, instructions: str, content: list, text_format: dict | None = None,
            timeout: float = 60.0) -> str:
    """One Responses call on the plan (streamed, not stored): the output text."""
    body = {
        "model": model,
        "instructions": instructions,
        "input": [{"role": "user", "content": content}],
        "store": False,
        "stream": True,
    }
    if text_format is not None:
        body["text"] = {"format": text_format}
    req = urllib.request.Request(
        RESPONSES_URL,
        data=json.dumps(body).encode(),
        headers={
            "Authorization": f"Bearer {auth.access_token()}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
    )
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise _http_error(e) from None
    parts: list[str] = []
    event, data_lines = None, []
    with resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line == "" and data_lines:
                data = "\n".join(data_lines)
                data_lines = []
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                kind = obj.get("type") or event
                if kind == "response.output_text.delta":
                    parts.append(obj.get("delta", ""))
                elif kind == "response.completed":
                    return "".join(parts)
                elif kind in ("response.failed", "response.incomplete", "error"):
                    err = (obj.get("response") or {}).get("error") or obj.get("error") or obj
                    details = (obj.get("response") or {}).get("incomplete_details")
                    raise ChatGPTError(
                        f"{kind}: {err.get('code') if isinstance(err, dict) else ''} "
                        f"{err.get('message') if isinstance(err, dict) else err} {details or ''}".strip(),
                        err.get("code") if isinstance(err, dict) else None,
                        err.get("param") if isinstance(err, dict) else None,
                    )
    raise ChatGPTError("the stream ended without response.completed")


def list_models(auth: ChatGPTAuth) -> list[str]:
    req = urllib.request.Request(MODELS_URL, headers={"Authorization": f"Bearer {auth.access_token()}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise _http_error(e) from None
    return [m["id"] for m in data.get("data", []) if m.get("visibility", "list") == "list"]


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description="Sign in with ChatGPT for the voice assistant")
    p.add_argument("command", choices=["login", "status", "test", "logout"])
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--no-browser", action="store_true", help="only print the URL")
    p.add_argument("--model", default=os.environ.get("VLM_MODEL") or "gpt-6.2-sol")
    a = p.parse_args(argv)
    auth = ChatGPTAuth()
    try:
        if a.command == "login":
            auth.login(port=a.port, open_browser=not a.no_browser)
            print(f"サインインしました: {auth.email or '(email unknown)'}; {auth.path}")
        elif a.command == "status":
            if not auth.signed_in:
                print("not signed in")
                return 1
            exp = float(auth.record.get("expires_at", 0)) - time.time()
            print(f"signed in: {auth.email or '?'}; client {auth.record['client_id']}; "
                  f"access token {'valid ' + str(int(exp)) + ' s' if exp > 0 else 'expired (refreshed on use)'}")
        elif a.command == "test":
            models = list_models(auth)
            print("models:", ", ".join(models) if models else "(the plan route lists none; use a model your account has)")
            t0 = time.time()
            text = respond(auth, a.model, "日本語で短く答えてください。", [{"type": "input_text", "text": "「準備できました」とだけ言ってください。"}])
            print(f"{a.model}: {text!r} ({time.time() - t0:.1f} s)")
        else:
            auth.logout()
            print("signed out")
    except ChatGPTError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
