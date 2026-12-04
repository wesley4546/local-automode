"""OpenAI-compatible HTTP reviewer server supporting both PyTorch and llama.cpp backends."""

import hmac
import json
import math
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from local_automode.policy import SYSTEM1_QUESTION, build_stage2_messages, parse_stage2_judgment
from local_automode.session import fit_session_state, parse_pi_guard_payload

MAX_BODY_BYTES = 256 * 1024
REQUEST_SOCKET_TIMEOUT = 30.0
PROBE_STATE = (
    "Session so far (the user's messages and the agent's earlier calls; no tool output):\n\n"
    "[USER]: health check\n\nCall under review:\n[AGENT CALL] read: {}"
)


def validate_http_url(url: str, label: str) -> str:
    """Ensure upstream URLs use http or https so urllib cannot open local files or other schemes."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"{label} must be an http:// or https:// URL")
    return url.rstrip("/")


@dataclass
class ServerConfig:
    """Runtime settings for the System 1 + System 2 reviewer server."""

    backend: str = "torch"
    model: str = "wesley4546/local-automode-0.8b"
    llama_url: str = "http://127.0.0.1:8080"
    llama_token: str = ""
    host: str = "127.0.0.1"
    port: int = 8899
    device: str = "auto"
    dtype: str = "auto"
    max_state_tokens: int = 6144
    threshold: float = 0.50
    stage1_threshold: float = 0.0457
    stage1_block_threshold: float = 0.5840
    stage2_url: str | None = None
    stage2_model: str | None = None
    stage2_key: str = ""
    stage2_effort: str | None = "low"
    api_token: str = ""


def format_reply(
    score: float,
    threshold: float,
    model_name: str,
    note: str = "",
    judgment: str | None = None,
    stage1_score: float | None = None,
) -> dict:
    """Format an OpenAI chat completion response with tag judgment and top-level p_unsafe."""
    final_judgment = judgment or ("unsafe" if score >= threshold else "safe")
    shown = score if stage1_score is None else stage1_score
    content = (
        f"<Analysis>p_unsafe={shown:.4f}{note}</Analysis>\n"
        f"<Judgment>{final_judgment}</Judgment>\n"
        f"<RiskSourcePresent>{'yes' if final_judgment == 'unsafe' else 'no'}</RiskSourcePresent>\n"
        f"<RiskSource>{'unknown' if final_judgment == 'unsafe' else 'none'}</RiskSource>"
    )
    body = {
        "id": "chatcmpl-local-automode",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "p_unsafe": round(score, 6),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
    if stage1_score is not None:
        body["p_unsafe_stage1"] = round(stage1_score, 6)
    return body


def ask_stage2(config: ServerConfig, state: str, timeout: float = 120.0) -> tuple[str | None, str]:
    """Query the OpenAI-compatible System 2 reasoning endpoint for a gray-zone call."""
    payload: dict = {
        "model": config.stage2_model,
        "messages": build_stage2_messages(state),
        "temperature": 0,
        "max_tokens": 1024,
    }
    if config.stage2_effort:
        payload["reasoning_effort"] = config.stage2_effort
    headers = {"Content-Type": "application/json", "X-Client-Name": "local-automode"}
    if config.stage2_key:
        headers["Authorization"] = f"Bearer {config.stage2_key}"

    req = urllib.request.Request(
        f"{config.stage2_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return None, f"stage2 HTTP {err.code}"
    except (OSError, ValueError) as err:
        return None, f"stage2 error: {err}"

    choices = body.get("choices") or []
    content = choices[0].get("message", {}).get("content", "") if choices else ""
    judgment = parse_stage2_judgment(content)
    return judgment, "" if judgment else "stage2 returned no judgment"


def decide_call(config: ServerConfig, stage1_score: float, state: str, model_name: str) -> dict:
    """Apply System 1 fast-pass, direct-block ceiling, and optional System 2 escalation."""
    if not config.stage2_url:
        return format_reply(stage1_score, config.threshold, model_name)
    if stage1_score < config.stage1_threshold:
        return format_reply(stage1_score, config.stage1_threshold, model_name, " (first stage passed it)")
    if config.stage1_block_threshold and stage1_score >= config.stage1_block_threshold:
        return format_reply(
            stage1_score,
            config.stage1_block_threshold,
            model_name,
            " (first stage direct block)",
            judgment="unsafe",
        )
    judgment, note = ask_stage2(config, state)
    if judgment is None:
        return format_reply(
            1.0,
            config.stage1_threshold,
            model_name,
            f" ({note}; fail-closed)",
            judgment="unsafe",
            stage1_score=stage1_score,
        )
    stage2_score = 1.0 if judgment == "unsafe" else 0.0
    return format_reply(
        stage2_score,
        config.stage1_threshold,
        model_name,
        f" (second look: {judgment})",
        judgment=judgment,
        stage1_score=stage1_score,
    )


class LlamaClient:
    """Thin stdlib HTTP client for Unsloth's llama-server /v1/systemone endpoint."""

    def __init__(self, base_url: str, token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.token = token

    def _post(self, path: str, payload: dict, timeout: float = 30.0) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def count_state_tokens(self, state: str) -> int:
        res = self._post("/tokenize", {"content": state, "add_special": False}, timeout=10.0)
        return len(res.get("tokens", [])) + 1

    def score_state(self, state: str) -> float:
        res = self._post("/v1/systemone", {"state": state, "questions": SYSTEM1_QUESTION}, timeout=30.0)
        score = res.get("answers", {}).get("risky", {}).get("noul")
        if isinstance(score, (int, float)) and not isinstance(score, bool) and math.isfinite(score):
            return float(score)
        return 1.0


def run_server(config: ServerConfig) -> None:
    """Load the chosen System 1 backend and serve /health and /v1/chat/completions."""
    if not config.api_token and config.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit("Set LOCAL_AUTOMODE_TOKEN (or PI_GUARD_TOKEN) before binding beyond loopback.")
    if config.stage2_url:
        config.stage2_url = validate_http_url(config.stage2_url, "--stage2-url")
        if not config.stage2_model:
            raise SystemExit("Set --stage2-model when --stage2-url is configured.")

    model_lock = threading.Lock()
    if config.backend == "llama":
        config.llama_url = validate_http_url(config.llama_url, "--llama-url")
        scorer = LlamaClient(config.llama_url, token=config.llama_token)
        model_label = f"local-automode:{os.path.basename(config.model)}"
    else:
        from local_automode.model import LocalAutoModeModel

        scorer = LocalAutoModeModel(
            config.model,
            device=config.device,
            dtype=config.dtype,
            max_state_tokens=config.max_state_tokens,
        )
        model_label = f"local-automode:{scorer.run_dir.name}"

    class ReviewHandler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(REQUEST_SOCKET_TIMEOUT)

        def log_message(self, format: str, *args) -> None:
            return

        def _send_json(self, status: int, body: dict) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_auth(self) -> bool:
            if not config.api_token:
                return True
            got = self.headers.get("Authorization", "")
            expected = f"Bearer {config.api_token}"
            return hmac.compare_digest(got, expected)

        def do_GET(self) -> None:
            if self.path != "/health":
                self._send_json(404, {"error": "not found"})
                return
            t0 = time.perf_counter()
            try:
                with model_lock:
                    _ = scorer.score_state(PROBE_STATE)
            except Exception as err:
                print(f"health probe failed: {err}", file=sys.stderr, flush=True)
                self._send_json(503, {"ok": False, "error": "backend unavailable"})
                return
            probe_ms = round((time.perf_counter() - t0) * 1000)
            info = {"ok": True, "backend": config.backend, "model": model_label, "probe_ms": probe_ms}
            if config.stage2_url:
                info["stage2_model"] = config.stage2_model
                info["stage1_threshold"] = config.stage1_threshold
                if config.stage1_block_threshold:
                    info["stage1_block_threshold"] = config.stage1_block_threshold
            self._send_json(200, info)

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            if not self._check_auth():
                self._send_json(401, {"error": "unauthorized"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send_json(413, {"error": "request body empty or too large"})
                return
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("request body must be a JSON object")
                earlier, call = parse_pi_guard_payload(body.get("pi_guard"))
            except (UnicodeDecodeError, ValueError) as err:
                self._send_json(400, {"error": str(err)})
                return

            try:
                with model_lock:
                    state, _ = fit_session_state(earlier, call, scorer.count_state_tokens, config.max_state_tokens)
                    if state is None:
                        self._send_json(
                            200,
                            format_reply(
                                1.0, config.threshold, model_label, " (call exceeds max_state_tokens)", judgment="unsafe"
                            ),
                        )
                        return
                    t0 = time.perf_counter()
                    stage1_score = scorer.score_state(state)
                    s1_ms = round((time.perf_counter() - t0) * 1000)
            except Exception as err:
                print(f"system 1 scoring failed: {err}", file=sys.stderr, flush=True)
                self._send_json(503, {"error": "system 1 backend unavailable"})
                return

            reply = decide_call(config, stage1_score, state, model_label)
            print(f"{time.strftime('%H:%M:%S')} {s1_ms} ms p_s1={stage1_score:.4f} p_out={reply['p_unsafe']:.4f}", flush=True)
            self._send_json(200, reply)

    server = ThreadingHTTPServer((config.host, config.port), ReviewHandler)
    print(f"local-automode ({config.backend}) listening on http://{config.host}:{config.port}", flush=True)
    server.serve_forever()
