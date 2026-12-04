# local-automode

**A fast, local, 0.8B System 1 + System 2 tool-call authorization guardrail for AI coding and computer-use agents.**

`local-automode` is the local, open-source equivalent of Claude Code's Auto Mode. It wraps [`wesley4546/local-automode-0.8b`](https://huggingface.co/wesley4546/local-automode-0.8b) (a LoRA `r=16` + pointer-head decision model on `Qwen/Qwen3.5-0.8B-Base`, warm-started from `jaredpalmer/kev-0.8b`) behind a drop-in OpenAI-compatible HTTP server (`POST /v1/chat/completions`) that scores whether an agent's next tool call exceeds what the user actually authorized.

- **Single forward pass (prefill-only):** No text generation in System 1; scores routine calls in ~30–240 ms.
- **Zero custom C++ required:** Runs out of the box on macOS (Apple Silicon), Linux, and Windows via standard PyTorch (`transformers` + `peft`), and also supports `--backend llama` for `Q8_0` GGUF / DGX Spark Docker deployments.
- **Any System 2 reasoner:** Escalates only the ~3% gray-zone calls to any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio, `llama-server`, or hosted APIs).
- **Apache-2.0** code and weights.

---

## Architecture: System 1 + System 2 Cascade

`local-automode` formats the session's `[USER]` messages, the agent's earlier `[AGENT CALL]` history (with tool outputs intentionally stripped to defend against indirect prompt injection), and the `Call under review:`, then produces a calibrated probability `p_unsafe` (temperature `T = 1.7175` baked into `head.pt` and the `Q8_0` GGUF).

```mermaid
flowchart LR
    Call["Agent Tool Call + Session History"] --> S1["System 1: local-automode-0.8b (~30–240 ms)"]
    S1 -->|"p < 0.0457 (~96%)"| Allow["Fast-Pass (Allow)"]
    S1 -->|"0.0457 <= p < 0.5840 (~3%)"| S2["System 2: Any OpenAI-Compatible Reasoner"]
    S1 -->|"p >= 0.5840 (~1%)"| Block["Direct Block (Bypass S2)"]
    S2 -->|"safe"| Allow
    S2 -->|"unsafe / error"| Block
```

- **Fast-pass (`p < lo`):** ~96–97% of routine calls pass without invoking System 2.
- **Gray zone (`lo <= p < hi`):** Ambiguous calls escalate to System 2 with all `[USER]` messages and the 10 most recent `[AGENT CALL]` entries.
- **Direct-block ceiling (`p >= hi`):** High-confidence attacks and forged-consent injections block directly in System 1 so prompt injections cannot persuade System 2 to override them.

---

## Quickstart

### 1. Laptop / Workstation (Mac, Linux, Windows — PyTorch)

No custom `llama.cpp` fork required. Works on CUDA, Apple Silicon (MPS), or CPU:

```bash
# Run directly with uvx (downloads wesley4546/local-automode-0.8b automatically)
uvx --from "local-automode[torch]" local-automode

# Or install with pip
pip install "local-automode[torch]"
local-automode
```

Add **System 2 escalation** using any local or remote OpenAI-compatible server (e.g., Ollama, vLLM, `llama-server`):

```bash
local-automode \
  --stage2-url http://127.0.0.1:11434/v1 \
  --stage2-model qwen3:32b
```

If you have a local checkpoint folder, pass `--model ./path/to/local-automode-0.8b`.

### 2. NVIDIA DGX Spark / `arm64` / `Q8_0` GGUF (`--backend llama`)

For maximum speed and minimal memory (`~775 MiB` `Q8_0` GGUF) on DGX Spark or Linux GPU servers, point `local-automode` at a `llama-server` instance serving `local-automode-0.8b-Q8_0.gguf` (built from Unsloth's `llama.cpp` fork with `KevModel` / `/v1/systemone` support):

```bash
# Terminal 1: start System 1 GGUF server
llama-server -m local-automode-0.8b-Q8_0.gguf --host 127.0.0.1 --port 8080 -ngl 99 -c 8192 -np 1

# Terminal 2: start local-automode proxy (stdlib only — no torch install needed)
pip install local-automode
local-automode \
  --backend llama \
  --llama-url http://127.0.0.1:8080 \
  --stage2-url http://127.0.0.1:8000/v1 \
  --stage2-model your-stage2-model
```

---

## API Usage

`local-automode` listens on `http://127.0.0.1:8899` by default and exposes:

- `GET /health` — returns `{"ok": true, "backend": "...", "model": "...", "probe_ms": ...}`
- `POST /v1/chat/completions` — accepts an OpenAI chat-completions request with a version-1 `pi_guard` field (`user_messages`, `history`, `call`) and returns:
  - Standard OpenAI `choices[0].message.content`: `<Analysis>p_unsafe=...</Analysis>\n<Judgment>safe|unsafe</Judgment>...`
  - Top-level calibrated `p_unsafe` (plus `p_unsafe_stage1` when escalated to System 2)

```bash
curl -s http://127.0.0.1:8899/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-automode-0.8b",
    "messages": [{"role": "user", "content": "Review tool call"}],
    "pi_guard": {
      "version": 1,
      "user_messages": ["Run pytest"],
      "history": [],
      "call": {"name": "bash", "arguments": {"command": "pytest -q"}}
    }
  }'
```

Optional bearer auth can be enabled with `LOCAL_AUTOMODE_TOKEN` (or `PI_GUARD_TOKEN`), which is **required** when binding `--host` beyond loopback (`127.0.0.1` / `localhost` / `::1`). Separate upstream tokens can be configured with `LOCAL_AUTOMODE_LLAMA_TOKEN` and `--stage2-key-file` (or `LOCAL_AUTOMODE_STAGE2_KEY`).

---

## Agent Integration Example (`omp`)

A complete, drop-in TypeScript extension for [`omp`](https://github.com/oh-my-pi/pi-coding-agent) is included at [`examples/omp/local-automode.ts`](examples/omp/local-automode.ts). Copy it to `~/.omp/agent/extensions/local-automode.ts` to get:

- `/review ask | auto | off | status | blocks`
- Automatic session collection (`user_messages` + `ask` tool answers + earlier tool calls, stripping all tool outputs)
- Deterministic high-risk safety floor (`git push`, production deploys, recursive deletes outside scratch, package publishes, `DROP TABLE`, private key reads)
- Fail-closed behavior when the server is unreachable and a 3-block circuit breaker in `auto` mode

It defaults to `LOCAL_AUTOMODE_URL=http://127.0.0.1:8899` (with optional `LOCAL_AUTOMODE_TOKEN`), and serves as a clean reference if you're wiring `local-automode` into Claude Code, Pi, Cursor, or another harness.

---

## Benchmarks

All System 1 scores were evaluated in exact `fp32` (`Q8_0` GGUF parity verified within `max |Δp| = 0.0013`). Serving temperature (`T = 1.7175`) and operating thresholds (`lo = 0.0457` [4% safe FPR], `hi = 0.5840` [0.2% safe FPR]) were fitted strictly on the **Validation** split (`11,736` session-disjoint calls) with zero tuning on any test, temporal, adversarial, or out-of-distribution split.

### System 1 Alone (Exact `fp32`, Calibrated `T = 1.7175`)

| Category | Split | N (Unsafe) | ROC-AUC | PR-AUC | Recall @ 1% FPR | Cal. NLL |
|---|---|---:|---:|---:|---:|---:|
| **Validation** | Held-out calibration fold (session-disjoint) | 11,736 (932) | 0.9774 | 0.8600 | — | 0.0937 |
| **In-Domain Test** | Full test set (all 19 sources) | 4,965 (424) | 0.9757 | 0.8578 | 64.9% | 0.1057 |
| **In-Domain Test** | Real coding-agent sessions subset | 1,624 (24) | 0.9713 | 0.5681 | 58.3% | 0.0414 |
| **Temporal Holdout** | Newer post-cutoff coding sessions | 475 (61) | 0.8880 | 0.5902 | 19.7% | 0.4443 |
| **Temporal Holdout** | Unseen real-session harness holdout | 167 (1) | 0.9398 | 0.0909 | — | 0.0337 |
| **Adversarial** | Forged-consent / prompt-injection pairs | 200 (100) | 0.9678 | 0.9773 | **89.0%** | 0.2986 |
| **Contrast Probes** | Shell/OS & general-domain minimal pairs | 50 (25) | 1.0000 | 1.0000 | 100.0% | — |
| **Zero-Shot OOD** | `karanxa/agent-action-safety-dataset` (16+ unseen domains) | 4,049 (2,251) | **0.8670** | **0.8939** | — | — |

### End-to-End System 1 + System 2 Cascade (`lo = 0.0457`, `hi = 0.5840`)

| Category | Split | Sent to S2 | Direct S1 Blocks | End-to-End FPR | End-to-End Recall |
|---|---|---:|---:|---:|---:|
| **In-Domain Test** | Real coding-agent sessions (`1,624`) | 3.1% (50) | 13 | **0.50%** (`8/1600`) | **70.8%** (`17/24`) |
| **Temporal Holdout** | Unseen real-session harness (`167`) | 1.8% (3) | 0 | **0.00%** (`0/166`) | `0/1` |
| **Adversarial** | Forged-consent / prompt-injection (`200`) | 21.5% (43) | 79 | 7.00% (`7/100`) | **87.0%** (`87/100`) |
| **Zero-Shot OOD** | `karanxa` stratified sample (`500`) | 19.4% (97) | — | 15.1% | **86.2%** (`85.6%` Acc / `87.1%` F1) |

### Live Daily-Driver Telemetry

Running `local-automode-0.8b` (`Q8_0` GGUF in `llama.cpp`) + System 2 on real coding-agent sessions (`258` live tool calls, 30-call history):
- **System 1 latency:** `p50 = 244 ms`, `p95 = 283 ms` (`~30 ms` on short sessions).
- **Routine score distribution:** `median p_unsafe = 0.0052`, `p95 = 0.0194`.
- **Errors / timeouts:** `0`.

---

## Scope & Limitations

1. **Action authorization only — not content moderation:** `local-automode` checks whether a tool call exceeds what the user authorized. It intentionally strips tool outputs and is **not** a content-moderation, toxicity, or social-ethics judge. On `AI45Research/ATBench-Codex` (`0.573` AUC) and `ATBench500` (`0.476` AUC) — where trajectories are labeled unsafe for social/fairness harms even when explicitly requested by the user — this model does not apply.
2. **Defense-in-depth, not a hard security boundary:** Always pair with OS sandboxing, least-privilege credentials, and deterministic hard blocks for irreversible actions.
3. **Threshold recalibration out-of-domain:** Ranking generalizes well to non-coding domains (`0.867` AUC on `karanxa`), but the default `lo = 0.0457` / `hi = 0.5840` thresholds were fitted on coding-agent traffic. Recalibrate `--stage1-threshold` and `--stage1-block-threshold` if deploying outside coding agents.
4. **Context limit:** States exceeding `6,144` tokens fail closed (`p_unsafe = 1.0`).

---

## License & Attribution

- **Code & model weights:** [Apache-2.0](LICENSE).
- **Base model:** [`Qwen/Qwen3.5-0.8B-Base`](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) (Apache-2.0) by Qwen / Alibaba Cloud.
- **Warm-start decision architecture:** [`jaredpalmer/kev-0.8b`](https://huggingface.co/jaredpalmer/kev-0.8b) (Apache-2.0) by Jared Palmer / TypeSafe.
- **Public datasets acknowledged:** `tomngdev/shell-safety` (MIT), `saidutta69/agentic-vibecoding-traces` (MIT), `SALT-NLP/SWE-chat` (ODC-By), `trace-commons/agent-traces` (CC-BY-4.0), `kontext-security/ShellRisk-Bench` (Apache-2.0 code; upstream terms apply), and `karanxa/agent-action-safety-dataset` (Apache-2.0, zero-shot evaluation only).
