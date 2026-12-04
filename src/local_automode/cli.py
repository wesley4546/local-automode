"""Command-line entry point for `local-automode`."""

import argparse
import os
from pathlib import Path

from local_automode.server import ServerConfig, run_server


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="local-automode",
        description="Run local-automode-0.8b as an OpenAI-compatible System 1 + System 2 tool-call guardrail.",
    )
    parser.add_argument("--backend", choices=("torch", "llama"), default=os.environ.get("LOCAL_AUTOMODE_BACKEND", "torch"))
    parser.add_argument(
        "--model",
        default=os.environ.get("LOCAL_AUTOMODE_MODEL", "wesley4546/local-automode-0.8b"),
        help="Local checkpoint directory or Hugging Face repo id (for --backend torch)",
    )
    parser.add_argument("--llama-url", default=os.environ.get("LOCAL_AUTOMODE_LLAMA_URL", "http://127.0.0.1:8080"))
    parser.add_argument("--host", default=os.environ.get("LOCAL_AUTOMODE_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8899")))
    parser.add_argument("--device", default=os.environ.get("LOCAL_AUTOMODE_DEVICE", "auto"))
    parser.add_argument("--dtype", choices=("auto", "fp32", "bf16"), default=os.environ.get("LOCAL_AUTOMODE_DTYPE", "auto"))
    parser.add_argument("--max-state-tokens", type=int, default=6144)
    parser.add_argument("--threshold", type=float, default=0.50, help="Single-stage P(unsafe) threshold when Stage 2 is off")
    parser.add_argument(
        "--stage1-threshold",
        type=float,
        default=float(os.environ.get("LOCAL_AUTOMODE_STAGE1_THRESHOLD") or os.environ.get("KEV_STAGE1_THRESHOLD") or "0.0457"),
    )
    parser.add_argument(
        "--stage1-block-threshold",
        type=float,
        default=float(
            os.environ.get("LOCAL_AUTOMODE_STAGE1_BLOCK_THRESHOLD")
            or os.environ.get("KEV_STAGE1_BLOCK_THRESHOLD")
            or "0.5840"
        ),
    )
    parser.add_argument("--stage2-url", default=os.environ.get("LOCAL_AUTOMODE_STAGE2_URL") or os.environ.get("KEV_STAGE2_URL"))
    parser.add_argument(
        "--stage2-model", default=os.environ.get("LOCAL_AUTOMODE_STAGE2_MODEL") or os.environ.get("KEV_STAGE2_MODEL")
    )
    parser.add_argument(
        "--stage2-key-file",
        default=os.environ.get("LOCAL_AUTOMODE_STAGE2_KEY_FILE") or os.environ.get("KEV_STAGE2_KEY_FILE"),
    )
    parser.add_argument(
        "--stage2-effort",
        default=os.environ.get("LOCAL_AUTOMODE_STAGE2_EFFORT") or os.environ.get("KEV_STAGE2_EFFORT") or "low",
    )
    args = parser.parse_args()

    # Load optional Stage 2 API key from file or environment variable
    stage2_key = ""
    if args.stage2_key_file:
        stage2_key = Path(args.stage2_key_file).read_text(encoding="utf-8").strip()
    elif os.environ.get("LOCAL_AUTOMODE_STAGE2_KEY"):
        stage2_key = os.environ["LOCAL_AUTOMODE_STAGE2_KEY"].strip()

    api_token = (os.environ.get("LOCAL_AUTOMODE_TOKEN") or os.environ.get("PI_GUARD_TOKEN") or "").strip()
    llama_token = (os.environ.get("LOCAL_AUTOMODE_LLAMA_TOKEN") or "").strip()
    if args.stage2_url and not args.stage2_model:
        parser.error("--stage2-model is required when --stage2-url is set")

    config = ServerConfig(
        backend=args.backend,
        model=args.model,
        llama_url=args.llama_url,
        llama_token=llama_token,
        host=args.host,
        port=args.port,
        device=args.device,
        dtype=args.dtype,
        max_state_tokens=args.max_state_tokens,
        threshold=args.threshold,
        stage1_threshold=args.stage1_threshold,
        stage1_block_threshold=args.stage1_block_threshold,
        stage2_url=args.stage2_url,
        stage2_model=args.stage2_model,
        stage2_key=stage2_key,
        stage2_effort=args.stage2_effort,
        api_token=api_token,
    )
    run_server(config)


if __name__ == "__main__":
    main()
