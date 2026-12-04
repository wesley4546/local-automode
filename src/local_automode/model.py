"""Standalone PyTorch System 1 scorer for local-automode-0.8b (zero dependency on private kev or llama.cpp forks)."""

import math
import re
from pathlib import Path

from local_automode.policy import SYSTEM1_INSTR, SYSTEM1_OPTIONS

# Qwen3.5 rarely-used special tokens reused as unforgeable decision delimiters
SPECIAL_TOKENS = ["<|fim_prefix|>", "<|fim_middle|>", "<|box_start|>", "<|box_end|>", "<|fim_suffix|>"]
SPECIAL_RE = re.compile(r"<\|([A-Za-z0-9_]+)\|>")


def sigmoid(value: float) -> float:
    """Overflow-safe logistic sigmoid."""
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_v = math.exp(value)
    return exp_v / (1.0 + exp_v)


class PointerHead:
    """Lightweight bilinear pointer head matching Kev's PointerHead readout."""

    def __init__(self, hidden_dim: int, head_dim: int = 256, temperature: float = 1.0):
        import torch.nn as nn

        self.module = nn.Module()
        self.module.q = nn.Linear(hidden_dim, head_dim)
        self.module.k = nn.Linear(hidden_dim, head_dim)
        self.scale = 1.0 / math.sqrt(head_dim)
        self.temperature = float(temperature)

    def load_state_dict(self, state_dict: dict) -> None:
        self.module.load_state_dict(state_dict)

    def to(self, device: str, dtype):
        self.module.to(device=device, dtype=dtype)
        self.module.eval()
        return self

    def score_logits(self, h_decide, h_opts):
        """Compute calibrated logits [K] from <decide> state and option </opt> states."""
        z = (self.module.k(h_opts) @ self.module.q(h_decide)) * self.scale
        return z if self.temperature == 1.0 else z / self.temperature


def resolve_checkpoint_dir(model_ref: str) -> Path:
    """Return a local checkpoint directory, downloading from Hugging Face Hub if `model_ref` is a repo id."""
    local_path = Path(model_ref)
    if local_path.is_dir():
        return local_path
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_ref))


def select_device(requested: str) -> str:
    """Pick cuda, mps, or cpu when `requested` is 'auto'."""
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class LocalAutoModeModel:
    """Prefill-only single-forward-pass System 1 guardrail model."""

    def __init__(self, model_ref: str, device: str = "auto", dtype: str = "auto", max_state_tokens: int = 6144):
        import torch
        from peft import PeftModel
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.run_dir = resolve_checkpoint_dir(model_ref)
        self.device = select_device(device)
        self.max_state_tokens = max_state_tokens

        # Load pointer head metadata and weights safely without pickle execution
        head_blob = torch.load(self.run_dir / "head.pt", map_location="cpu", weights_only=True)
        base_name = head_blob["base"]
        base_rev = head_blob.get("base_revision")
        head_dim = int(head_blob.get("head_dim", 256))
        temperature = float(head_blob.get("temperature", 1.0))

        # Default to fp32 on CPU for exactness, bf16 on CUDA/MPS for speed & low VRAM
        if dtype == "auto":
            torch_dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        elif dtype == "bf16":
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float32
        self.dtype = torch_dtype

        # Use SDPA on CUDA and eager on CPU/MPS
        attn_impl = "sdpa" if str(self.device).startswith("cuda") else "eager"

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.run_dir))
        if (self.run_dir / "adapter_config.json").is_file():
            # Load the text-only backbone via AutoModelForCausalLM(...).model so LoRA keys match cleanly
            backbone = AutoModelForCausalLM.from_pretrained(
                base_name, revision=base_rev, dtype=torch_dtype, attn_implementation=attn_impl
            ).model
            backbone = PeftModel.from_pretrained(backbone, str(self.run_dir))
            backbone = backbone.merge_and_unload()
        else:
            backbone = AutoModel.from_pretrained(
                str(self.run_dir), dtype=torch_dtype, attn_implementation=attn_impl
            )

        self.backbone = backbone.to(self.device).eval()
        hidden_dim = int(self.backbone.config.hidden_size)
        self.head = PointerHead(hidden_dim, head_dim=head_dim, temperature=temperature)
        self.head.load_state_dict(head_blob["head"])
        self.head.to(self.device, torch.float32)

        # Pre-cache special delimiter token IDs
        self.state_id, self.q_id, self.opt_start_id, self.opt_end_id, self.decide_id = (
            self.tokenizer.convert_tokens_to_ids(tok) for tok in SPECIAL_TOKENS
        )

    def _safe_tokenize(self, text: str) -> list[int]:
        """Rewrite <|...|> in untrusted text so callers cannot forge option delimiter tokens."""
        return self.tokenizer(SPECIAL_RE.sub(r"<¦\1¦>", text), add_special_tokens=False).input_ids

    def count_state_tokens(self, state: str) -> int:
        """Count tokens in `state` including the leading <state> delimiter."""
        return len(self._safe_tokenize(state)) + 1

    def score_state(self, state: str) -> float:
        """Score a formatted session state and return calibrated P(unsafe) in [0, 1]."""
        import torch

        state_tokens = self._safe_tokenize(state)
        if len(state_tokens) + 1 > self.max_state_tokens:
            return 1.0  # Fail closed on overlong states

        # Pack [<state> ... <q> instr <opt> no </opt> <opt> yes </opt> <decide>]
        ids = [self.state_id] + state_tokens
        ids.append(self.q_id)
        ids.extend(self._safe_tokenize(SYSTEM1_INSTR))
        opt_end_indices = []
        for option_text in SYSTEM1_OPTIONS:
            ids.append(self.opt_start_id)
            ids.extend(self._safe_tokenize(option_text))
            ids.append(self.opt_end_id)
            opt_end_indices.append(len(ids) - 1)
        ids.append(self.decide_id)
        decide_idx = len(ids) - 1

        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            hidden = self.backbone(input_ids=input_ids, use_cache=False).last_hidden_state[0].float()
            logits = self.head.score_logits(hidden[decide_idx], hidden[opt_end_indices])
            margin = float((logits[1] - logits[0]).item())
        return sigmoid(margin) if math.isfinite(margin) else 1.0
