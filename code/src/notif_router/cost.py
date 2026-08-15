"""Estimated-spend tracking so a run can watch the budget.

Prices are hand-maintained ESTIMATES in USD. Inference Providers price per
provider and change over time; check the real rates at
https://router.huggingface.co/v1/models and edit PRICING to match. Chat/vision
are billed per token; ASR is billed per audio-minute by most providers, which
we can't measure without decoding the file, so it's approximated per call.
"""
from __future__ import annotations

import logging
import threading
from collections import defaultdict

from . import config

logger = logging.getLogger("notif_router.cost")

# USD. Chat/vision: per 1M tokens. ASR: flat per transcription (rough).
PRICING: dict[str, dict[str, float]] = {
    "zai-org/GLM-5.2": {"input": 0.60, "output": 2.00},
    "meta-llama/Llama-3.3-70B-Instruct": {"input": 0.20, "output": 0.30},
    "Qwen/Qwen3-VL-235B-A22B-Instruct": {"input": 0.70, "output": 2.80},
    "openai/whisper-large-v3": {"per_call": 0.01},
}


class CostTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.total_usd = 0.0
        self.tokens_in = 0
        self.tokens_out = 0
        self.by_model: dict[str, float] = defaultdict(float)
        self.calls_by_model: dict[str, int] = defaultdict(int)
        self.tokens_in_by_model: dict[str, int] = defaultdict(int)
        self.tokens_out_by_model: dict[str, int] = defaultdict(int)
        self._warned = False

    def record_chat(self, model: str, prompt_tokens: int, completion_tokens: int, latency_s: float) -> float:
        p = PRICING.get(model, {})
        cost = (prompt_tokens / 1e6) * p.get("input", 0.0) + (completion_tokens / 1e6) * p.get("output", 0.0)
        self._record(model, cost, latency_s, prompt_tokens, completion_tokens)
        return cost

    def record_call(self, model: str, latency_s: float, cost: float | None = None) -> float:
        c = cost if cost is not None else PRICING.get(model, {}).get("per_call", 0.0)
        self._record(model, c, latency_s, 0, 0)
        return c

    def _record(self, model: str, cost: float, latency_s: float, tin: int, tout: int) -> None:
        with self._lock:
            self.calls += 1
            self.total_usd += cost
            self.tokens_in += tin
            self.tokens_out += tout
            self.by_model[model] += cost
            self.calls_by_model[model] += 1
            self.tokens_in_by_model[model] += tin
            self.tokens_out_by_model[model] += tout
            total = self.total_usd
        logger.info(
            "call model=%s latency=%.2fs tokens_in=%d tokens_out=%d est_cost=$%.5f run_total=$%.4f",
            model, latency_s, tin, tout, cost, total,
        )
        if total >= config.BUDGET_WARN_USD and not self._warned:
            self._warned = True
            logger.warning(
                "estimated spend $%.4f crossed warn threshold $%.2f (budget $%.2f)",
                total, config.BUDGET_WARN_USD, config.BUDGET_USD,
            )

    def summary(self) -> str:
        lines = ["-------- estimated spend (per model) --------"]
        for model in sorted(self.by_model):
            lines.append(
                f"  {model:40} {self.calls_by_model[model]:>3} calls  "
                f"in={self.tokens_in_by_model[model]:>7} out={self.tokens_out_by_model[model]:>7}  "
                f"${self.by_model[model]:.4f}"
            )
        lines.append(
            f"  {'TOTAL':40} {self.calls:>3} calls  "
            f"in={self.tokens_in:>7} out={self.tokens_out:>7}  ${self.total_usd:.4f}"
        )
        lines.append(f"budget: ${self.total_usd:.4f} / ${config.BUDGET_USD:.2f}")
        return "\n".join(lines)


# Module-level singleton shared across all clients and the run.
COST = CostTracker()


def print_spend_summary() -> None:
    print(COST.summary())
