"""Configuration: paths, HF Inference Providers endpoint, model IDs, secrets.

Secrets come from the environment only (loaded from repo-root ``.env`` if present).
Everything else is a plain constant that can be overridden via env var.
"""
from __future__ import annotations

import os
from pathlib import Path

# code/src/notif_router/config.py -> parents[3] == repo root
REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_dotenv(path: Path) -> None:
    # ponytail: 8-line .env reader; swap for python-dotenv only if quoting/interpolation is ever needed.
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        # Real environment variables win over .env.
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv(REPO_ROOT / ".env")

# --- Paths -------------------------------------------------------------------
DATASET_DIR = Path(os.environ.get("DATASET_DIR", REPO_ROOT / "dataset"))
OUTPUT_PATH = DATASET_DIR / "output.csv"
# Cached media perception (transcripts / OCR) so paid models never run twice.
CACHE_DIR = Path(os.environ.get("CACHE_DIR", REPO_ROOT / "media_cache"))

# --- HF Inference Providers (OpenAI-compatible router) ------------------------
HF_BASE_URL = os.environ.get("HF_BASE_URL", "https://router.huggingface.co/v1")

# --- Model IDs by role -------------------------------------------------------
# Agents request a role, never a hardcoded ID. Swap any role here alone.
ROUTER_MODEL = "zai-org/GLM-5.2"                     # heavy reasoning: safety + context/personalisation
LIGHT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"   # fast/cheap: triage + evidence
VISION_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct"
ASR_MODEL = "openai/whisper-large-v3"

MODEL_ROLES: dict[str, str] = {
    "router": ROUTER_MODEL,
    "light": LIGHT_MODEL,
    "vision": VISION_MODEL,
    "asr": ASR_MODEL,
}


def model_for_role(role: str) -> str:
    """Resolve a named role to its model ID."""
    try:
        return MODEL_ROLES[role]
    except KeyError:
        raise ValueError(f"unknown model role {role!r}; known roles: {sorted(MODEL_ROLES)}") from None

# --- Network / retry ---------------------------------------------------------
REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "90"))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "4"))  # hard cap incl. first try

# --- Budget (USD) ------------------------------------------------------------
BUDGET_USD = float(os.environ.get("BUDGET_USD", "10"))
BUDGET_WARN_USD = float(os.environ.get("BUDGET_WARN_USD", "8"))


def hf_token() -> str:
    """Return the HF token or raise — call only when a model request is imminent."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Copy code/.env.example to .env and fill it in.")
    return token
