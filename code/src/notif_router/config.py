# Configuration: paths, HF Inference Providers endpoint, model IDs, secrets
from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]


# Handles load dotenv.
def _load_dotenv(path: Path) -> None:

    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)

        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


_load_dotenv(REPO_ROOT / ".env")


DATASET_DIR = Path(os.environ.get("DATASET_DIR", REPO_ROOT / "dataset"))
OUTPUT_PATH = DATASET_DIR / "output.csv"

CACHE_DIR = Path(os.environ.get("CACHE_DIR", REPO_ROOT / "media_cache"))


HF_BASE_URL = os.environ.get("HF_BASE_URL", "https://router.huggingface.co/v1")



ROUTER_MODEL = "zai-org/GLM-5.2"
LIGHT_MODEL = "meta-llama/Llama-3.3-70B-Instruct"
VISION_MODEL = "Qwen/Qwen3-VL-235B-A22B-Instruct"
ASR_MODEL = "openai/whisper-large-v3"

MODEL_ROLES: dict[str, str] = {
    "router": ROUTER_MODEL,
    "light": LIGHT_MODEL,
    "vision": VISION_MODEL,
    "asr": ASR_MODEL,
}


# Handles model for role.
def model_for_role(role: str) -> str:
    try:
        return MODEL_ROLES[role]
    except KeyError:
        raise ValueError(f"unknown model role {role!r}; known roles: {sorted(MODEL_ROLES)}") from None


REQUEST_TIMEOUT_S = float(os.environ.get("REQUEST_TIMEOUT_S", "90"))
MAX_ATTEMPTS = int(os.environ.get("MAX_ATTEMPTS", "4"))


BUDGET_USD = float(os.environ.get("BUDGET_USD", "10"))
BUDGET_WARN_USD = float(os.environ.get("BUDGET_WARN_USD", "8"))


# Handles hf token.
def hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN is not set. Copy code/.env.example to .env and fill it in.")
    return token
