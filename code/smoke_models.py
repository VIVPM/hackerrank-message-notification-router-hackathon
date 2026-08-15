"""Smoke test: one request per role, printing which model answered. Prints spend at the end.

  python smoke_models.py          # live: one call per role (costs a little)
  python smoke_models.py --dry    # wiring only, no network, no spend

Needs HF_TOKEN in ../.env (or the environment).
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router import config  # noqa: E402
from notif_router.clients import asr_client, llm_client, vision_client  # noqa: E402
from notif_router.cost import print_spend_summary  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

IMAGE = config.DATASET_DIR / "media" / "images" / "img_001.jpg"
AUDIO = config.DATASET_DIR / "media" / "audio" / "vn_001.mp3"


def _short(text: str, n: int = 160) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "…"


def _chat(role: str) -> tuple[str, str]:
    resp = llm_client.chat([{"role": "user", "content": "Reply with the single word: pong"}], role=role)
    return getattr(resp, "model", "?"), (resp.choices[0].message.content or "")


# (role, callable -> (answered_model, text)); chat roles report the served model.
ROLES = [
    ("router", lambda: _chat("router")),
    ("light", lambda: _chat("light")),
    ("vision", lambda: (config.VISION_MODEL, vision_client.describe(IMAGE, "In one sentence, what is in this image?"))),
    ("asr", lambda: (config.ASR_MODEL, asr_client.transcribe(AUDIO))),
]


def run(dry: bool) -> int:
    failures = 0
    for role, fn in ROLES:
        requested = config.model_for_role(role)
        if dry:
            print(f"[DRY ] role={role:6} -> {requested}")
            continue
        try:
            answered, out = fn()
            print(f"[{role:6}] requested={requested}  answered={answered}\n         -> {_short(out)}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[{role:6}] requested={requested}  !! FAILED: {type(exc).__name__}: {exc}")

    if not dry:
        print()
        print_spend_summary()
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(run(dry="--dry" in sys.argv))
