"""Perception layer: turn media into text / structured facts, cached to disk.

Every result is cached under config.CACHE_DIR so the paid ASR/vision models are
never called twice for the same media. Calls are idempotent: a cache hit skips
the model. Pass ``force=True`` to recompute (e.g. after changing a prompt).
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from openai import BadRequestError

from . import config
from .clients import asr_client, vision_client

# ---------------------------------------------------------------- data models
@dataclass(frozen=True, slots=True)
class AudioPerception:
    voice_note_id: str
    model: str
    text: str


@dataclass(frozen=True, slots=True)
class RiskSignals:
    urls: list[str] = field(default_factory=list)
    has_otp_or_pin: bool = False
    has_qr: bool = False
    has_verify_language: bool = False
    payment_pressure: bool = False
    notes: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "RiskSignals":
        d = d or {}
        return cls(
            urls=[str(u) for u in (d.get("urls") or [])],
            has_otp_or_pin=bool(d.get("has_otp_or_pin")),
            has_qr=bool(d.get("has_qr")),
            has_verify_language=bool(d.get("has_verify_language")),
            payment_pressure=bool(d.get("payment_pressure")),
            notes=str(d.get("notes") or ""),
        )


@dataclass(frozen=True, slots=True)
class ImagePerception:
    image_id: str
    model: str
    ocr_text: str
    description: str
    risk: RiskSignals

    @classmethod
    def from_dict(cls, d: dict) -> "ImagePerception":
        return cls(
            image_id=d["image_id"],
            model=d["model"],
            ocr_text=d.get("ocr_text", ""),
            description=d.get("description", ""),
            risk=RiskSignals.from_dict(d.get("risk") or {}),
        )


# --------------------------------------------------------------------- caching
def audio_cache_path(voice_note_id: str) -> Path:
    return config.CACHE_DIR / "audio" / f"{voice_note_id}.json"


def image_cache_path(image_id: str) -> Path:
    return config.CACHE_DIR / "images" / f"{image_id}.json"


def _load(path: Path) -> Optional[dict]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _save(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # ensure_ascii=False keeps Hindi/French readable in the cache files.
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_json(text: str) -> Optional[dict]:
    """Parse a JSON object from a model reply that may be fenced or chatty."""
    if not text:
        return None
    brace = text[text.find("{"): text.rfind("}") + 1] if "{" in text and "}" in text else ""
    for candidate in (text.strip(), brace.strip()):
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


# ------------------------------------------------------------------- perceive
def transcribe_voice_note(voice_note_id: str, file_path: str | Path, *, force: bool = False) -> AudioPerception:
    """Transcribe a voice note (Whisper auto-detects Hindi/Hinglish/French). Cached."""
    path = audio_cache_path(voice_note_id)
    if not force:
        cached = _load(path)
        if cached is not None:
            return AudioPerception(**cached)
    # transcription (not translation) — keep the spoken language as-is.
    text = asr_client.transcribe(file_path)
    per = AudioPerception(voice_note_id=voice_note_id, model=config.ASR_MODEL, text=text.strip())
    _save(path, asdict(per))
    return per


VISION_PROMPT = (
    "You are an OCR + risk-analysis tool for a WhatsApp notification router. "
    "Look at the image and return ONLY a JSON object (no markdown, no prose) with these keys:\n"
    '- "ocr_text": all readable text, verbatim, keeping the original language '
    "(Hindi/Hinglish/French/English). Empty string if none.\n"
    '- "description": one short sentence describing the image (poster, screenshot, photo, receipt, etc.).\n'
    '- "risk_signals": an object with:\n'
    '    "urls": array of any URLs or domains shown (e.g. "amazonpay-delivery.in"); [] if none.\n'
    '    "has_otp_or_pin": true if it mentions OTP, PIN, password, or a verification code.\n'
    '    "has_qr": true if a QR code is visible.\n'
    '    "has_verify_language": true if it uses "verify"/"confirm account"/"account will be blocked" pressure.\n'
    '    "payment_pressure": true if it pushes urgent payment, fees, or "claim reward".\n'
    '    "notes": short note on anything suspicious, else "".\n'
    "Return only the JSON object."
)


def _reencode_jpeg(file_path: str | Path) -> str:
    """Re-save as a clean baseline RGB JPEG; returns a temp path the caller deletes."""
    from PIL import Image

    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    Image.open(file_path).convert("RGB").save(tmp, "JPEG", quality=90)
    return tmp


def _describe_with_fallback(file_path: str | Path) -> str:
    """Describe an image; if the provider 400s on the raw bytes, re-encode and retry once."""
    try:
        return vision_client.describe(file_path, VISION_PROMPT)
    except BadRequestError:
        tmp = _reencode_jpeg(file_path)
        try:
            return vision_client.describe(tmp, VISION_PROMPT)
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass


def perceive_image(image_id: str, file_path: str | Path, *, force: bool = False) -> ImagePerception:
    """OCR + describe + risk-signal extraction for one image. Cached."""
    path = image_cache_path(image_id)
    if not force:
        cached = _load(path)
        if cached is not None:
            return ImagePerception.from_dict(cached)

    reply = _describe_with_fallback(file_path)
    data = _extract_json(reply)
    if data is None:
        # Never crash the batch: cache a degraded record; user can --force later.
        per = ImagePerception(
            image_id=image_id,
            model=config.VISION_MODEL,
            ocr_text=reply.strip(),
            description="(unstructured — JSON parse failed)",
            risk=RiskSignals(notes="parse_failed"),
        )
    else:
        per = ImagePerception(
            image_id=image_id,
            model=config.VISION_MODEL,
            ocr_text=str(data.get("ocr_text") or ""),
            description=str(data.get("description") or ""),
            risk=RiskSignals.from_dict(data.get("risk_signals") or {}),
        )
    _save(path, asdict(per))
    return per
