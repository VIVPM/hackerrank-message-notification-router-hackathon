# Implements test perception.
import httpx
from openai import BadRequestError

from notif_router import config, perception
from notif_router.perception import _extract_json


# Handles test extract json plain.
def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


# Handles test extract json fenced.
def test_extract_json_fenced():
    s = '```json\n{"ocr_text": "hi", "risk_signals": {}}\n```'
    assert _extract_json(s)["ocr_text"] == "hi"


# Handles test extract json chatty.
def test_extract_json_chatty():
    assert _extract_json("Sure!\n{\"x\": true}\nHope that helps.") == {"x": True}


# Handles test extract json bad.
def test_extract_json_bad():
    assert _extract_json("no json here") is None


# Handles test transcribe idempotent.
def test_transcribe_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(perception.asr_client, "transcribe", lambda p: (calls.append(p) or "  नमस्ते  "))

    a = perception.transcribe_voice_note("vn_x", "ignored.mp3")
    b = perception.transcribe_voice_note("vn_x", "ignored.mp3")

    assert len(calls) == 1
    assert a == b
    assert a.text == "नमस्ते"
    assert perception.audio_cache_path("vn_x").exists()


# Handles test transcribe force recomputes.
def test_transcribe_force_recomputes(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    calls = []
    monkeypatch.setattr(perception.asr_client, "transcribe", lambda p: (calls.append(p) or "x"))
    perception.transcribe_voice_note("vn_y", "a.mp3")
    perception.transcribe_voice_note("vn_y", "a.mp3", force=True)
    assert len(calls) == 2


# Handles test perceive image parses and caches.
def test_perceive_image_parses_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    reply = (
        '```json\n{"ocr_text": "Verify now at bad-login.in", "description": "scam poster", '
        '"risk_signals": {"urls": ["bad-login.in"], "has_otp_or_pin": true, '
        '"has_verify_language": true, "payment_pressure": false}}\n```'
    )
    calls = []
    monkeypatch.setattr(perception.vision_client, "describe", lambda path, prompt: (calls.append(path) or reply))

    p = perception.perceive_image("img_x", "x.jpg")
    p2 = perception.perceive_image("img_x", "x.jpg")

    assert len(calls) == 1
    assert p == p2
    assert p.ocr_text == "Verify now at bad-login.in"
    assert p.risk.urls == ["bad-login.in"]
    assert p.risk.has_otp_or_pin and p.risk.has_verify_language
    assert not p.risk.payment_pressure
    assert perception.image_cache_path("img_x").exists()


# Handles test perceive image reencode fallback.
def test_perceive_image_reencode_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    orig = str(config.DATASET_DIR / "media" / "images" / "img_002.jpg")
    calls = []

# Handles fake.
    def fake(path, prompt):
        calls.append(str(path))
        if str(path) == orig:
            resp = httpx.Response(400, request=httpx.Request("POST", "http://x"))
            raise BadRequestError("bad", response=resp, body=None)
        return '{"ocr_text": "ok", "description": "d", "risk_signals": {}}'

    monkeypatch.setattr(perception.vision_client, "describe", fake)
    p = perception.perceive_image("img_002", orig)

    assert len(calls) == 2
    assert calls[1].endswith(".jpg") and calls[1] != orig
    assert p.ocr_text == "ok"


# Handles test perceive image parse failure is cached.
def test_perceive_image_parse_failure_is_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(perception.vision_client, "describe", lambda path, prompt: "totally not json")
    p = perception.perceive_image("img_bad", "x.jpg")
    assert p.risk.notes == "parse_failed"
    assert p.ocr_text == "totally not json"
    assert perception.image_cache_path("img_bad").exists()
