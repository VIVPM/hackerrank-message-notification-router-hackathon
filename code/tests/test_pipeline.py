# Implements test pipeline.
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import main


# Handles store.
def _store(ids):
    return SimpleNamespace(messages=[SimpleNamespace(message_id=i) for i in ids])


# Handles test columns exact order.
def test_columns_exact_order():
    assert main.COLUMNS == ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]


# Handles test coerce bad action and type default.
def test_coerce_bad_action_and_type_default():
    r = main._coerce_row("m1", {"action": "escalate", "message_type": "banana",
                                "reason": "grounded reason text", "confidence": 0.9,
                                "evidence_message_ids": "message_0001"})
    assert r["action"] == "digest" and r["message_type"] == "unknown"
    assert r["message_id"] == "m1"
    assert list(r) == main.COLUMNS


# Handles test coerce confidence clamp and evidence default.
def test_coerce_confidence_clamp_and_evidence_default():
    r = main._coerce_row("m2", {"action": "mute", "message_type": "scam",
                                "reason": "grounded reason text", "confidence": 1.7,
                                "evidence_message_ids": ""})
    assert r["confidence"] == 1.0
    assert r["evidence_message_ids"] == "none"


# Handles test coerce confidence nonnumeric defaults.
def test_coerce_confidence_nonnumeric_defaults():
    r = main._coerce_row("m3", {"action": "notify", "message_type": "urgent",
                                "reason": "grounded reason text", "confidence": None,
                                "evidence_message_ids": "message_0001;message_0002"})
    assert r["confidence"] == 0.5
    assert r["evidence_message_ids"] == "message_0001;message_0002"


# Handles test validate ok.
def test_validate_ok():
    rows = [main._coerce_row("a", {"action": "notify", "message_type": "urgent",
                                   "reason": "grounded reason text", "confidence": 0.8,
                                   "evidence_message_ids": "none"})]
    assert main._validate(rows, _store(["a"]), full=True) == []


# Handles test validate flags duplicate and missing.
def test_validate_flags_duplicate_and_missing():
    good = {"action": "digest", "message_type": "greeting", "reason": "grounded reason text",
            "confidence": 0.7, "evidence_message_ids": "none"}
    rows = [main._coerce_row("a", good), main._coerce_row("a", good)]
    problems = main._validate(rows, _store(["a", "b"]), full=True)
    assert any("duplicate" in p for p in problems)
    assert any("message_ids" in p for p in problems)
