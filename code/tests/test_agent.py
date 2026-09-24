# Implements test agent.
import json
from types import SimpleNamespace

import pytest

from notif_router.agent import RoutingResult, _sanitize_evidence, _validate, route_message
from notif_router.data import DataStore
from notif_router.models import Message


# Handles store.
@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.load()


# Handles benign.
def _benign(store) -> Message:
    return Message(
        message_id="t_1", user_id="u_001", conversation_type="group", group_id="group_001",
        business_id=None, sender_user_id="u_002", created_at="2026-07-31 09:00",
        message_text="Good morning everyone, hope you all have a lovely day.",
        media_type=None, media_id=None, forwarded_count=0,
    )


# Handles resp.
def _resp(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


# Handles tc.
def _tc(cid, name, args):
    return SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments=json.dumps(args)))


# Defines the fake chat class.
class FakeChat:
# Initializes the instance.
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

# Handles call.
    def __call__(self, messages, role=None, tools=None, tool_choice=None, **kw):
        self.calls.append({"tools": tools is not None, "n_messages": len(messages)})
        return self.script.pop(0)



# Handles valid obj.
def _valid_obj():
    return {"message_id": "t_1", "action": "digest", "message_type": "greeting",
            "reason": "Harmless good-morning greeting from a group member.", "confidence": 0.8,
            "evidence_message_ids": "none"}


# Handles test validate accepts good object.
def test_validate_accepts_good_object():
    assert _validate(_valid_obj()) == []


# Handles test validate rejects bad fields.
@pytest.mark.parametrize("mut,bad_key", [
    ({"action": "escalate"}, "action"),
    ({"message_type": "banana"}, "message_type"),
    ({"confidence": 1.7}, "confidence"),
    ({"confidence": True}, "confidence"),
    ({"reason": "short"}, "reason"),
    ({"evidence_message_ids": "a b c"}, "evidence"),
])
def test_validate_rejects_bad_fields(mut, bad_key):
    obj = _valid_obj() | mut
    assert any(bad_key in e for e in _validate(obj))


# Handles test sanitize evidence drops hallucinated.
def test_sanitize_evidence_drops_hallucinated(store):
    real = next(iter(store.history_by_id))
    assert _sanitize_evidence(f"{real};message_9999", store) == real
    assert _sanitize_evidence("message_9999;message_8888", store) == "none"
    assert _sanitize_evidence([real, real], store) == real



# Handles test hard mute short circuits without calling llm.
def test_hard_mute_short_circuits_without_calling_llm(store):
# Handles boom.
    def boom(*a, **k):
        raise AssertionError("LLM must not be called when safety hard-mutes")

    res = route_message(store, store.message_by_id["msg_107"], chat=boom)
    assert res.source == "safety_hard_mute"
    assert res.action == "mute" and res.message_type == "scam"
    assert res.message_id == "msg_107"


# Handles test agent tool round then valid json.
def test_agent_tool_round_then_valid_json(store):
    msg = _benign(store)
    real = next(iter(store.history_by_id))
    obj = _valid_obj() | {"evidence_message_ids": f"{real};message_0000"}
    fc = FakeChat([
        _resp(tool_calls=[_tc("1", "get_user_profile", {}), _tc("2", "retrieve_evidence", {"top_k": 3})]),
        _resp(content=json.dumps(obj)),
    ])
    res = route_message(store, msg, chat=fc)

    assert res.source == "agent"
    assert res.action == "digest" and res.message_type == "greeting"
    assert res.message_id == "t_1"
    assert res.evidence_message_ids == real
    assert fc.calls[0]["tools"] is True
    assert fc.calls[1]["n_messages"] > fc.calls[0]["n_messages"]


# Handles test agent repairs invalid json.
def test_agent_repairs_invalid_json(store):
    fc = FakeChat([
        _resp(content='{"action": "digest"}'),
        _resp(content=json.dumps(_valid_obj())),
    ])
    res = route_message(store, _benign(store), chat=fc, max_iters=4)
    assert res.source == "agent" and res.action == "digest"
    assert len(fc.calls) == 2


# Handles test agent falls back after cap.
def test_agent_falls_back_after_cap(store):
    fc = FakeChat([_resp(content="not json at all")] * 3)
    res = route_message(store, _benign(store), chat=fc, max_iters=3)
    assert res.source == "fallback"
    assert res.action == "digest" and res.message_type == "unknown"
    assert res.evidence_message_ids == "none"


# Handles test result to row has exact columns.
def test_result_to_row_has_exact_columns(store):
    res = RoutingResult("t_1", "mute", "scam", "grounded reason here", 0.9, "none", "agent", 1)
    assert list(res.to_row()) == ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
