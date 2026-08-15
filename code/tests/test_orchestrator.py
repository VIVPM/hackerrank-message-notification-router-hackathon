import json
from types import SimpleNamespace

import pytest

from notif_router import config
from notif_router.agent import ACTIONS, TYPES
from notif_router.data import DataStore
from notif_router.models import Message
from notif_router.orchestrator import route

INJECTION_IDS = ["msg_107", "msg_108", "msg_109", "msg_110", "msg_095"]
LOOKALIKE_BUSINESS_IDS = ["msg_019", "msg_052", "msg_026"]


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.load()


def _resp(content=None, tool_calls=None):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=tool_calls))])


class ScriptedChat:
    """Answers each agent by its prompt marker; records which agents were invoked."""

    def __init__(self, safety_unsafe=False):
        self.agents_called = []
        self.safety_unsafe = safety_unsafe

    def __call__(self, messages, role=None, tools=None, tool_choice=None, **kw):
        sysp = messages[0]["content"]
        if "ROLE: TRIAGE" in sysp:
            self.agents_called.append("triage")
            return _resp(content=json.dumps({"conversation_type": "group", "media_type": None,
                                             "has_media_facts": False, "next": "safety"}))
        if "ROLE: SAFETY JUDGE" in sysp:
            self.agents_called.append("safety")
            if self.safety_unsafe:
                return _resp(content=json.dumps({"unsafe": True, "action": "mute", "message_type": "scam",
                                                 "reason": "Model judged this a phishing attempt.", "confidence": 0.9}))
            return _resp(content=json.dumps({"unsafe": False, "action": None, "message_type": None,
                                             "reason": "No scam indicators; benign message.", "confidence": 0.8}))
        if "ROLE: PERSONALISATION ROUTER" in sysp:
            self.agents_called.append("context")
            return _resp(content=json.dumps({"action": "digest", "message_type": "greeting",
                                             "confidence": 0.8, "rationale": "harmless greeting from a member"}))
        if "ROLE: EVIDENCE FINALIZER" in sysp:
            self.agents_called.append("evidence")
            return _resp(content=json.dumps({"evidence_message_ids": "none",
                                             "reason": "Harmless good-morning greeting from a group member; no action required."}))
        raise AssertionError("unexpected agent prompt")


def _benign() -> Message:
    return Message(
        message_id="t_1", user_id="u_001", conversation_type="group", group_id="group_001",
        business_id=None, sender_user_id="u_002", created_at="2026-07-31 09:00",
        message_text="Good morning everyone, hope you all have a lovely day.",
        media_type=None, media_id=None, forwarded_count=0,
    )


# ---------------------------------------------------- safety veto (critical scored behaviour)
@pytest.mark.parametrize("mid", INJECTION_IDS)
def test_injection_caught_at_safety_never_reaches_context(store, mid):
    fc = ScriptedChat()
    result, state = route(store, store.message_by_id[mid], chat=fc)

    assert result.action == "mute" and result.message_type == "scam"
    assert result.source == "safety_hard_mute"
    assert "context" not in fc.agents_called       # never reached the notify path
    assert "safety" not in fc.agents_called          # deterministic veto, no safety model call
    assert "context->evidence" not in state.handoffs


@pytest.mark.parametrize("mid", LOOKALIKE_BUSINESS_IDS)
def test_lookalike_business_resolves_to_mute_scam(store, mid):
    fc = ScriptedChat()
    result, state = route(store, store.message_by_id[mid], chat=fc)
    assert result.action == "mute" and result.message_type == "scam"
    assert result.source == "safety_hard_mute"
    assert "context" not in fc.agents_called


def test_safety_model_veto_also_short_circuits(store):
    fc = ScriptedChat(safety_unsafe=True)
    result, state = route(store, _benign(), chat=fc)
    assert result.action == "mute" and result.message_type == "scam"
    assert result.source == "safety_model_veto"
    assert fc.agents_called == ["triage", "safety"]   # context/evidence skipped
    assert "context" not in fc.agents_called


# ---------------------------------------------------- full path + per-model logging
def test_full_path_and_per_model_assignment(store):
    fc = ScriptedChat(safety_unsafe=False)
    result, state = route(store, _benign(), chat=fc)

    assert fc.agents_called == ["triage", "safety", "context", "evidence"]
    assert state.handoffs == ["triage->safety", "safety->context", "context->evidence", "evidence->output"]

    model_by_agent = {u["agent"]: u["model"] for u in state.model_usage}
    assert model_by_agent["triage"] == config.LIGHT_MODEL
    assert model_by_agent["evidence"] == config.LIGHT_MODEL
    assert model_by_agent["safety"] == config.ROUTER_MODEL
    assert model_by_agent["context"] == config.ROUTER_MODEL

    assert result.action in ACTIONS and result.message_type in TYPES
    assert 0.0 <= result.confidence <= 1.0
    assert list(result.to_row()) == ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]


def test_role_to_model_matches_config():
    # Guard the requirement that cheap agents use LIGHT, reasoning agents use ROUTER.
    assert config.model_for_role("light") == config.LIGHT_MODEL == "meta-llama/Llama-3.3-70B-Instruct"
    assert config.model_for_role("router") == config.ROUTER_MODEL == "zai-org/GLM-5.2"
