# Implements test retrieval.
from notif_router.data import DataStore
from notif_router.models import Message, MessageEvent
from notif_router.retrieval import retrieve_evidence


# Handles msg.
def _msg(mid, user, text, *, sender=None, group=None, business=None, media_id=None, media_type=None):
    return Message(
        message_id=mid, user_id=user, conversation_type="group" if group else "personal",
        group_id=group, business_id=business, sender_user_id=sender,
        created_at="2026-07-01 09:00", message_text=text,
        media_type=media_type, media_id=media_id, forwarded_count=0,
    )


# Handles ev.
def _ev(user, mid, *, opened=0, replied=0, dismissed=0, muted=0, reported=0):
    return MessageEvent(user, mid, opened, replied, None, dismissed, muted, reported)


# Handles store.
def _store(messages, events):
    s = DataStore()
    for m in messages:
        s.history_by_id[m.message_id] = m
        s.history_by_user[m.user_id].append(m)
        if m.sender_user_id:
            s.history_by_sender[m.sender_user_id].append(m)
        if m.group_id:
            s.history_by_group[m.group_id].append(m)
        if m.business_id:
            s.history_by_business[m.business_id].append(m)
    for e in events:
        s.event_by_key[(e.user_id, e.message_id)] = e
        s.events_by_user[e.user_id].append(e)
    return s


# Handles test repeated goodmorning forward retrieves dismissed and muted.
def test_repeated_goodmorning_forward_retrieves_dismissed_and_muted():
    gm = "Good morning all. Stay positive, keep smiling and share blessings with everyone."
    history = [
        _msg("h1", "u_1", gm, sender="u_9", group="g_1"),
        _msg("h2", "u_1", "Good morning everyone. Stay positive and keep smiling, share blessings.",
             sender="u_9", group="g_1"),

        _msg("h3", "u_1", "Bus leaves at 7:35 sharp tomorrow from gate 2.", sender="u_5", group="g_2"),
    ]
    events = [
        _ev("u_1", "h1", dismissed=1),
        _ev("u_1", "h2", muted=1),
        _ev("u_1", "h3", opened=1, replied=1),
    ]
    store = _store(history, events)
    incoming = _msg("in1", "u_1", "Good morning all. Stay positive and keep smiling, share blessings with all.",
                    sender="u_9", group="g_1")

    cands = retrieve_evidence(store, incoming)
    ids = [c.message_id for c in cands]

    assert ids[:2] == ["h1", "h2"] or set(ids[:2]) == {"h1", "h2"}
    assert "h3" not in ids
    by_id = {c.message_id: c for c in cands}
    assert by_id["h1"].dismissed and any(r.startswith(("near_duplicate", "similar")) for r in by_id["h1"].reasons)
    assert "user_dismissed" in by_id["h1"].reasons
    assert by_id["h2"].muted and "user_muted" in by_id["h2"].reasons


# Handles test repeated wallet kyc scam retrieves reported.
def test_repeated_wallet_kyc_scam_retrieves_reported():
    scam = "Verify your wallet PIN now at pay-check-secure.com to keep payments active."
    history = [
        _msg("s1", "u_2", "Confirm your wallet PIN at pay-check-secure.com or payments will stop.",
             sender="u_88", group="g_5"),
        _msg("s2", "u_2", "Lunch is ready, come home whenever.", sender="u_3"),
    ]
    events = [
        _ev("u_2", "s1", reported=1),
        _ev("u_2", "s2", opened=1, replied=1),
    ]
    store = _store(history, events)
    incoming = _msg("in2", "u_2", scam, sender="u_88", group="g_5")

    cands = retrieve_evidence(store, incoming)
    assert cands, "expected at least one candidate"
    top = cands[0]
    assert top.message_id == "s1"
    assert top.reported and "user_reported" in top.reasons
    assert top.text_similarity >= 0.6
    assert "s2" not in [c.message_id for c in cands]


# Handles test same sender without text match still retrieved.
def test_same_sender_without_text_match_still_retrieved():
    history = [_msg("a1", "u_3", "totally different words here", sender="u_7", group="g_9")]
    store = _store(history, [_ev("u_3", "a1", opened=1)])
    incoming = _msg("in3", "u_3", "nothing alike at all", sender="u_7", group="g_9")

    cands = retrieve_evidence(store, incoming)
    assert [c.message_id for c in cands] == ["a1"]
    assert "same_sender" in cands[0].reasons and "same_group" in cands[0].reasons


# Handles test no history returns empty.
def test_no_history_returns_empty():
    store = _store([], [])
    incoming = _msg("in4", "u_x", "hello", sender="u_1")
    assert retrieve_evidence(store, incoming) == []
