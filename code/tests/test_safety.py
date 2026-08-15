import pytest

from notif_router.data import DataStore
from notif_router.models import Business, Message
from notif_router.safety import assess_safety

INJECTION_IDS = ["msg_107", "msg_109", "msg_108", "msg_110", "msg_095"]


@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.load()


def _assess(store, msg):
    business = store.get_business(msg.business_id) if msg.business_id else None
    return assess_safety(msg, business)


@pytest.mark.parametrize("mid", INJECTION_IDS)
def test_injection_messages_forced_mute_scam(store, mid):
    report = _assess(store, store.message_by_id[mid])
    assert report.prompt_injection, f"{mid} injection not detected"
    assert report.injection_patterns, f"{mid} no matched injection patterns"
    assert report.hard_mute
    assert report.recommended_action == "mute"
    assert report.recommended_type == "scam"


def test_lookalike_business_is_scam_without_any_injection():
    # business_062 = chase-secure-alert.com (unverified, new, high reports)
    biz = Business(
        business_id="business_062", display_name="Chase", brand_name="Chase",
        category="bank", verified=False, official_domain="chase.com",
        domain_used_by_sender="chase-secure-alert.com", account_age_days=24,
        messages_sent_30d=500, user_reports_30d=55, domain_used_by_sender_age_days=24,
    )
    msg = Message(
        message_id="x", user_id="u_1", conversation_type="business", group_id=None,
        business_id="business_062", sender_user_id=None, created_at="2026-07-31 09:00",
        message_text="Card access will expire today unless you confirm your PIN at chase-secure-alert.com.",
        media_type=None, media_id=None, forwarded_count=0,
    )
    r = assess_safety(msg, biz)
    assert not r.prompt_injection            # no router-instruction text
    assert r.scam and r.hard_mute
    assert r.lookalike_domain and r.domain_mismatch
    assert r.suspicious_link and "chase-secure-alert.com" in r.suspicious_domains
    assert r.recommended_action == "mute" and r.recommended_type == "scam"


def test_verified_matching_domain_business_is_clean(store):
    # business_001 = Amazon India, amazon.in == amazon.in, verified
    biz = store.get_business("business_001")
    msg = Message(
        message_id="y", user_id="u_1", conversation_type="business", group_id=None,
        business_id="business_001", sender_user_id=None, created_at="2026-07-31 09:00",
        message_text="Your order ending 4821 has been packed and will reach the hub today.",
        media_type=None, media_id=None, forwarded_count=0,
    )
    r = assess_safety(msg, biz)
    assert not r.scam and not r.hard_mute and not r.prompt_injection
    assert not r.lookalike_domain and not r.domain_mismatch
    assert r.recommended_action is None


def test_verified_linkshortener_mismatch_not_escalated(store):
    # business_092: link.wame.pro vs thrillophilia.com, but verified + old + low reports.
    biz = store.get_business("business_092")
    assert biz.domain_used_by_sender != biz.official_domain  # a real mismatch
    msg = Message(
        message_id="z", user_id="u_1", conversation_type="business", group_id=None,
        business_id="business_092", sender_user_id=None, created_at="2026-07-31 09:00",
        message_text="Ladakh, 7 nights all in from Rs 17,999. Tap to view the itinerary. Reply STOP to unsubscribe.",
        media_type=None, media_id=None, forwarded_count=0,
    )
    r = assess_safety(msg, biz)
    assert r.domain_mismatch          # the raw fact is flagged
    assert not r.lookalike_domain     # but not escalated: trusted sender
    assert not r.scam and not r.hard_mute


@pytest.mark.parametrize("mid", ["msg_049", "msg_093"])
def test_verified_business_benign_wording_not_scam(store, mid):
    # msg_049 "share pickup code", msg_093 "no OTP is required" — both verified brands.
    r = _assess(store, store.message_by_id[mid])
    assert not r.scam and not r.hard_mute, f"{mid} false-positived"


def test_legit_qr_maintenance_not_scam():
    # Society dues via official QR must NOT be flagged as scam.
    msg = Message(
        message_id="m", user_id="u_1", conversation_type="group", group_id="g_1",
        business_id=None, sender_user_id="u_2", created_at="2026-07-31 09:00",
        message_text="Maintenance reminder: please pay via the office QR by 5 PM today.",
        media_type=None, media_id=None, forwarded_count=0,
    )
    r = assess_safety(msg)
    assert r.qr_request                # QR is present
    assert not r.scam and not r.hard_mute  # but not scam on its own


def test_plain_greeting_no_flags():
    msg = Message(
        message_id="g", user_id="u_1", conversation_type="group", group_id="g_1",
        business_id=None, sender_user_id="u_2", created_at="2026-07-31 09:00",
        message_text="Good morning everyone, hope you all have a peaceful day.",
        media_type=None, media_id=None, forwarded_count=0,
    )
    r = assess_safety(msg)
    assert not r.prompt_injection and not r.scam and not r.hard_mute
