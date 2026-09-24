# Implements test data.
import pytest

from notif_router.data import DataStore


# Handles store.
@pytest.fixture(scope="module")
def store() -> DataStore:
    return DataStore.load()


# Handles test row counts.
def test_row_counts(store):
    assert len(store.messages) == 110
    assert len(store.history_by_id) == 412
    assert len(store.event_by_key) == 412
    assert len(store.users) == 54
    assert len(store.businesses) == 110
    assert len(store.groups) == 23
    assert len(store._members) == 401
    assert len(store._ubh) == 106
    assert len(store.images) == 20
    assert len(store.voice_notes) == 13


# Handles test all message lookups resolve.
def test_all_message_lookups_resolve(store):
    for m in store.messages:
        assert store.get_user(m.user_id) is not None, m.message_id
        if m.sender_user_id:
            assert store.get_user(m.sender_user_id) is not None, m.message_id
        if m.group_id:
            assert store.get_group(m.group_id) is not None, m.message_id
            assert store.get_group_membership(m.user_id, m.group_id) is not None, m.message_id
        if m.business_id:
            assert store.get_business(m.business_id) is not None, m.message_id
        if m.media_type in ("image", "voice"):
            path = store.get_media_path(m.media_id)
            assert path is not None and path.exists(), m.message_id


# Handles test history events resolve.
def test_history_events_resolve(store):
    for (_user_id, message_id) in store.event_by_key:
        assert message_id in store.history_by_id


# Handles test user business history lookup.
def test_user_business_history_lookup(store):
    assert store.get_user_business_history("u_001", "business_001") is not None
    assert store.get_user_business_history("u_001", "no_such_biz") is None


# Handles test sender trust.
def test_sender_trust(store):
    m = next(x for x in store.messages if x.sender_user_id and x.group_id)
    trust = store.get_sender_trust(m.user_id, m.sender_user_id, m.group_id)
    assert trust.sender_user_id == m.sender_user_id
    assert trust.messages_to_user >= 0
    assert trust.avg_forwarded_count >= 0.0


# Handles test user reactions join.
def test_user_reactions_join(store):

    users_with_reactions = [u for u in store.users if store.get_user_reactions(u)]
    assert users_with_reactions
    for rec in store.get_user_reactions(users_with_reactions[0]):
        assert rec.event.message_id == rec.message.message_id
        assert rec.event.user_id == users_with_reactions[0]
