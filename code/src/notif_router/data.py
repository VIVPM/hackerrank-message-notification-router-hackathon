# Data-access layer: loads every dataset CSV and builds fast lookup indexes
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import config
from .models import (
    Business,
    DailyNotificationSummary,
    Group,
    GroupMember,
    Message,
    MessageEvent,
    User,
    UserBusinessHistory,
    load_rows,
)


# Defines the sender trust class.
@dataclass(frozen=True, slots=True)
class SenderTrust:
    sender_user_id: str
    is_group_admin: bool
    group_role: Optional[str]
    messages_to_user: int
    user_opened: int
    user_replied: int
    user_dismissed: int
    user_muted: int
    user_reported: int
    avg_forwarded_count: float


# Defines the reaction record class.
@dataclass(frozen=True, slots=True)
class ReactionRecord:
    message: Message
    event: MessageEvent


# Defines the data store class.
@dataclass
class DataStore:

    users: dict[str, User] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    businesses: dict[str, Business] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)
    message_by_id: dict[str, Message] = field(default_factory=dict)


    _members: dict[tuple[str, str], GroupMember] = field(default_factory=dict)
    members_by_group: dict[str, list[GroupMember]] = field(default_factory=lambda: defaultdict(list))
    _ubh: dict[tuple[str, str], UserBusinessHistory] = field(default_factory=dict)


    history_by_id: dict[str, Message] = field(default_factory=dict)
    history_by_user: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_sender: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_business: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_group: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    event_by_key: dict[tuple[str, str], MessageEvent] = field(default_factory=dict)
    events_by_user: dict[str, list[MessageEvent]] = field(default_factory=lambda: defaultdict(list))


    daily_summary: dict[str, list[DailyNotificationSummary]] = field(default_factory=lambda: defaultdict(list))
    images: dict[str, str] = field(default_factory=dict)
    voice_notes: dict[str, str] = field(default_factory=dict)


# Handles load.
    @classmethod
    def load(cls, dataset_dir: Path | None = None) -> "DataStore":
        d = dataset_dir or config.DATASET_DIR
        s = cls()

        s.users = {u.user_id: u for u in load_rows(d / "users.csv", User)}
        s.groups = {g.group_id: g for g in load_rows(d / "groups.csv", Group)}
        s.businesses = {b.business_id: b for b in load_rows(d / "business_accounts.csv", Business)}

        for m in load_rows(d / "group_members.csv", GroupMember):
            s._members[(m.user_id, m.group_id)] = m
            s.members_by_group[m.group_id].append(m)

        for h in load_rows(d / "user_business_history.csv", UserBusinessHistory):
            s._ubh[(h.user_id, h.business_id)] = h

        for msg in load_rows(d / "message_history.csv", Message):
            s.history_by_id[msg.message_id] = msg
            s.history_by_user[msg.user_id].append(msg)
            if msg.sender_user_id:
                s.history_by_sender[msg.sender_user_id].append(msg)
            if msg.business_id:
                s.history_by_business[msg.business_id].append(msg)
            if msg.group_id:
                s.history_by_group[msg.group_id].append(msg)

        for ev in load_rows(d / "message_events.csv", MessageEvent):
            s.event_by_key[(ev.user_id, ev.message_id)] = ev
            s.events_by_user[ev.user_id].append(ev)

        for row in load_rows(d / "daily_notification_summary.csv", DailyNotificationSummary):
            s.daily_summary[row.user_id].append(row)

        for msg in load_rows(d / "messages.csv", Message):
            s.messages.append(msg)
            s.message_by_id[msg.message_id] = msg


        import csv as _csv
        for name, dst in (("images.csv", s.images), ("voice_notes.csv", s.voice_notes)):
            with open(d / name, newline="", encoding="utf-8") as fh:
                for r in _csv.DictReader(fh):
                    id_col = next(c for c in r if c.endswith("_id"))
                    dst[r[id_col]] = r["file_path"]
        return s


# Handles get user.
    def get_user(self, user_id: str) -> Optional[User]:
        return self.users.get(user_id)

# Handles get group.
    def get_group(self, group_id: str) -> Optional[Group]:
        return self.groups.get(group_id)

# Handles get business.
    def get_business(self, business_id: str) -> Optional[Business]:
        return self.businesses.get(business_id)

# Handles get group membership.
    def get_group_membership(self, user_id: str, group_id: str) -> Optional[GroupMember]:
        return self._members.get((user_id, group_id))

# Handles get user business history.
    def get_user_business_history(self, user_id: str, business_id: str) -> Optional[UserBusinessHistory]:
        return self._ubh.get((user_id, business_id))

# Handles get media path.
    def get_media_path(self, media_id: str) -> Optional[Path]:
        rel = self.images.get(media_id) or self.voice_notes.get(media_id)
        return (config.DATASET_DIR / rel) if rel else None


# Handles get user reactions.
    def get_user_reactions(self, user_id: str) -> list[ReactionRecord]:
        out: list[ReactionRecord] = []
        for ev in self.events_by_user.get(user_id, []):
            msg = self.history_by_id.get(ev.message_id)
            if msg is not None:
                out.append(ReactionRecord(msg, ev))
        return out

# Handles get sender trust.
    def get_sender_trust(
        self, user_id: str, sender_user_id: str, group_id: Optional[str] = None
    ) -> SenderTrust:
        role: Optional[str] = None
        is_admin = False
        if group_id:
            member = self.get_group_membership(sender_user_id, group_id)
            if member is not None:
                role = member.role
                is_admin = member.role == "admin"

        hist = [m for m in self.history_by_sender.get(sender_user_id, []) if m.user_id == user_id]
        opened = replied = dismissed = muted = reported = fwd_total = 0
        for m in hist:
            fwd_total += m.forwarded_count
            ev = self.event_by_key.get((user_id, m.message_id))
            if ev is not None:
                opened += ev.message_opened
                replied += ev.message_replied
                dismissed += ev.notification_dismissed
                muted += ev.muted_after_message
                reported += ev.message_reported
        n = len(hist)
        return SenderTrust(
            sender_user_id=sender_user_id,
            is_group_admin=is_admin,
            group_role=role,
            messages_to_user=n,
            user_opened=opened,
            user_replied=replied,
            user_dismissed=dismissed,
            user_muted=muted,
            user_reported=reported,
            avg_forwarded_count=(fwd_total / n) if n else 0.0,
        )
