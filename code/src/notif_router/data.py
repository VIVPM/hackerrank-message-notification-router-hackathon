"""Data-access layer: loads every dataset CSV and builds fast lookup indexes."""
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


@dataclass(frozen=True, slots=True)
class SenderTrust:
    """Aggregated signal about a sender's past interaction with one receiver."""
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


@dataclass(frozen=True, slots=True)
class ReactionRecord:
    """A past message joined with how the user reacted to it."""
    message: Message
    event: MessageEvent


@dataclass
class DataStore:
    # Primary tables
    users: dict[str, User] = field(default_factory=dict)
    groups: dict[str, Group] = field(default_factory=dict)
    businesses: dict[str, Business] = field(default_factory=dict)
    messages: list[Message] = field(default_factory=list)  # to route
    message_by_id: dict[str, Message] = field(default_factory=dict)

    # Relationship indexes
    _members: dict[tuple[str, str], GroupMember] = field(default_factory=dict)  # (user_id, group_id)
    members_by_group: dict[str, list[GroupMember]] = field(default_factory=lambda: defaultdict(list))
    _ubh: dict[tuple[str, str], UserBusinessHistory] = field(default_factory=dict)  # (user_id, business_id)

    # History + events
    history_by_id: dict[str, Message] = field(default_factory=dict)
    history_by_user: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_sender: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_business: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    history_by_group: dict[str, list[Message]] = field(default_factory=lambda: defaultdict(list))
    event_by_key: dict[tuple[str, str], MessageEvent] = field(default_factory=dict)  # (user_id, message_id)
    events_by_user: dict[str, list[MessageEvent]] = field(default_factory=lambda: defaultdict(list))

    # Notification load + media
    daily_summary: dict[str, list[DailyNotificationSummary]] = field(default_factory=lambda: defaultdict(list))
    images: dict[str, str] = field(default_factory=dict)          # image_id -> relative path
    voice_notes: dict[str, str] = field(default_factory=dict)     # voice_note_id -> relative path

    # ------------------------------------------------------------------ load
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

        # Media: parse the two id/path CSVs directly (only two columns each).
        import csv as _csv
        for name, dst in (("images.csv", s.images), ("voice_notes.csv", s.voice_notes)):
            with open(d / name, newline="", encoding="utf-8") as fh:
                for r in _csv.DictReader(fh):
                    id_col = next(c for c in r if c.endswith("_id"))
                    dst[r[id_col]] = r["file_path"]
        return s

    # ---------------------------------------------------------------- lookups
    def get_user(self, user_id: str) -> Optional[User]:
        return self.users.get(user_id)

    def get_group(self, group_id: str) -> Optional[Group]:
        return self.groups.get(group_id)

    def get_business(self, business_id: str) -> Optional[Business]:
        return self.businesses.get(business_id)

    def get_group_membership(self, user_id: str, group_id: str) -> Optional[GroupMember]:
        return self._members.get((user_id, group_id))

    def get_user_business_history(self, user_id: str, business_id: str) -> Optional[UserBusinessHistory]:
        return self._ubh.get((user_id, business_id))

    def get_media_path(self, media_id: str) -> Optional[Path]:
        """Absolute path to an image or voice-note file, or None if unknown."""
        rel = self.images.get(media_id) or self.voice_notes.get(media_id)
        return (config.DATASET_DIR / rel) if rel else None

    # ------------------------------------------------------------ derived joins
    def get_user_reactions(self, user_id: str) -> list[ReactionRecord]:
        """Every historical message this user received, joined with their reaction."""
        out: list[ReactionRecord] = []
        for ev in self.events_by_user.get(user_id, []):
            msg = self.history_by_id.get(ev.message_id)
            if msg is not None:
                out.append(ReactionRecord(msg, ev))
        return out

    def get_sender_trust(
        self, user_id: str, sender_user_id: str, group_id: Optional[str] = None
    ) -> SenderTrust:
        """How much this receiver has historically engaged with this sender."""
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
