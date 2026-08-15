"""Typed row models for every dataset CSV, plus a generic annotation-driven loader.

Dataclass field names must match CSV column headers exactly; the loader coerces
each value using the field's type hint (int / bool / str / Optional[...]).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, TypeVar, Union, get_args, get_origin, get_type_hints

T = TypeVar("T")

_TRUE = {"1", "true", "True", "yes"}


def _coerce(annotation, raw: str):
    origin = get_origin(annotation)
    if origin is Union:  # Optional[X] == Union[X, None]
        if raw is None or raw == "":
            return None
        inner = next(a for a in get_args(annotation) if a is not type(None))
        return _coerce(inner, raw)
    if annotation is int:
        return int(raw)
    if annotation is bool:
        return raw.strip() in _TRUE
    return raw  # str (empty string stays "")


def load_rows(path: Path, cls: type[T]) -> Iterator[T]:
    """Yield instances of ``cls`` from a CSV, coercing by type hint."""
    hints = get_type_hints(cls)
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            yield cls(**{name: _coerce(hints[name], row[name]) for name in hints})


@dataclass(frozen=True, slots=True)
class User:
    user_id: str
    do_not_disturb_window: str
    messages_opened_30d: int
    messages_replied_30d: int
    notifications_dismissed_30d: int
    messages_reported_30d: int


@dataclass(frozen=True, slots=True)
class Group:
    group_id: str
    group_name: str
    group_type: str
    member_count: int
    admin_count: int
    created_at: str
    messages_30d: int


@dataclass(frozen=True, slots=True)
class GroupMember:
    group_id: str
    user_id: str
    role: str
    joined_at: str
    messages_sent_30d: int
    messages_read_30d: int
    replies_sent_30d: int
    notifications_dismissed_30d: int
    group_muted_by_user: bool


@dataclass(frozen=True, slots=True)
class Business:
    business_id: str
    display_name: str
    brand_name: str
    category: str
    verified: bool
    official_domain: Optional[str]
    domain_used_by_sender: Optional[str]
    account_age_days: int
    messages_sent_30d: int
    user_reports_30d: int
    domain_used_by_sender_age_days: Optional[int]


@dataclass(frozen=True, slots=True)
class UserBusinessHistory:
    user_id: str
    business_id: str
    why_user_knows_account: str
    last_activity_at: Optional[str]
    allows_promotions: bool
    promotions_opted_out_at: Optional[str]
    activity_count_180d: int
    messages_opened_30d: int
    messages_dismissed_30d: int
    messages_replied_30d: int
    last_reply_at: Optional[str]


@dataclass(frozen=True, slots=True)
class Message:
    """Row from messages.csv (to route) and message_history.csv (same schema)."""
    message_id: str
    user_id: str
    conversation_type: str
    group_id: Optional[str]
    business_id: Optional[str]
    sender_user_id: Optional[str]
    created_at: str
    message_text: str
    media_type: Optional[str]
    media_id: Optional[str]
    forwarded_count: int


@dataclass(frozen=True, slots=True)
class MessageEvent:
    user_id: str
    message_id: str
    message_opened: bool
    message_replied: bool
    reaction_time_minutes: Optional[int]
    notification_dismissed: bool
    muted_after_message: bool
    message_reported: bool


@dataclass(frozen=True, slots=True)
class DailyNotificationSummary:
    user_id: str
    date: str
    notifications_sent: int
    notifications_dismissed: int
