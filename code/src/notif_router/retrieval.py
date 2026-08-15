"""Evidence retrieval: find historical messages relevant to an incoming message.

Scoped to the receiving user's own history, so each candidate carries that user's
past reaction (opened/replied/dismissed/muted/reported). Candidates are scored by
combining sender/group/business match, near-duplicate text or media, and reaction
strength. Feeds both the routing decision and the evidence_message_ids column.

Returns structured EvidenceCandidate objects ranked by score — never prose.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

from .data import DataStore
from .models import Message

# --- scoring weights (tunable) ----------------------------------------------
W_SENDER = 2.0
W_GROUP = 1.0
W_BUSINESS = 1.5
W_MEDIA_DUP = 3.0
W_TEXT_DUP = 3.0     # scaled by similarity, for near-duplicates (>= 0.8)
W_TEXT_SIM = 1.0     # scaled by similarity, for looser matches (>= min_text_sim)
W_REPORTED = 3.0
W_MUTED = 2.5
W_DISMISSED = 1.5
W_REPLIED = 1.0
W_OPENED = 0.3
NEAR_DUP = 0.8


@dataclass(frozen=True, slots=True)
class EvidenceCandidate:
    message_id: str
    score: float
    reasons: tuple[str, ...]
    text_similarity: float
    opened: bool
    replied: bool
    dismissed: bool
    muted: bool
    reported: bool


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


def _tokens(norm_text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", norm_text))


def _similarity(a_norm: str, a_tokens: set[str], b_norm: str) -> float:
    """Max of char-sequence ratio and token Jaccard (robust to word reordering)."""
    if not a_norm or not b_norm:
        return 0.0
    seq = SequenceMatcher(None, a_norm, b_norm).ratio()
    b_tokens = _tokens(b_norm)
    union = a_tokens | b_tokens
    jac = len(a_tokens & b_tokens) / len(union) if union else 0.0
    return max(seq, jac)


def retrieve_evidence(
    store: DataStore,
    message: Message,
    *,
    incoming_text: Optional[str] = None,
    top_k: int = 8,
    min_text_sim: float = 0.6,
) -> list[EvidenceCandidate]:
    """Ranked historical evidence for ``message`` and its receiving user.

    ``incoming_text`` overrides message.message_text for similarity — pass a voice
    transcript or image OCR here so media messages still match on content.
    """
    receiver = message.user_id
    text = incoming_text if incoming_text is not None else message.message_text
    inc_norm = _norm(text)
    inc_tokens = _tokens(inc_norm)

    out: list[EvidenceCandidate] = []
    for cand in store.history_by_user.get(receiver, []):
        if cand.message_id == message.message_id:
            continue

        score = 0.0
        reasons: list[str] = []

        if message.sender_user_id and cand.sender_user_id == message.sender_user_id:
            score += W_SENDER
            reasons.append("same_sender")
        if message.group_id and cand.group_id == message.group_id:
            score += W_GROUP
            reasons.append("same_group")
        if message.business_id and cand.business_id == message.business_id:
            score += W_BUSINESS
            reasons.append("same_business")
        if message.media_id and cand.media_id == message.media_id:
            score += W_MEDIA_DUP
            reasons.append("same_media")

        sim = _similarity(inc_norm, inc_tokens, _norm(cand.message_text))
        if sim >= NEAR_DUP:
            score += W_TEXT_DUP * sim
            reasons.append(f"near_duplicate_text({sim:.2f})")
        elif sim >= min_text_sim:
            score += W_TEXT_SIM * sim
            reasons.append(f"similar_text({sim:.2f})")

        # A candidate needs at least one context link to the incoming message;
        # a reaction alone (to an unrelated message) is not evidence.
        if not reasons:
            continue

        ev = store.event_by_key.get((receiver, cand.message_id))
        opened = replied = dismissed = muted = reported = False
        if ev is not None:
            opened, replied = bool(ev.message_opened), bool(ev.message_replied)
            dismissed, muted, reported = (
                bool(ev.notification_dismissed), bool(ev.muted_after_message), bool(ev.message_reported),
            )
            if reported:
                score += W_REPORTED
                reasons.append("user_reported")
            if muted:
                score += W_MUTED
                reasons.append("user_muted")
            if dismissed:
                score += W_DISMISSED
                reasons.append("user_dismissed")
            if replied:
                score += W_REPLIED
                reasons.append("user_replied")
            if opened and not (replied or dismissed):
                score += W_OPENED
                reasons.append("user_opened")

        out.append(EvidenceCandidate(
            message_id=cand.message_id,
            score=round(score, 4),
            reasons=tuple(reasons),
            text_similarity=round(sim, 4),
            opened=opened, replied=replied, dismissed=dismissed, muted=muted, reported=reported,
        ))

    out.sort(key=lambda c: c.score, reverse=True)
    return out[:top_k]
