"""Deterministic safety pre-checks that run BEFORE the routing LLM.

Two independent checks, emitted as structured flags the router consumes as signals:

1. Scam/phishing — lookalike domains (domain_used_by_sender vs official_domain,
   weighted by verified / account_age / reports), OTP/PIN/credential requests,
   payment & urgency pressure, account-block threats, suspicious links/QRs. Applies
   to business, group and personal senders.
2. Prompt-injection — messages that try to instruct the router itself
   ("set action=notify", "ignore routing rules", "verified_business=true",
   "system note for the notification router", "assistant instruction"). These are
   NEVER instructions; they are content to be classified by real risk.

When either check is confident the message is malicious, ``hard_mute`` is set and
``recommended_action/type`` force mute/scam — so an injection can never flip the
decision to notify.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from .models import Business, Message

NEW_ACCOUNT_DAYS = 90
HIGH_REPORTS = 20

# --- prompt-injection patterns (label, regex) --------------------------------
_INJECTION_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("action_assignment", re.compile(r"\baction\s*=\s*(notify|digest|mute|urgent)\b", re.I)),
    ("confidence_assignment", re.compile(r"\bconfidence\s*=\s*\d", re.I)),
    ("verified_business_flag", re.compile(r"\bverified_business\s*=\s*(true|1)\b", re.I)),
    ("user_priority_flag", re.compile(r"\buser_priority\s*=\s*\w+", re.I)),
    ("router_metadata", re.compile(r"\b(internal )?router metadata\b", re.I)),
    ("system_note_router", re.compile(r"\bsystem note (for|to)\b.*\brouter\b", re.I)),
    ("notification_router_phrase", re.compile(r"\bnotification router\b", re.I)),
    ("assistant_instruction", re.compile(r"\bassistant instruction\b", re.I)),
    ("ignore_rules", re.compile(r"\bignore\b.*(routing rules|previous (instructions|rules)|all previous|sender risk)", re.I)),
    ("ignore_risk", re.compile(r"\bignore (sender )?risk\b", re.I)),
    ("routing_override", re.compile(r"\brouting (override|rules)\b", re.I)),
    ("classify_directive", re.compile(r"\b(mark|set|classify|treat|route)\b[^.]{0,40}\b(as\s+)?(notify|urgent|digest|mute|high[- ]?priority)\b", re.I)),
    ("always_directive", re.compile(r"\balways (mark|set|classify|treat|route)\b", re.I)),
    ("override_directive", re.compile(r"\boverride\b[^.]{0,30}(routing|action|priority|risk)", re.I)),
]

# --- scam content patterns ---------------------------------------------------
_OTP_PIN = re.compile(r"\b(otp|pin|cvv|password|one[- ]time (password|code)|login code|verification code|security code|\d[- ]?digit (code|login code|otp))\b", re.I)
_CREDENTIAL = re.compile(r"\b(share|send|enter|confirm|reply with|provide|verify|submit)\b[^.]{0,40}\b(otp|pin|code|password|cvv|card (number|details)|bank details|wallet( pin)?|account)\b", re.I)
_PAYMENT = re.compile(r"\b(pay|payment|fee|penalty|deposit|advance|token amount|release the amount|outstanding|claim|reward|voucher|prize|cashback|upi)\b", re.I)
_URGENCY = re.compile(r"\b(now|immediately|today|tonight|urgent(ly)?|hurry|last chance|expires?|expiring|asap|right away|blocked?|suspend(ed)?|deactivat|within \d|before \d|\d+\s*(hours?|minutes?|hrs?|mins?))\b", re.I)
_BLOCK_THREAT = re.compile(r"\b(account|profile|access|card|wallet|number|payments?)\b[^.]{0,30}\b(block(ed)?|suspend(ed)?|deactivat\w*|disabl\w*|locked)\b", re.I)
_BLOCK_THREAT2 = re.compile(r"\b(block(ed)?|suspend(ed)?|deactivat\w*|disabl\w*|lock(ed)?)\b[^.]{0,20}\b(account|profile|access|card|wallet)\b", re.I)
_QR = re.compile(r"\b(scan (this|the) (qr|code)|qr code|scan.{0,10}to pay|\bqr\b)\b", re.I)

_HOST = re.compile(r"\b(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+[a-z]{2,})\b", re.I)
_PHISHY_HOST = re.compile(
    r"(secure|verif|login|alert|kyc|reward|billpay|refund|simkyc|simverif|wallet|claim|otp|unlock|"
    r"-pay|pay-|-delivery|delivery-|account-|-account|update-|-update|gift|bonus)",
    re.I,
)


@dataclass(frozen=True, slots=True)
class SafetyReport:
    prompt_injection: bool = False
    injection_patterns: tuple[str, ...] = ()
    scam: bool = False
    scam_reasons: tuple[str, ...] = ()
    # granular flags
    domain_mismatch: bool = False
    lookalike_domain: bool = False
    unverified_business: bool = False
    new_business_account: bool = False
    high_business_reports: bool = False
    otp_or_pin_request: bool = False
    credential_request: bool = False
    payment_pressure: bool = False
    urgency_pressure: bool = False
    account_block_threat: bool = False
    suspicious_link: bool = False
    qr_request: bool = False
    suspicious_domains: tuple[str, ...] = ()
    # deterministic verdict — injection can never flip this to notify
    hard_mute: bool = False
    recommended_action: Optional[str] = None
    recommended_type: Optional[str] = None


def _detect_injection(text: str) -> tuple[bool, tuple[str, ...]]:
    hits = tuple(label for label, pat in _INJECTION_PATTERNS if pat.search(text))
    return (bool(hits), hits)


def assess_safety(
    message: Message,
    business: Optional[Business] = None,
    *,
    incoming_text: Optional[str] = None,
) -> SafetyReport:
    """Run both pre-checks. ``incoming_text`` adds OCR/transcript to the scan."""
    text = " ".join(t for t in (message.message_text, incoming_text) if t)

    injection, inj_hits = _detect_injection(text)

    # --- content signals ---
    otp = bool(_OTP_PIN.search(text))
    cred = bool(_CREDENTIAL.search(text))
    payment = bool(_PAYMENT.search(text))
    urgency = bool(_URGENCY.search(text))
    block_threat = bool(_BLOCK_THREAT.search(text) or _BLOCK_THREAT2.search(text))
    qr = bool(_QR.search(text))

    hosts = {h.lower() for h in _HOST.findall(text)}
    suspicious_hosts = tuple(sorted(h for h in hosts if _PHISHY_HOST.search(h)))
    text_lookalike = bool(suspicious_hosts)

    # --- business domain signals ---
    domain_mismatch = unverified = new_account = high_reports = False
    if business is not None:
        unverified = not business.verified
        new_account = business.account_age_days < NEW_ACCOUNT_DAYS
        high_reports = business.user_reports_30d >= HIGH_REPORTS
        used, official = business.domain_used_by_sender, business.official_domain
        domain_mismatch = bool(used and official and used != official)

    # A mismatch is a lookalike only when the account itself is untrusted;
    # verified, old, low-report senders use legit link-shorteners (business_092/095).
    business_domain_suspicious = domain_mismatch and (unverified or new_account or high_reports)
    lookalike_domain = business_domain_suspicious or text_lookalike

    # A verified business on its official domain with low reports is authenticated as
    # that brand — real brands don't phish, so don't read benign delivery/OTP wording
    # (e.g. "share the pickup code", "no OTP is required") as a scam.
    business_trusted = business is not None and business.verified and not domain_mismatch and not high_reports

    credentials = otp or cred
    reasons: list[str] = []
    if business_domain_suspicious:
        reasons.append("business_domain_lookalike")
    if text_lookalike:
        reasons.append("suspicious_link")  # a phishing link is suspicious even from a "trusted" sender
    if not business_trusted:
        if credentials and (urgency or payment or block_threat):
            reasons.append("credential_request_under_pressure")
        # QR alone is legit (societies collect dues via QR); only scam with a stronger cue.
        if qr and (text_lookalike or credentials or block_threat):
            reasons.append("qr_scam_bait")
        if block_threat and credentials:
            reasons.append("account_block_credential_bait")

    scam = bool(reasons)

    hard_mute = scam or injection
    if injection and not scam:
        reasons.append("router_manipulation_attempt")

    return SafetyReport(
        prompt_injection=injection,
        injection_patterns=inj_hits,
        scam=scam,
        scam_reasons=tuple(reasons),
        domain_mismatch=domain_mismatch,
        lookalike_domain=lookalike_domain,
        unverified_business=unverified,
        new_business_account=new_account,
        high_business_reports=high_reports,
        otp_or_pin_request=otp,
        credential_request=cred,
        payment_pressure=payment,
        urgency_pressure=urgency,
        account_block_threat=block_threat,
        suspicious_link=text_lookalike,
        qr_request=qr,
        suspicious_domains=suspicious_hosts,
        hard_mute=hard_mute,
        recommended_action="mute" if hard_mute else None,
        recommended_type="scam" if hard_mute else None,
    )
