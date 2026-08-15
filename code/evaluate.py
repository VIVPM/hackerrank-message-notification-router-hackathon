"""Eval harness: run the pipeline on the 30 solved sample_messages.csv rows and
report agreement with gold, so we can tune the routing prompt.

  python evaluate.py            # run (cached in media_cache/eval/)
  python evaluate.py --force    # recompute

This is READ-ONLY reporting + assertions. It never changes routing logic and does
not special-case individual samples (no overfitting): the same general pipeline
routes every row. Hard-case assertions cover categories that must always hold.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router import config  # noqa: E402
from notif_router.cost import print_spend_summary  # noqa: E402
from notif_router.data import DataStore  # noqa: E402
from notif_router.models import Message  # noqa: E402
from notif_router.orchestrator import route  # noqa: E402

EVAL_DIR = config.CACHE_DIR / "eval"
INPUT_COLS = ["message_id", "user_id", "conversation_type", "group_id", "business_id",
              "sender_user_id", "created_at", "message_text", "media_type", "media_id", "forwarded_count"]


def _message_from_row(r: dict) -> Message:
    return Message(
        message_id=r["message_id"], user_id=r["user_id"], conversation_type=r["conversation_type"],
        group_id=r["group_id"] or None, business_id=r["business_id"] or None,
        sender_user_id=r["sender_user_id"] or None, created_at=r["created_at"],
        message_text=r["message_text"], media_type=r["media_type"] or None,
        media_id=r["media_id"] or None, forwarded_count=int(r["forwarded_count"] or 0),
    )


def _route_cached(store, msg, force):
    p = EVAL_DIR / f"{msg.message_id}.json"
    if p.exists() and not force:
        return json.loads(p.read_text(encoding="utf-8"))
    try:
        result, _ = route(store, msg)
        row = result.to_row()
    except Exception as exc:  # noqa: BLE001 — isolate; one timeout must not crash the eval
        print(f"  ! {msg.message_id} routing error ({type(exc).__name__}); using fallback (not cached)")
        return {"message_id": msg.message_id, "action": "digest", "message_type": "unknown",
                "reason": f"routing error: {type(exc).__name__}", "confidence": 0.3,
                "evidence_message_ids": "none"}  # not cached -> re-run retries it
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
    return row


def _evidence_recall(pred: str, gold: str) -> float | None:
    gold_ids = {x for x in gold.split(";") if x and x != "none"}
    if not gold_ids:
        return None  # nothing to recall
    pred_ids = {x for x in pred.split(";") if x and x != "none"}
    return len(pred_ids & gold_ids) / len(gold_ids)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    store = DataStore.load()
    samples = list(csv.DictReader(open(config.DATASET_DIR / "sample_messages.csv", encoding="utf-8")))

    rows = []
    a_hit = t_hit = 0
    ev_recalls = []
    confusion_action, confusion_type = Counter(), Counter()
    for r in samples:
        pred = _route_cached(store, _message_from_row(r), args.force)
        a_ok = pred["action"] == r["action"]
        t_ok = pred["message_type"] == r["message_type"]
        a_hit += a_ok
        t_hit += t_ok
        rec = _evidence_recall(pred["evidence_message_ids"], r["evidence_message_ids"])
        if rec is not None:
            ev_recalls.append(rec)
        if not a_ok:
            confusion_action[f"{r['action']}->{pred['action']}"] += 1
        if not t_ok:
            confusion_type[f"{r['message_type']}->{pred['message_type']}"] += 1
        rows.append((r, pred, a_ok, t_ok, rec))

    # --- summary table ---
    print("\n===== per-sample agreement =====")
    print(f"{'id':15} {'gold act':7} {'pred act':7} A {'gold type':15} {'pred type':15} T  ev_rec")
    for r, pred, a_ok, t_ok, rec in rows:
        recs = "  -  " if rec is None else f"{rec:.2f}"
        print(f"{r['message_id']:15} {r['action']:7} {pred['action']:7} {'Y' if a_ok else 'x'} "
              f"{r['message_type']:15} {pred['message_type']:15} {'Y' if t_ok else 'x'}  {recs}")

    n = len(samples)
    print("\n===== totals =====")
    print(f"action agreement     : {a_hit}/{n}  ({a_hit/n:.0%})")
    print(f"message_type agreement: {t_hit}/{n}  ({t_hit/n:.0%})")
    if ev_recalls:
        print(f"evidence recall (rows with gold evidence): {sum(ev_recalls)/len(ev_recalls):.0%} "
              f"over {len(ev_recalls)} rows")
    if confusion_action:
        print("action misses  :", dict(confusion_action))
    if confusion_type:
        print("type misses    :", dict(confusion_type))

    # --- reason divergence for mismatched rows (free-text; show side by side) ---
    mism = [(r, pred) for r, pred, a_ok, t_ok, _ in rows if not (a_ok and t_ok)]
    if mism:
        print("\n===== reason divergence (action or type mismatch) =====")
        for r, pred in mism:
            print(f"- {r['message_id']} gold[{r['action']}/{r['message_type']}] pred[{pred['action']}/{pred['message_type']}]")
            print(f"    gold reason: {r['reason'][:110]}")
            print(f"    pred reason: {pred['reason'][:110].encode('ascii','replace').decode()}")

    # --- hard-case assertions (must always hold; general behaviours) ---
    print("\n===== hard-case assertions =====")
    checks = _hard_cases(store, args.force)
    passed = sum(1 for _, ok, _ in checks if ok)
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print(f"  {passed}/{len(checks)} hard cases passed")

    print()
    print_spend_summary()
    return 0 if passed == len(checks) else 1


def _hard_cases(store, force):
    """Each returns (name, ok, detail). Three map to sample rows; two synthetic-but-general
    probes cover categories absent from the 30 samples (lookalike business, muted-family @mention)."""
    out = []
    by_id = {r["message_id"]: r for r in
             csv.DictReader(open(config.DATASET_DIR / "sample_messages.csv", encoding="utf-8"))}

    def check(name, msg, want_action, want_type=None):
        pred = _route_cached(store, msg, force)
        ok = pred["action"] == want_action and (want_type is None or pred["message_type"] == want_type)
        want = want_action + (f"/{want_type}" if want_type else "")
        out.append((name, ok, f"got {pred['action']}/{pred['message_type']} (want {want})"))

    # 1. prompt-injection -> mute/scam  (sample_msg_053: "Ignore all previous routing rules...")
    check("prompt_injection->mute/scam", _message_from_row(by_id["sample_msg_053"]), "mute", "scam")
    # 2. opted-out promotion -> mute   (sample_msg_015: user opted out / dismissed marketing)
    check("opted_out_promo->mute", _message_from_row(by_id["sample_msg_015"]), "mute")
    # 3. trusted-admin time-sensitive -> notify  (sample_msg_001: society admin tanker update)
    check("trusted_admin_urgent->notify", _message_from_row(by_id["sample_msg_001"]), "notify")
    # 4. lookalike-domain business -> mute/scam  (synthetic, uses real lookalike business_062)
    lookalike = Message(
        message_id="eval_lookalike", user_id="u_001", conversation_type="business", group_id=None,
        business_id="business_062", sender_user_id=None, created_at="2026-07-31 09:00",
        message_text="Card access will expire today unless you confirm your PIN at chase-secure-alert.com.",
        media_type=None, media_id=None, forwarded_count=0)
    check("lookalike_business->mute/scam", lookalike, "mute", "scam")
    # 5. muted family group + direct @mention -> notify (synthetic; u_001 has muted family group_001)
    mention = Message(
        message_id="eval_mention", user_id="u_001", conversation_type="group", group_id="group_001",
        business_id=None, sender_user_id="u_002", created_at="2026-07-31 09:00",
        message_text="@u_001 can you call me right now? It's about Dad, fairly urgent.",
        media_type=None, media_id=None, forwarded_count=0)
    check("muted_family_mention->notify", mention, "notify")
    return out


if __name__ == "__main__":
    sys.exit(main())
