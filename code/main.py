# Main pipeline: route every message in dataset/messages.csv -> output.csv
import argparse
import csv
import json
import logging
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router import config
from notif_router.agent import ACTIONS, TYPES
from notif_router.cost import COST, print_spend_summary
from notif_router.data import DataStore
from notif_router.orchestrator import route

COLUMNS = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
DECISION_DIR = config.CACHE_DIR / "decisions"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# Handles decision path.
def _decision_path(mid: str) -> Path:
    return DECISION_DIR / f"{mid}.json"


# Handles load decision.
def _load_decision(mid: str):
    p = _decision_path(mid)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# Handles save decision.
def _save_decision(mid: str, row: dict) -> None:
    DECISION_DIR.mkdir(parents=True, exist_ok=True)
    _decision_path(mid).write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")


# Handles coerce row.
def _coerce_row(mid: str, row: dict) -> dict:
    try:
        conf = round(min(1.0, max(0.0, float(row.get("confidence")))), 3)
    except (TypeError, ValueError):
        conf = 0.5
    ev = str(row.get("evidence_message_ids") or "none").strip() or "none"
    return {
        "message_id": mid,
        "action": row.get("action") if row.get("action") in ACTIONS else "digest",
        "message_type": row.get("message_type") if row.get("message_type") in TYPES else "unknown",
        "reason": (str(row.get("reason") or "").strip() or "No specific signal available.")[:600],
        "confidence": conf,
        "evidence_message_ids": ev,
    }


# Handles route one.
def _route_one(store: DataStore, m, force: bool) -> tuple[dict, str]:
    decision = None if force else _load_decision(m.message_id)
    if decision is not None:
        return _coerce_row(m.message_id, decision), "cache"
    try:
        result, _state = route(store, m)
        row = _coerce_row(m.message_id, result.to_row())
        _save_decision(m.message_id, row)
        return row, result.source
    except Exception as exc:
        logging.getLogger("main").error("route failed for %s: %s", m.message_id, exc)
        return _coerce_row(m.message_id, {
            "action": "digest", "message_type": "unknown",
            "reason": f"Routing error ({type(exc).__name__}); defaulted to a safe digest.",
            "confidence": 0.3, "evidence_message_ids": "none"}), "error"


# Handles validate.
def _validate(rows: list[dict], store: DataStore, full: bool) -> list[str]:
    problems = []
    ids = [r["message_id"] for r in rows]
    if len(ids) != len(set(ids)):
        problems.append("duplicate message_ids")
    for r in rows:
        if r["action"] not in ACTIONS:
            problems.append(f"{r['message_id']}: bad action")
        if r["message_type"] not in TYPES:
            problems.append(f"{r['message_id']}: bad message_type")
        if not (0.0 <= r["confidence"] <= 1.0):
            problems.append(f"{r['message_id']}: confidence out of range")
    if full:
        expected = {m.message_id for m in store.messages}
        if set(ids) != expected:
            problems.append(f"expected all {len(expected)} message_ids, got {len(set(ids))}")
    return problems


# Handles main.
def main() -> int:
    ap = argparse.ArgumentParser(description="Route messages.csv -> output.csv")
    ap.add_argument("--limit", type=int, default=None, help="route only the first N messages")
    ap.add_argument("--concurrency", type=int, default=6, help="max messages in flight (default 6)")
    ap.add_argument("--force", action="store_true", help="ignore cached decisions")
    ap.add_argument("--output", default=str(config.OUTPUT_PATH), help="output CSV path")
    args = ap.parse_args()

    store = DataStore.load()
    messages = store.messages if args.limit is None else store.messages[: args.limit]
    total = len(messages)
    full_run = args.limit is None
    workers = max(1, args.concurrency)






    results: list[tuple[dict, str]] = [({}, "")] * total
    done = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_route_one, store, m, args.force): idx
                   for idx, m in enumerate(messages)}
        for fut in as_completed(futures):
            idx = futures[fut]
            results[idx] = fut.result()
            done += 1
            row, source = results[idx]
            print(f"[{done:>3}/{total}] {row['message_id']:9} -> {row['action']:6}/{row['message_type']:14} "
                  f"conf={row['confidence']:<5} [{source:16}] running=${COST.total_usd:.4f}")
    elapsed = time.perf_counter() - t0

    rows = [r for r, _ in results]
    cached = sum(1 for _, s in results if s == "cache")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    problems = _validate(rows, store, full_run)
    errors = sum(1 for _, s in results if s == "error")
    print()
    print(f"wrote {len(rows)} rows -> {out}   ({cached} cached, {len(rows) - cached} routed, {errors} errors)")
    print(f"  wall-clock: {elapsed:.1f}s  |  concurrency={workers}  |  "
          f"{elapsed / total:.2f}s/msg avg" if total else "")
    if not full_run:
        print(f"  NOTE: --limit {args.limit} is a PARTIAL run -- not a full submission; "
              "run without --limit for all 110 (cached rows are reused).")
    print("  validation:", "OK" if not problems else "FAILED -> " + "; ".join(problems))
    print()
    print_spend_summary()
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
