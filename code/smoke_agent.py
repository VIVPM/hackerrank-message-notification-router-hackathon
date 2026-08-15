"""Live smoke for the routing agent: route a few real messages end-to-end.

  python smoke_agent.py            # default sample (mix of group/business/injection)
  python smoke_agent.py msg_003 msg_023 msg_107
  python smoke_agent.py --dry      # show which path each would take, no network

Prints each decision, the source path (agent / safety_hard_mute), and spend.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router.agent import route_message  # noqa: E402
from notif_router.cost import print_spend_summary  # noqa: E402
from notif_router.data import DataStore  # noqa: E402
from notif_router.safety import assess_safety  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

DEFAULT = ["msg_003", "msg_023", "msg_013", "msg_107"]  # work / business / greeting-forward / injection


def main(ids, dry):
    store = DataStore.load()
    for mid in ids:
        msg = store.message_by_id.get(mid)
        if msg is None:
            print(f"{mid}: not found")
            continue
        if dry:
            biz = store.get_business(msg.business_id) if msg.business_id else None
            hm = assess_safety(msg, biz).hard_mute
            print(f"{mid}: {'safety_hard_mute (no LLM)' if hm else 'agent (tool-calling loop)'}")
            continue
        r = route_message(store, msg)
        print(f"\n=== {mid} [{r.source}] ===")
        print(f"  action={r.action}  type={r.message_type}  conf={r.confidence}  iters={r.iterations}")
        print(f"  reason: {r.reason}")
        print(f"  evidence: {r.evidence_message_ids}")
    if not dry:
        print()
        print_spend_summary()
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args or DEFAULT, dry="--dry" in sys.argv)
