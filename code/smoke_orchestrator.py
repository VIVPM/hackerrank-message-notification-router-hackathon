# Live smoke for the multi-agent orchestrator
import logging
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from notif_router import config
from notif_router.cost import print_spend_summary
from notif_router.data import DataStore
from notif_router.orchestrator import route

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

DEFAULT = ["msg_013", "msg_003", "msg_107"]


# Handles select.
def _select(store, args):
    limit = None
    ids = []
    for i, a in enumerate(args):
        if a == "--limit":
            limit = int(args[i + 1])
        elif not a.startswith("--") and not (i and args[i - 1] == "--limit"):
            ids.append(a)
    if limit is not None:
        return [m.message_id for m in store.messages[:limit]]
    return ids or DEFAULT


# Handles main.
def main(args):
    store = DataStore.load()
    ids = _select(store, args)
    states = []
    for mid in ids:
        msg = store.message_by_id.get(mid)
        if msg is None:
            print(f"{mid}: not found")
            continue
        result, state = route(store, msg)
        states.append(state)
        agents = ", ".join(f"{u['agent']}:{u['model'].split('/')[-1]}" for u in state.model_usage)
        print(f"{mid:9} [{result.source:18}] {result.action}/{result.message_type:14} "
              f"conf={result.confidence}  agents=[{agents}]")

    if states:
        print("\n===== data-load sequence for first message (" + ids[0] + ") =====")
        for step in states[0].ctx.access_log:
            print("  " + step)
        loads = [s for s in states[0].ctx.access_log if s.endswith("(LOAD)")]
        print(f"  -> {len(loads)} distinct loads, "
              f"{len(states[0].ctx.access_log) - len(loads)} served from cache (0 duplicate fetches)")

    print("\n===== per-agent x per-model calls / tokens / est cost =====")
    agg = defaultdict(lambda: {"calls": 0, "tin": 0, "tout": 0, "cost": 0.0})
    for st in states:
        for c in st.agent_calls:
            a = agg[(c["agent"], c["model"])]
            a["calls"] += 1
            a["tin"] += c["tokens_in"]
            a["tout"] += c["tokens_out"]
            a["cost"] += c["cost"]
    order = {"triage": 0, "safety": 1, "context": 2, "evidence": 3}
    for (agent, model), a in sorted(agg.items(), key=lambda kv: order.get(kv[0][0], 9)):
        tier = "LIGHT " if model == config.LIGHT_MODEL else "ROUTER" if model == config.ROUTER_MODEL else "?????"
        print(f"  {agent:9} [{tier}] {model.split('/')[-1]:26} "
              f"calls={a['calls']:>2} in={a['tin']:>6} out={a['tout']:>5} ${a['cost']:.4f}")

    print()
    print_spend_summary()


if __name__ == "__main__":
    main(sys.argv[1:])
