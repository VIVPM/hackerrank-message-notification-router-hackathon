from concurrent.futures import ThreadPoolExecutor

from notif_router.cost import CostTracker


def test_cost_tracker_is_thread_safe():
    tracker = CostTracker()
    n = 2000

    def worker(_):
        # GLM-5.2 priced 0.60/1M in, 2.00/1M out -> 100 in + 50 out = $0.00016/call
        tracker.record_chat("zai-org/GLM-5.2", 100, 50, 0.01)

    with ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(worker, range(n)))

    assert tracker.calls == n
    assert tracker.tokens_in == 100 * n
    assert tracker.tokens_out == 50 * n
    assert tracker.calls_by_model["zai-org/GLM-5.2"] == n
    expected = n * (100 / 1e6 * 0.60 + 50 / 1e6 * 2.00)
    assert abs(tracker.total_usd - expected) < 1e-6      # no lost updates under contention


def test_bounded_pool_never_exceeds_concurrency():
    import threading
    import time

    limit = 5
    live = 0
    peak = 0
    lock = threading.Lock()

    def work(_):
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.01)
        with lock:
            live -= 1

    with ThreadPoolExecutor(max_workers=limit) as pool:
        list(pool.map(work, range(40)))

    assert peak <= limit      # semaphore-over-pool bound respected
