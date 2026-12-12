"""Benchmark real CPU fixture runs with a controlled lease clock."""
import json
import statistics
import time

from check_elastic import Recovery


def trial(interrupted):
    test = Recovery()
    test.setUp()
    try:
        start = time.perf_counter()
        test.start("guest", "guest2")
        test.step()
        overhead = []
        for _ in range(30):
            before = time.perf_counter()
            test.e.heartbeat("host", {"phase": "active"})
            overhead.append(time.perf_counter() - before)
        transition = None
        if interrupted:
            accepted = test.payload("host")
            test.a.submit("host", accepted)
            test.now += 7
            begin = time.perf_counter()
            test.e.heartbeat("host", {"phase": "active"})
            transition = time.perf_counter()-begin
            test.assertEqual(test.a.workers, ["host"])
        for _ in range(3):
            test.step()
        elapsed = time.perf_counter() - start
        test.compare_reference()
        event = test.a.db.execute("SELECT value FROM elastic_events ORDER BY id LIMIT 1").fetchone()
        return dict(cpu_elapsed_seconds=elapsed, commits=test.a.state["step"],
                    transition_seconds=transition, median_handler_heartbeat_ms=1000*statistics.median(overhead),
                    breakdown=json.loads(event[0]) if event else None)
    finally:
        test.tearDown()


runs = {name: [trial(interrupted) for _ in range(5)]
        for name, interrupted in (("uninterrupted", False), ("interrupted", True))}
print(json.dumps({"clock":"Injected 7 s lease advance, excluded from CPU wall time",
                  "network":"In-process coordinator, no WAN data transfer",
                  "successful_runs":10, "runs": runs}, indent=2))
