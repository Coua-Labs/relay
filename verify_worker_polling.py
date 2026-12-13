"""Measure request count and readiness detection on a bounded loopback wait."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import statistics
from threading import Thread
from time import monotonic, sleep
from urllib.request import urlopen

from adaptive_worker import next_wait_delay


class Waiting(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        body = b"waiting" if monotonic() < self.server.ready_at else b"ready"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def measure(server, backed_off):
    delay = .01
    requests = 0
    server.ready_at = monotonic() + .8
    while True:
        with urlopen(f"http://127.0.0.1:{server.server_port}/assignment", timeout=2) as answer:
            requests += 1
            if answer.read() == b"ready":
                return requests, monotonic() - server.ready_at
        sleep(delay)
        if backed_off:
            delay = next_wait_delay(delay)


with ThreadingHTTPServer(("127.0.0.1", 0), Waiting) as server:
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        trials = [dict(fixed=measure(server, False), bounded=measure(server, True)) for _ in range(3)]
        assert all(trial["bounded"][0] < trial["fixed"][0] for trial in trials)
        assert all(trial["bounded"][1] < .2 for trial in trials)
        print(json.dumps(dict(trials=trials, fixed_median=statistics.median(t["fixed"][0] for t in trials),
                              bounded_median=statistics.median(t["bounded"][0] for t in trials)), indent=2))
    finally:
        server.shutdown()
        thread.join()
