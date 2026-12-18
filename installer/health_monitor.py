"""Record scheduled authenticated health observations without storing credentials."""
import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def desktop_probe(directory):
    info = json.loads((directory / "gui-service.json").read_bytes())
    if type(info["port"]) is not int or not 0 < info["port"] < 65536:
        raise ValueError("Invalid desktop service port")
    request = Request(f"http://127.0.0.1:{info['port']}/api/health",
                      headers={"X-SE315-Key": info["key"]})
    with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=4) as response:
        result = json.load(response)
    status = result.get("status")
    return status == "ok", status or "invalid_response"


def summarize(events, interval):
    uptime = sum(event["ok"] is True for event in events)
    missed = sum(event["ok"] is None for event in events)
    failures = len(events) - uptime - missed
    outages = []
    for event in events:
        stamp = event["scheduled_unix"]
        if event["ok"] is False:
            if not outages or outages[-1]["end_unix"] is not None:
                outages.append({"start_unix": stamp, "end_unix": None, "failed_slots": 0})
            outages[-1]["failed_slots"] += 1
        elif event["ok"] is True and outages and outages[-1]["end_unix"] is None:
            outages[-1]["end_unix"] = stamp
            outages[-1]["recovery_interval_seconds"] = stamp - outages[-1]["start_unix"]
    availability = 100 * uptime / len(events)
    return {"scheduled_slots": len(events), "successful_checks": uptime, "failed_checks": failures,
            "missed_slots": missed, "slot_seconds": interval,
            "scheduled_window_start_unix": events[0]["scheduled_unix"],
            "scheduled_window_end_unix": events[-1]["scheduled_unix"] + interval,
            "sampled_downtime_seconds": failures * interval,
            "availability_percent": availability, "target_percent": 95, "target_met": availability >= 95,
            "observed_outages": outages}


def monitor(directory, output, minutes, interval):
    events = []
    start, stamp = time.monotonic(), time.time()
    deadline = minutes * 60
    with output.open("x", encoding="utf-8") as stream:
        for offset in range(0, deadline, interval):
            delay = start + offset - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            began = time.monotonic()
            if began - start - offset >= interval:
                ok, reason = None, "monitor_missed_slot"
            else:
                try:
                    ok, reason = desktop_probe(directory)
                except HTTPError as error:
                    ok, reason = False, f"http_{error.code}"
                except (OSError, ValueError, KeyError, TypeError):
                    ok, reason = False, "controller_unreachable_or_invalid"
            event = {"scheduled_unix": stamp + offset, "ok": ok, "result": reason,
                     "probe_seconds": time.monotonic() - began}
            events.append(event)
            stream.write(json.dumps(event) + "\n")
            stream.flush()
        time.sleep(max(0, start + deadline - time.monotonic()))
    return summarize(events, interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON Lines observation file")
    parser.add_argument("--minutes", type=int, required=True)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()
    if args.interval < 5 or args.minutes < 1 or args.minutes * 60 % args.interval:
        parser.error("Use complete observation slots with an interval of at least five seconds.")
    print(json.dumps(monitor(args.state_dir, args.output, args.minutes, args.interval), indent=2))


if __name__ == "__main__":
    main()
