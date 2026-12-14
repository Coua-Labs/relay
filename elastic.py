"""Durable membership and whole-attempt recovery for elastic jobs."""

import json
import time

from execution import Selection, choose, compatible, estimate


class ElasticSelection(Selection):
    def __init__(self, authority, tensor_bytes):
        super().__init__(authority, tensor_bytes)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS elastic_state (id INTEGER PRIMARY KEY, value BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS elastic_devices (role TEXT PRIMARY KEY, value BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS elastic_events (id INTEGER PRIMARY KEY, value BLOB NOT NULL);
            CREATE TABLE IF NOT EXISTS abandoned_receipts
                (step INTEGER, generation INTEGER, worker TEXT, digest TEXT, targets INTEGER,
                 PRIMARY KEY(step,generation,worker));
        """)
        row = self.db.execute("SELECT value FROM elastic_state WHERE id=1").fetchone()
        self.settings = json.loads(row[0]) if row else {}
        self.leases = {role: json.loads(value) for role, value in self.db.execute("SELECT role,value FROM elastic_devices")}
        self.clock = time.time
        self.started = self.clock()
        self.dispatches = {}
        self.latest_prediction = None
        self.profiled_step = None

    @property
    def generation(self):
        return self.settings.get("generation", 0)

    def save_settings(self, settings):
        self.db.execute("INSERT OR REPLACE INTO elastic_state VALUES(1,?)", (json.dumps(settings),))

    def start(self, options):
        if self.plan:
            return self.plan
        policy = {}
        for key, default, lo, hi in (("lease_seconds", 15, 6, 180), ("cooldown", 45, 0, 600)):
            value = options.get(key, default)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError("Invalid timeout or cooldown.")
            policy[key] = value
        self.settings = dict(policy, generation=0, history=options.get("history", []),
                             manual=options.get("manual", []), changed=self.clock())
        # Include lease policy, first plan and selected membership in the same SQLite transaction.
        self.authority.on_initial_selection = lambda: self.save_settings(self.settings)
        try:
            plan = super().start(options)
        finally:
            self.authority.on_initial_selection = None
        for role in plan["selected"]:
            if role not in self.leases:
                self.remember(role, "profiling")
        return plan

    def remember(self, role, phase, *, step=None, assignment=None):
        previous = self.leases.get(role, {})
        value = dict(phase=phase, stamp=self.clock(), step=step, assignment=assignment)
        durable = phase != previous.get("phase") or value["stamp"] - previous.get("saved", 0) >= 6
        value["saved"] = value["stamp"] if durable else previous.get("saved", 0)
        if durable:
            with self.db:
                self.db.execute("INSERT OR REPLACE INTO elastic_devices VALUES(?,?)", (role, json.dumps(value)))
        self.leases[role] = value

    def dispatched(self, role, assignment):
        identity = assignment["assignment"]
        if self.dispatches.get(role, {}).get("assignment") != identity:
            self.dispatches[role] = dict(step=assignment["step"], assignment=identity,
                                         generation=self.generation, stamp=self.clock())

    def heartbeat(self, role, value):
        if role not in self.roles or not isinstance(value, dict):
            raise ValueError("Unknown device.")
        phase = value.get("phase")
        if phase not in ("enrolled", "waiting", "profiling", "active", "paused", "stopped", "unavailable"):
            raise ValueError("Invalid lifecycle state.")
        prior = self.leases.get(role, {}).get("phase")
        if prior == "revoked" or prior == "stopped" and phase != "enrolled":
            return self.status(role)
        step = value.get("step")
        assignment = value.get("assignment")
        self.remember(role, phase, step=step if type(step) is int else None,
                      assignment=assignment if isinstance(assignment, str) and len(assignment) == 64 else None)
        self.tick()
        return self.status(role)

    def revoke(self, role):
        if role not in self.roles[1:]:
            raise ValueError("Select an enrolled guest.")
        self.remember(role, "revoked")
        self.tick()

    def allow(self, role, allowed):
        if self.mode != "manual" or role not in self.roles[1:] or type(allowed) is not bool:
            raise ValueError("Select a guest in a manual shared session.")
        roles = set(self.settings.get("manual", []))
        roles.add(role) if allowed else roles.discard(role)
        settings = dict(self.settings, manual=sorted(roles))
        with self.db:
            self.save_settings(settings)
        self.settings = settings
        self.tick()

    def lifecycle(self, role):
        lease = self.leases.get(role)
        if lease is None:
            return "enrolled"
        phase = lease["phase"]
        if phase in ("paused", "stopped", "revoked", "unavailable"):
            return phase
        if self.clock() - max(lease["stamp"], self.started) > self.settings.get("lease_seconds", 15):
            return "disconnected"
        dispatch = self.dispatches.get(role)
        if dispatch and dispatch["generation"] == self.generation and dispatch["step"] == self.authority.state["step"]:
            predicted = (self.plan.get("seconds") or 0) / max(1, self.job["steps"])
            if self.clock() - dispatch["stamp"] > max(1800, 5 * predicted):
                if role not in {row[0] for row in self.authority.current_receipts()}:
                    return "stalled"
        if role not in self.authority.workers and phase not in ("waiting", "enrolled"):
            return "standby"
        return phase

    def devices(self):
        return [dict(d, lifecycle=self.lifecycle(d["role"])) for d in super().devices()]

    def status(self, role):
        value = super().status(role)
        workers = self.authority.workers if self.plan else []
        info = dict(elastic=True, generation=self.generation, active=workers)
        if role != "host":
            info["lifecycle"] = self.lifecycle(role)
            info["dispatch"] = self.dispatches.get(role)
            info["committed_receipts"] = self.db.execute("SELECT count(*) FROM receipts WHERE worker=? AND step<?",
                                                       (role, self.authority.state["step"])).fetchone()[0]
        else:
            events = self.db.execute("SELECT value FROM elastic_events ORDER BY id DESC LIMIT 20")
            history = [json.loads(raw) for (raw,) in events]
            step = self.authority.state["step"]
            if self.plan and self.profiled_step != step:
                self.profiled_step = step
                current = [d for d in self.devices() if d["role"] in workers]
                job = dict(self.job, steps=self.authority.config["max_steps"] - step)
                if job.get("worker_program"):
                    job["warm_roles"] = workers
                records = self.settings.get("history", []) + self.history()
                valid = [[r for r in records if compatible(r, d, job, self.clock())] for d in current]
                prediction = estimate(current, [max(r, key=lambda x: x["stamp"]) for r in valid], job) if current and all(valid) else None
                self.latest_prediction = prediction["seconds"] if prediction and step < self.job["steps"] else None
            recent = self.db.execute("SELECT metadata FROM commits ORDER BY step DESC LIMIT 1").fetchone()
            committed = json.loads(recent[0]) if recent else {}
            seconds = committed.get("coordinator_step_seconds", 0)
            throughput = committed.get("work_units", committed.get("valid_targets", 0)) / seconds if seconds > 0 else None
            info.update(events=list(reversed(history)), dispatches=self.dispatches,
                        estimated_remaining_seconds=self.latest_prediction, throughput=throughput,
                        recovering=bool(history and history[0]["replay"] and history[0]["step"] == step),
                        standby=[r for r in self.leases if r not in workers and self.lifecycle(r) == "standby"],
                        allocation=self.authority.status()["plan"],
                        contributions=dict(self.db.execute(
                            "SELECT worker, count(*) FROM receipts WHERE step < ? GROUP BY worker",
                            (self.authority.state["step"],))))
        return dict(value, **info)

    def usable(self, role):
        return self.lifecycle(role) not in ("waiting", "paused", "stopped", "unavailable", "disconnected", "revoked", "stalled")

    def tick(self):
        authority = self.authority
        step = authority.state["step"]
        if not self.plan or step >= authority.config["max_steps"]:
            return
        entries = authority.current_receipts()
        if authority.ready_to_commit(entries):
            authority.commit(entries)
            return
        old = self.plan["selected"]
        lost = [r for r in old if not self.usable(r)]
        current = authority.db.execute("SELECT 1 FROM plans WHERE step=?", (step,)).fetchone()
        if self.mode == "manual":
            allowed = self.settings.get("manual", [])
            lost += [r for r in old if r != "host" and r not in allowed]
        if lost:
            survivors = [r for r in old if r not in lost]
            candidates = self.desired(survivors, mandatory=True)
            labels = {"disconnected": "disconnected", "stalled": "stalled", "stopped": "stopped lending",
                      "revoked": "was revoked", "paused": "paused lending"}
            label = labels.get(self.lifecycle(lost[0]), "became unavailable")
            self.transition(candidates, f"{lost[0]} {label}. Replaying the same update.", bool(current))
        elif not current or not old:
            candidates = self.desired(old, mandatory=not old)
            if candidates["selected"] != old:
                self.transition(candidates, "Updated the worker group at a batch boundary.", False)
            elif old:
                with self.db:
                    authority._plan(step)

    def desired(self, old, *, mandatory):
        devices = [d for d in self.devices() if self.usable(d["role"])]
        known = {d["role"]: d for d in devices}
        can_join = {r for r, d in known.items() if d["ready"] or r in old or r == "host"}
        config = dict(self.job, steps=self.authority.config["max_steps"] - self.authority.state["step"])
        if config.get("worker_program"):
            config["warm_roles"] = old
        if "host" not in can_join:
            surviving = [r for r in old if r in can_join]
            if not surviving and self.mode == "manual":
                surviving = [r for r in self.settings.get("manual", []) if r in can_join][:1]
            return self.equal(surviving if not config["host_only"] else [])
        devices = [dict(d, ready=True) for d in devices if d["role"] in can_join]
        if self.mode == "manual":
            permitted = [r for r in self.settings.get("manual", []) if r in can_join]
            return choose(devices, [], config, manual=permitted[:config["batch"]-1])
        if mandatory and old:
            return self.equal(old)
        if not mandatory and self.clock() - self.settings.get("changed", 0) < self.settings.get("cooldown", 45):
            return self.plan
        history = self.settings.get("history", []) + self.history()
        planned = choose(devices, history, config, threshold=self.plan["threshold"])
        predicted_old = next((p.get("seconds") for p in planned["alternatives"] if set(p["workers"]) == set(old)), None)
        seconds = planned["seconds"]
        if old and seconds is not None and predicted_old is not None and (
                seconds >= predicted_old * (1 - self.plan["threshold"])):
            return self.plan
        return planned

    def equal(self, workers):
        workers = list(workers)
        n = len(workers)
        count = self.job["batch"]
        split = {r: count // n + (i < count % n) for i, r in enumerate(workers)} if n else {}
        return dict(self.plan, selected=workers, split=split, seconds=None, range=None, saved_seconds=None,
                    improvement=None, confidence="insufficient")

    def transition(self, candidate, reason, replay):
        a = self.authority
        step = a.state["step"]
        if step >= a.config["max_steps"]:
            return
        previous = self.plan
        old = previous["selected"]
        generation = self.generation
        now = self.clock()
        settings = dict(self.settings, generation=generation+1, changed=now)
        plan = dict(candidate, started_unix=previous["started_unix"], threshold=previous["threshold"])
        try:
            with self.db:
                abandoned = [json.loads(row[3]) for row in a.current_receipts()] if replay else []
                if replay:
                    self.db.execute("""INSERT INTO abandoned_receipts
                        SELECT step,?,worker,digest,count FROM receipts WHERE step=?""", (generation, step))
                    self.db.execute("DELETE FROM receipts WHERE step=?", (step,))
                self.db.execute("DELETE FROM previews WHERE step>=?", (step,))
                self.db.execute("DELETE FROM plans WHERE step=?", (step,))
                self.db.execute("UPDATE execution_plan SET value=? WHERE id=1", (json.dumps(plan),))
                self.save_settings(settings)
                event = dict(step=step, generation=generation+1, prior=old, active=plan["selected"], replay=replay,
                             reason=reason, stamp=now, predicted_seconds=plan["seconds"],
                             abandoned_receipts=len(abandoned),
                             abandoned_compute_seconds=sum(row.get("actual_compute_seconds", 0) for row in abandoned),
                             abandoned_input_bytes=sum(row.get("data_transfer_bytes", 0) for row in abandoned))
                self.db.execute("INSERT INTO elastic_events(value) VALUES(?)", (json.dumps(event),))
                self.apply(plan)
                self.settings = settings
                if plan["selected"]:
                    a._plan(step)
        except Exception:
            self.settings = dict(settings, generation=generation)
            previous_settings = self.db.execute("SELECT value FROM elastic_state WHERE id=1").fetchone()
            if previous_settings:
                self.settings = json.loads(previous_settings[0])
            self.apply(previous)
            raise
        self.plan = plan
        self.profiled_step = None
        a.step_started = time.perf_counter()
