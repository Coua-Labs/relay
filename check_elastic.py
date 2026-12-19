"""Deterministic elasticity tests on FP64 fixture gradients and the real SQLite authority."""

import base64
import json
import os
import sqlite3
import secrets
import subprocess
import sys
from pathlib import Path
import tempfile
import time
import unittest

from adaptive import AdaptiveAuthority
from execution import ROLES
import prepare
import scheduling
import session
import train


class Recovery(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        assets = root / 'assets'
        prepare.fixture(assets)
        self.job = root / 'job'
        archive = root / 'image'
        archive.write_bytes(b'fixture')
        session.create(self.job, assets, archive, 'fixture-image', 'fixture', 'fp64', 4,
                       options=dict(workers=list(ROLES[:4]), policy='adaptive', prefetch=True,
                                    input_bundle=True, allow_input_bundle=True, execution_selection='manual',
                                    elastic=True, robust_scheduler=True),
                       optimizer_name='adamw')
        self.a = AdaptiveAuthority(self.job)
        self.e = self.a.selection
        self.now = time.time()
        self.e.clock = lambda: self.now
        self.initial = train.snapshot(train.build(self.a.config))

    def tearDown(self):
        self.a.db.close()
        self.directory.cleanup()

    def reopen(self):
        self.a.db.close()
        self.a = AdaptiveAuthority(self.job)
        self.e = self.a.selection
        self.e.clock = lambda: self.now

    def report(self, role):
        self.e.heartbeat(role, {'phase': 'enrolled'})
        self.e.offer(role, dict(uuid=role, ready=True, missing=0))

    def start(self, *guests):
        for role in ('host', *guests):
            self.report(role)
        self.e.start(dict(manual=list(guests), cooldown=0, lease_seconds=6))

    def payload(self, role):
        a = self.a.assignment(role)
        model = train.build(self.a.config)
        rows = [self.a.byid[k] for k in a['examples']]
        train.put(model, train.unpack(base64.b64decode(a['adapter'])))
        grads, count, _, seconds = train.gradients(model, rows)
        return dict({k: a[k] for k in ('job','step','version','assignment','worker','adapter_sha256','examples')},
                    gradients=base64.b64encode(train.pack(grads)).decode(), count=count,
                    plan_id=a['plan_id'], compute_seconds=seconds, actual_compute_seconds=seconds, injected_compute_delay_seconds=.001 if self.e.mode=="auto" else 0)

    def step(self):
        payloads = [self.payload(r) for r in self.a.workers]
        for item in payloads:
            self.a.submit(item['worker'], item)
        self.e.tick()
        return payloads

    def compare_reference(self):
        final = self.a.state['step']
        model = train.build(self.a.config)
        train.put(model, self.initial)
        optimizer = train.optimizer(train.params(model).values(), self.a.config)
        with self.a.db:
            commits = self.a.db.execute('SELECT step,metadata FROM commits ORDER BY step').fetchall()
            self.assertEqual([row[0] for row in commits], list(range(final)))
            for step, raw in commits:
                commit = json.loads(raw)
                plan = commit['plan']
                rows = scheduling.global_rows(self.a.rows, step, self.a.config['global_batch'])
                self.assertEqual(plan['global_examples'], [r['id'] for r in rows])
                assigned = [eid for group in plan['assignments'].values() for eid in group]
                self.assertCountEqual(assigned, plan['global_examples'])
                grads, count, _, _ = train.gradients(model, rows)
                self.assertEqual(commit['valid_targets'], count)
                self.assertEqual(commit['version'], step)
                for name, param in train.params(model).items():
                    param.grad = grads[name] / count
                optimizer.step()
            for name, param in train.params(model).items():
                train.torch.testing.assert_close(param, self.a.state['adapter'][name], atol=1e-12, rtol=1e-12)
            for key, value in optimizer.state_dict()['state'].items():
                for name, tensor in value.items():
                    train.torch.testing.assert_close(tensor, self.a.state['optimizer']['state'][key][name],
                                                     atol=1e-12, rtol=1e-12)

    def test_https_control_contract_on_loopback_http(self):
        from check_execution import api, coordinator

        session.write(self.job / "pairing-host.json", {"host": "Local fixture"})
        tokens = json.loads((self.job / "secrets.json").read_text())
        with coordinator(self.job, tokens["host"]) as port:
            host = tokens["host"]
            api(port, host, "/execution/device", {"uuid": "host", "ready": True, "missing": 0})
            api(port, host, "/execution/start", {"manual": [], "cooldown": 0})
            pairing = api(port, host, "/pairing/manage", {"action": "generate"})
            proof = pairing["secret"] + "." + secrets.token_urlsafe(32)
            api(port, pairing["secret"], "/pairing/preview")
            guest = api(port, proof, "/pairing/redeem", {})["token"]
            waiting = api(port, guest, "/assignment")
            self.assertTrue(waiting["waiting"])
            self.assertNotIn("plan", waiting)
            api(port, guest, "/artifact/worker.tar.gz", expected=403)
            api(port, guest, "/execution/device", {"uuid": "guest", "ready": True, "missing": 0})
            api(port, guest, "/execution/heartbeat", {"phase": "enrolled"})
            api(port, host, "/execution/control", {"action": "allow", "role": "guest", "allowed": True})
            api(port, host, "/execution/control", {"action": "revoke", "role": "guest"})
            api(port, guest, "/execution/heartbeat", {"phase": "enrolled"}, expected=401)
            api(port, proof, "/pairing/redeem", {}, expected=410)

    def test_transition_rollback_and_restart(self):
        self.start('guest')
        before = self.payload('host')
        self.a.submit('host', before)
        with self.a.db:
            self.a.db.execute("""CREATE TRIGGER fail_transition BEFORE INSERT ON elastic_events
                               BEGIN SELECT RAISE(ABORT,'injected crash boundary'); END""")
        with self.assertRaises(sqlite3.IntegrityError):
            self.e.heartbeat('guest', {'phase': 'stopped'})
        self.assertEqual(self.e.generation, 0)
        self.assertEqual(self.a.current_receipts()[0][0], "host")
        with self.a.db:
            self.a.db.execute("DROP TRIGGER fail_transition")
        self.reopen()
        self.e.tick()
        self.assertEqual(self.e.generation, 1)
        self.assertEqual(self.a.current_receipts(), [])
        self.step()
        self.compare_reference()

    def test_commit_crash_and_lost_ack(self):
        self.start('guest')
        self.a.submit('host', self.payload('host'))
        guest = self.payload('guest')
        code = ("from adaptive import AdaptiveAuthority; import json,sys; "
                "a=AdaptiveAuthority(sys.argv[1]); a.submit('guest',json.load(sys.stdin))")
        for fault, exit_code, expected_step in (('before_commit', 71, 0), ('after_commit', 72, 1)):
            env = dict(os.environ, PILOT_CRASH=fault)
            result = subprocess.run([sys.executable, '-c', code, str(self.job)],
                                    input=json.dumps(guest), cwd=Path(__file__).parent, env=env,
                                    text=True, timeout=25)
            self.assertEqual(result.returncode, exit_code)
            self.reopen()
            self.assertEqual(self.a.state['step'], expected_step)
        self.assertTrue(self.a.submit('guest', guest)['duplicate'])
        self.assertEqual(self.a.state['step'], 1)
        self.compare_reference()

    def test_disconnection_after_commit_keeps_accepted_work(self):
        self.start('guest')
        accepted = self.step()
        self.e.heartbeat('guest', {'phase': 'unavailable'})
        self.assertTrue(self.a.submit('guest', accepted[-1])['duplicate'])
        self.assertEqual(self.a.state['step'], 1)
        self.step()
        self.compare_reference()

    def test_automatic_join_cold_cost_hysteresis_and_recovery(self):
        self.a.config["execution_selection"] = self.e.mode = "auto"
        self.a.config["max_steps"] = self.e.job["steps"] = 5
        self.report('host')
        self.report('guest')
        job = self.e.job
        self.e.offer('guest', dict(uuid='guest', ready=True, missing=100_000, down=100, up=100))
        history = []
        for uuid, rate in [('host', 1), ('guest', 20)]:
            history.append(dict(uuid=uuid, stamp=self.now-10, image=job["image"], recipe=job["recipe"],
                                targets_per_example=job["targets"], rate=rate, local=uuid=='host'))
        self.e.start(dict(history=history, cooldown=0))
        self.assertEqual(self.a.workers, ['host'])
        self.step()
        self.assertEqual(self.a.workers, ['host'])
        self.e.offer('guest', dict(uuid='guest', ready=True, missing=0, down=1e9, up=1e9))
        self.step()
        self.assertEqual(self.a.workers, ['host', 'guest'])
        degraded = dict(history[-1], rate=.1, stamp=self.now-9)
        self.e.settings["history"].append(degraded)
        self.step()
        self.assertEqual(self.a.workers, ['host'])
        self.e.settings["history"].append(dict(history[1], stamp=self.now-8))
        self.step()
        self.assertEqual(self.a.workers, ['host', 'guest'])
        self.step()
        self.compare_reference()

    def test_late_join_then_leave(self):
        self.start()
        self.report('guest')
        self.e.allow('guest', True)
        self.assertEqual(self.a.workers, ['host'])
        self.step()
        self.assertEqual(self.a.workers, ['host','guest'])
        self.step()
        self.e.heartbeat('guest', {'phase': 'stopped'})
        self.assertEqual(self.a.workers, ['host'])
        self.step()
        self.compare_reference()

    def test_partial_receipts_reconnect_and_stale(self):
        self.start('guest','guest2')
        first = self.payload('host')
        obsolete = self.payload('guest')
        old_plan = obsolete['plan_id']
        self.assertIsNotNone(self.a.input_bundle_rows('guest', old_plan))
        self.a.submit('host', first)
        self.now += 7
        self.e.heartbeat('host', {'phase': 'active'})
        self.assertEqual(self.a.state['step'], 0)
        self.assertEqual(self.a.workers, ['host'])
        self.assertIsNone(self.a.input_bundle_rows('guest', old_plan))
        self.reopen()
        self.assertEqual(self.e.generation, 1)
        self.report('guest')
        with self.assertRaises(ValueError):
            self.a.submit('guest', obsolete)
        with self.assertRaises(ValueError):
            self.a.submit('host', first)
        self.assertEqual(self.a.db.execute('SELECT count(*) FROM abandoned_receipts').fetchone()[0], 1)
        new = self.step()[0]
        self.assertTrue(self.a.submit('host', new)['duplicate'])
        self.assertIn('guest', self.a.workers)
        self.step()
        self.compare_reference()

    def test_all_unavailable_then_guest_survives(self):
        self.start('guest','guest2')
        self.now += 10
        self.e.tick()
        self.assertEqual(self.a.workers, [])
        self.reopen()
        self.report('guest')
        self.e.tick()
        self.assertEqual(self.a.workers, ['guest'])
        self.step()
        self.compare_reference()

    def test_lease_does_not_depend_on_receipts(self):
        self.start('guest')
        original = self.e.generation
        for _ in range(100):
            self.now += 2
            self.e.heartbeat('host', {'phase': 'active'})
            self.e.heartbeat('guest', {'phase': 'active'})
        self.assertEqual(self.e.generation, original)
        self.assertEqual(self.a.state['step'], 0)
        self.step()
        self.compare_reference()

    def test_stop_and_revoke_survive_reopen(self):
        self.start('guest', 'guest2')
        self.e.heartbeat('guest', {'phase': 'stopped'})
        self.e.revoke('guest2')
        self.reopen()
        self.e.heartbeat('guest', {'phase': 'active'})
        self.e.heartbeat('guest2', {'phase': 'enrolled'})
        self.assertEqual(self.e.lifecycle('guest'), 'stopped')
        self.assertEqual(self.e.lifecycle('guest2'), 'revoked')
        self.assertEqual(self.a.workers, ['host'])
        self.step()
        self.compare_reference()


class WorkloadAccounting(unittest.TestCase):
    def test_weighted_work_and_learning_rate_survive_reopen(self):
        from unittest.mock import patch
        from worker import result

        class WeightedFixture(train.CausalV1):
            work_unit = "weighted examples"

            @staticmethod
            def work(rows):
                return sum(len(row["tokens"]) + 5 for row in rows)

            @staticmethod
            def scheduler(optimizer, config):
                return train.torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=.5)

        with tempfile.TemporaryDirectory() as temp, patch.dict(train.WORKLOADS, {"weighted-test-v1": WeightedFixture()}):
            root = Path(temp)
            assets = root / "assets"
            prepare.fixture(assets)
            archive = root / "image"
            archive.write_bytes(b"fixture")
            job = root / "job"
            session.create(job, assets, archive, "fixture", "fixture", "fp64", 2,
                           options=dict(workload_contract="weighted-test-v1", workers=["host"], policy="adaptive"))
            authority = AdaptiveAuthority(job)
            try:
                profile = authority.profile
                for step in range(2):
                    assignment = authority.assignment("host")
                    model = profile.build(authority.config)
                    rows = [authority.byid[key] for key in assignment["examples"]]
                    payload = dict(result(model, rows, assignment, 1, profile=profile),
                                   examples=assignment["examples"])
                    weight = profile.gradient_weight(rows)
                    units = profile.work(rows)
                    self.assertNotEqual(weight, units)
                    with self.assertRaisesRegex(ValueError, "gradient weight"):
                        authority.submit("host", dict(payload, count=units))
                    reply = authority.submit("host", payload)
                    self.assertEqual(reply["step"], step + 1)
                    fields = authority.db.execute("SELECT metadata FROM commits WHERE step=?", (step,)).fetchone()
                    commit = json.loads(fields[0])
                    self.assertEqual(commit["valid_targets"], weight)
                    self.assertEqual(commit["work_units"], units)
                    self.assertEqual(commit["work_unit"], "weighted examples")
                    if step == 0:
                        self.assertAlmostEqual(authority.state["observed"]["host"]["work_units_per_second"],
                                               units / payload["compute_seconds"], delta=1e-6)
                    authority.db.close()
                    authority = AdaptiveAuthority(job)
                    self.assertEqual(authority.scheduler.last_epoch, step + 1)
                    self.assertEqual(authority.opt.param_groups[0]["lr"], .01 * .5 ** (step + 1))
                    self.assertTrue(authority.submit("host", payload)["duplicate"])
            finally:
                authority.db.close()


if __name__ == '__main__':
    unittest.main()
