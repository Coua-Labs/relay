"""Durable adaptive authority; uses the pilot's CPU optimizer/checkpoint implementation."""
import base64
import json
import os
import time
from pathlib import Path

import scheduling
import session
import train


class AdaptiveAuthority(session.Authority):
    def __init__(self,directory):
        super().__init__(directory)
        self.workers=self.config['workers']
        self.files={}
        for row in self.byid.values():
            name=session.sha(row['id'].encode())+'.json'
            path=self.root/'examples'/name
            blob=session.canonical(row)
            self.files[row['id']]={'path':'examples/'+name,'sha256':session.sha(blob),'bytes':len(blob),'id':row['id']}
        with self.db:
            self.db.execute('CREATE TABLE IF NOT EXISTS plans(step INTEGER PRIMARY KEY,metadata BLOB)')
            self.db.execute('CREATE TABLE IF NOT EXISTS previews(step INTEGER PRIMARY KEY,metadata BLOB)')
            self.db.execute('CREATE TABLE IF NOT EXISTS telemetry(step INTEGER,worker TEXT,metadata BLOB,PRIMARY KEY(step,worker))')
        self.state.setdefault('observed',{})
        self.state.setdefault('split',{})
        self.step_started=time.perf_counter()
        self.selection = None
        self.on_initial_selection = None
        if self.config.get('execution_selection'):
            from execution import Selection
            if self.config.get('elastic'):
                from elastic import ElasticSelection
                Selection = ElasticSelection
            self.selection = Selection(self, len(self.profile.encode(self.state['adapter'])))
        self.recovered=bool(self.db.execute('SELECT 1 FROM plans WHERE step=?',(self.state['step'],)).fetchone())
        finished = self.state['step'] >= self.config['max_steps']
        active = (not self.config.get('elastic') or self.workers and not finished)
        if (not self.selection or self.selection.plan) and active and not (finished and self.config.get('partial_batches')):
            with self.db:
                self._plan(self.state['step'])

    def _build(self,step):
        rows=self.profile.global_batch(self.rows,step,self.config['global_batch'])
        if len({r['id'] for r in rows})!=len(rows):
            raise ValueError('global batch repeats an example; enlarge the dataset/pools')
        previous = self.state['split']
        settings = self.config
        if self.config.get('partial_batches') and len(rows) != self.config['global_batch']:
            # Keep enrolled roles available for later full steps. An incomplete update uses
            # at most one worker per example and gets its own durably assigned split.
            settings = dict(self.config, workers=self.workers[:len(rows)], policy='equal')
            settings.pop('fixed_split', None)
            settings.pop('initial_split', None)
            previous = {}
        if set(previous) != set(settings['workers']) or sum(previous.values()) != len(rows):
            previous = {}
        plan=scheduling.choose(settings,rows,self.state['observed'],self.files,previous,work=self.profile.work)
        plan.update(step=step,global_examples=[r['id'] for r in rows],created_unix=time.time())
        identity = [step,plan['assignments']]
        if self.config.get('elastic'):
            plan['generation'] = self.selection.generation
            identity.extend([self.manifest['job'], plan['generation']])
        plan['plan_id']=session.sha(session.canonical(identity))
        return plan

    def _plan(self,step,tentative=False):
        table='previews' if tentative else 'plans'
        row=self.db.execute('SELECT metadata FROM '+table+' WHERE step=?',(step,)).fetchone()
        if row:
            return json.loads(row[0])
        plan=self._build(step)
        preview=self.db.execute('SELECT metadata FROM previews WHERE step=?',(step,)).fetchone()
        if preview and not tentative:
            plan['preview_plan_id']=json.loads(preview[0])['plan_id']
        self.db.execute('INSERT INTO '+table+' VALUES(?,?)',(step,session.canonical(plan)))
        return plan

    def manifest_for(self,role):
        value=dict(self.manifest)
        # Raw training shards remain host-only; guests receive only authorized example objects.
        value['files']=[f for f in value['files'] if role in f['roles'] and not f['path'].startswith('data/')]
        return value

    def assignment(self,role):
        if role not in self.workers:return {'waiting':True,'inactive':True,**self.status()}
        plan=self._plan(self.state['step'])
        ids=plan['assignments'].get(role)
        if ids is None:
            return {'waiting': True, **self.status()}
        adapter=self.profile.encode(self.state['adapter'])
        return {'job':self.manifest['job'],'step':self.state['step'],'version':self.state['version'],
            'assignment':session.sha(session.canonical([plan['plan_id'],role,ids])),
            'worker':role,'examples':ids,'inputs':[self.files[k] for k in ids],
            'plan_id':plan['plan_id'],'provisional':False,
            **({'generation': plan['generation']} if 'generation' in plan else {}),
            'adapter_sha256':session.sha(adapter),'adapter':base64.b64encode(adapter).decode()}

    def next_assignment(self,role):
        if role not in self.workers:return {'done':True}
        if self.state['step']+1>=self.config['max_steps']:
            return {'done':True}
        with self.db:
            plan=self._plan(self.state['step']+1,True)
        ids=plan['assignments'].get(role)
        if ids is None:
            return {'done': True}
        return {'step':plan['step'],'plan_id':plan['plan_id'],'examples':ids,
            'inputs':[self.files[k] for k in ids],'provisional':True}

    def input_path(self,role,relative):
        if role not in self.workers:return None
        if self.state['step']>=self.config['max_steps']:return None
        authorized=set(self._plan(self.state['step'])['assignments'].get(role, ()))
        preview=self.db.execute('SELECT metadata FROM previews WHERE step=?',(self.state['step']+1,)).fetchone()
        if preview:
            authorized.update(json.loads(preview[0])['assignments'].get(role, ()))
        for key in authorized:
            if self.files[key]['path']==relative:
                path=self.root/relative
                if not path.exists():
                    path.parent.mkdir(exist_ok=True)
                    tmp=path.with_suffix('.tmp');tmp.write_bytes(session.canonical(self.byid[key]));os.replace(tmp,path)
                return path
        return None

    def input_bundle_rows(self, role, plan_id):
        legacy_host = role == 'host' and self.config.get('workload_contract') in (None, 'causal-lora-v1')
        if (legacy_host or role not in self.workers or not self.config.get('allow_input_bundle')
                or self.state['step'] >= self.config['max_steps']):
            return None
        current = self._plan(self.state['step'])
        if current['plan_id'] == plan_id:
            return tuple(self.byid[key] for key in current['assignments'].get(role, ()))
        if self.config.get('prefetch'):
            stored = self.db.execute('SELECT metadata FROM previews WHERE step=?',
                                     (self.state['step']+1,)).fetchone()
            if stored:
                preview = json.loads(stored[0])
                if preview['plan_id'] == plan_id:
                    return tuple(self.byid[key] for key in preview['assignments'].get(role, ()))
        return None

    def status(self):
        value=super().status()
        row=self.db.execute('SELECT metadata FROM plans WHERE step=?',(self.state['step'],)).fetchone()
        value['plan']=json.loads(row[0]) if row and self.state['step']<self.config['max_steps'] else None
        value['policy']=self.config['policy']
        if self.config.get('release_smoke'):
            commits = [json.loads(blob) for (blob,) in self.db.execute(
                'SELECT metadata FROM commits ORDER BY step DESC LIMIT 6')]
            value['allocation_history'] = [
                {'step': commit['step'] + 1, 'split': commit['plan']['split'],
                 'decision': commit['plan'].get('decision'), 'reason': commit['plan']['reason']}
                for commit in reversed(commits)]
            value['scheduler_decision'] = (
                {key: value['plan'].get(key) for key in ('decision', 'reason', 'split')} if value['plan'] else None)
            value['last_inputs'] = {worker['worker']: dict(worker.get('input_delivery', {}),
                wait_seconds=worker.get('data_ready_wait_seconds', 0),
                injected_seconds=worker.get('injected_compute_delay_seconds', 0))
                for worker in commits[0]['workers']} if commits else {}
            value['prefetched'] = {role: phase for role, phase in self.clients_live.items()
                                   if phase.get('prefetch_step') is not None}
        return value

    def ready_to_commit(self, entries):
        if self.config.get('partial_batches') and entries:
            if self.state['step'] >= self.config['max_steps']:
                return False
            assignments = self._plan(self.state['step'])['assignments']
            return bool(assignments) and {entry[0] for entry in entries} == assignments.keys()
        return super().ready_to_commit(entries)

    def submit(self,role,payload,receive_seconds=0):
        # The original receipt digest/key/schema/count/finite checks remain authoritative.
        self.receiving_seconds=receive_seconds
        if role not in self.workers and not self.config.get('elastic'):raise ValueError('inactive worker')
        if self.state['step']>=self.config['max_steps'] and payload['step']>=self.state['step']:
            raise ValueError('job complete')
        return super().submit(role,payload,receive_seconds)

    def commit(self,entries):
        try:return self._commit(entries)
        except Exception:
            # A failed planner/SQL commit must not leave an advanced in-memory optimizer.
            self.db.rollback()
            self.state=session.deserialize(self.db.execute('SELECT blob FROM state WHERE id=1').fetchone()[0])
            self.state.setdefault('observed',{});self.state.setdefault('split',{})
            with train.torch.no_grad():
                for k,p in self.p.items():p.copy_(self.state['adapter'][k]);p.grad=None
            self.restore_optimizer()
            raise

    def _commit(self,entries):
        start=time.perf_counter();step=self.state['step'];plan=self._plan(step)
        if self.config.get('elastic'):
            expected = plan['assignments']
            actual = {role: json.loads(metadata) for role, _, _, metadata in entries}
            if actual.keys() != expected.keys():
                raise ValueError('receipt membership does not match the current plan')
            covered = [example for batch in expected.values() for example in batch]
            if sorted(covered) != sorted(plan['global_examples']) or len(set(covered)) != len(plan['global_examples']):
                raise ValueError('receipt plan must cover the global batch exactly once')
            for role, _, count, metadata in entries:
                info = actual[role]
                if (info['examples'] != expected[role] or
                        info['assignment'] != session.sha(session.canonical([plan['plan_id'], role, expected[role]])) or
                        info['version'] != self.state['version'] or count != self.profile.gradient_weight([self.byid[k] for k in expected[role]])):
                    raise ValueError('receipt does not match current generation, adapter version or target count')
        mean=self.profile.reduce([(self.profile.decode(e[1]),e[2]) for e in entries])
        if not all(train.torch.isfinite(v).all() for v in mean.values()):
            raise ValueError('nonfinite global gradient')
        aggregation=time.perf_counter()-start
        for k,p in self.p.items():p.grad=mean[k]
        t=time.perf_counter();self.advance_optimizer();optimizer_seconds=time.perf_counter()-t
        observed=json.loads(json.dumps(self.state['observed']))
        workers=[]
        for w,blob,count,metadata in entries:
            item=json.loads(metadata)
            scheduling.update(observed,w,item,plan['assignments'][w],robust=self.config.get('robust_scheduler',False));workers.append(item)
        state={'step':step+1,'version':self.state['version']+1,'cursor': self.state['cursor'] + (len(plan['global_examples']) if self.config.get('partial_batches')
                                        else self.config['global_batch']//2),
            'adapter':{k:p.detach().clone() for k,p in self.p.items()},**self.optimizer_checkpoint(),
            'observed':observed,'split':plan['split']}
        details={'step':step,'version':self.state['version'],'plan':plan,**self.workload_metrics(entries),
            'workers':workers,'aggregation_seconds':aggregation,'optimizer_seconds':optimizer_seconds,
            'gradient_bytes':sum(len(e[1]) for e in entries),'adapter_bytes_per_worker':len(self.profile.encode(state['adapter'])),
            'coordinator_step_seconds':time.perf_counter()-self.step_started,'recovered_step':self.recovered,
            'commit_recorded_unix':time.time()}
        details.update(self.interval_evaluation(state))
        with self.db:
            blob = session.serialize(state)
            self.db.execute('UPDATE state SET blob=? WHERE id=1',(blob,))
            self.keep_checkpoint(state['step'], blob)
            self.db.execute('INSERT INTO commits VALUES(?,?)',(step,session.canonical(details)))
            self.state=state
            if not self.config.get('elastic') and (not self.config.get('partial_batches')
                                                   or step + 1 < self.config['max_steps']):
                self._plan(step+1)  # Legacy membership remains immutable.
            if os.environ.get('PILOT_CRASH')=='before_commit':os._exit(71)
        self.state=state
        if os.environ.get('PILOT_CRASH')=='after_commit':os._exit(72)
        details['aggregation_optimizer_checkpoint_seconds']=time.perf_counter()-start
        details['commit_ack_unix']=time.time()
        details['coordinator_step_seconds']=time.perf_counter()-self.step_started
        with open(self.root/'metrics.jsonl','a',encoding='utf-8') as f:f.write(json.dumps(details)+'\n')
        self.step_started=time.perf_counter();self.recovered=False
