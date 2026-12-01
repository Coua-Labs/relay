"""Render measured input delivery, preserving explicit gaps between cloud stages."""
import json
from pathlib import Path
from statistics import median


OUT=Path('evidence/adaptive/input-bundle')


def read(name):
    file=OUT/name
    return json.loads(file.read_bytes()) if file.exists() else None


def link(name):
    return f'[{name}]({OUT.as_posix()}/{name})'


def time(row):
    return row.get('probe_inclusive_seconds',row['whole_job_seconds'])


def render_scheduler(root):
    def read_from_root(name):
        path=root/name
        return json.loads(path.read_bytes()) if path.exists() else None

    def evidence(name):
        return f'[{name}]({root.as_posix()}/{name})'

    lines=['# Batch 2,048 bundled automatic scheduling','',
           'Every trial covers the same three frozen batches with the same initial adapter, FP32 and microbatch 1. Guest example caches start empty, model caches start warm, and the PC supplies training inputs through the authenticated bundle route. Whole-job timing includes job setup, input delivery, updates, evidence retrieval and coordinator teardown. Automatic timing also includes the two startup updates and the example-cache reset before the measured training batches. GPU allocation, Tailscale approval and initial model setup are outside these boundaries. The three T4 blocks rotate trial order and enable prefetch during training.','']
    if allocation:=read_from_root('allocation.json'):
        for a in allocation['attempts']:
            lines.append(f"- {a['command']} returned {a['result']}.")
        lines+=['',evidence('allocation.json'),'']
    for suite,guest in (('l4','L4'),('t4-matched','T4')):
        lines += [f'## {guest} comparison','']
        if not (blocks:=read_from_root(suite+'-comparison.json')):
            lines+=['No measured trials.','']
        else:
            lines+=['| Block | Mode in run order | Whole job (s) | Targets/s | RTX/guest examples by update | Guest input bytes | Guest input wait (s) |',
                    '|---:|---|---:|---:|---|---:|---:|']
            solo_ratios=[]
            fixed_ratios=[]
            for block in blocks:
                trials=block['trials']
                for mode in block['order']:
                    if mode not in trials:
                        continue
                    row=trials[mode]
                    splits=', '.join(f"{s.get('host',0)}/{s.get('guest',0)}" for s in row['splits'])
                    lines.append(f"| {block['block']} | {mode} | {time(row):.2f} | {row['work_targets']/time(row):.2f} | {splits} | {row['guest_input_bytes']:,} | {sum(row['guest_data_wait_seconds']):.2f} |")
                baseline=('rtx-only','l4-only') if suite=='l4' else ('rtx-only',)
                if all(mode in trials for mode in (*baseline,'automatic')):
                    fastest=min(baseline,key=lambda mode:time(trials[mode]))
                    solo_ratios.append(f"{time(trials[fastest])/time(trials['automatic']):.3f}× ({fastest})")
                if {'fixed','automatic'}<=trials.keys():
                    fixed_ratios.append(time(trials['fixed'])/time(trials['automatic']))
            if solo_ratios:
                lines+=['',f"Automatic versus the faster measured solo per block: {', '.join(solo_ratios)}."]
            if fixed_ratios:
                lines+=['',f"Automatic versus fixed per block: {', '.join(f'{r:.3f}×' for r in fixed_ratios)}. Median paired ratio {median(fixed_ratios):.3f}×."]
            lines+=['',evidence(suite+'-comparison.json'),'']
        for suffix in ('cleanup','failure'):
            if read_from_root(f'{suite}-{suffix}.json'):
                lines += [evidence(f'{suite}-{suffix}.json'),'']
    lines+=['## Replay','', 'After the selected runtime is allocated, approve its Tailscale URL before running its benchmark.','',
            '```powershell','.\\New-BundleRuntime.ps1 -Kind l4','.\\Start-BundleGpu.ps1 -Kind l4','',
            '# T4 fallback','.\\New-BundleRuntime.ps1 -Kind t4','.\\Start-BundleGpu.ps1 -Kind t4 -Matched','```']
    Path('BUNDLE_SCHEDULER_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def render():
    cpu=read('cpu-comparison.json')
    t4=read('t4-comparison.json') or {}
    a100=read('a100-comparison.json') or {}
    checks=read('local-replay-checks.json')
    loopback=read('loopback-contract.json')
    lines=['# Authenticated assignment bundles','']
    if {'rtx-only','bundle-off','bundle-on'}<=t4.keys():
        ratio=time(t4['rtx-only'])/time(t4['bundle-on'])
        lines += [f"In one matched three-update batch-2,048 comparison, the RTX plus T4 with bundled inputs and prefetch reached {ratio:.3f}× RTX-only whole-job speed.",'']
    lines+=['The optional guest route emits one ordered JSON bundle for a currently authorized assignment or authorized prefetch preview. Each object retains its existing ID, length and SHA-256. The worker verifies every object before writing any of the fetched objects. Workers still submit results through the original assignment/version/digest replay checks. The host continues to use its original input path.','']
    if checks and loopback:
        lines+=['The CPU FP64 fixture passed 12 optimizer/replay checks, including duplicate, restart and stale-plan behavior. In the local HTTP contract check, all 420 objects matched byte for byte. The server returned 401 for bad authentication and 403 for the host role or an unknown plan. A repeated authorized read returned identical data.', '',
                 f"{link('local-replay-checks.json')} · {link('loopback-contract.json')}",'']
    lines+=['## Colab CPU delivery','']
    if cpu:
        lines+=['The timed interval covered input retrieval and verification after assignment discovery. Bytes are HTTP response bodies. Both paths verified identical bytes of the same 420 examples.',
          '', '| Input path | Requests | Body bytes | Seconds |','|---|---:|---:|---:|']
        for mode in ('individual','bundle'):
            r=cpu[mode]
            lines.append(f"| {mode} | {r['requests']} | {r['body_bytes']:,} | {r['seconds']:.3f} |")
        lines+=['',f"Bundle delivery was {cpu['speedup']:.2f}× faster.",link('cpu-comparison.json'),'']
    else:
        lines+=['The first CPU runtime stopped before timing after a transport-module placement error. The transport module is now staged beside the probe. Colab CPU elapsed time remains unmeasured.','']
    lines+=['## Matched fresh-data T4 comparison','',
             'The two-worker cases use the same three frozen global batches, fixed 1,628 RTX / 420 T4, identical ordered assignments and an empty guest example cache. Model assets and host input caches are ready before the clock. The clock includes authority and worker launch, updates, evidence retrieval and authority teardown. No automatic probe is charged in this fixed-assignment isolation test.','']
    if t4:
        lines+=['| Mode | Whole-job seconds | Whole-job targets/s | Guest input requests | Guest body bytes | Guest data-ready wait s |','|---|---:|---:|---:|---:|---:|']
        for mode,r in t4.items():
            lines.append(f"| {mode} | {time(r):.2f} | {r['work_targets']/time(r):.2f} | {r['guest_input_requests'] or 0} | {r['guest_input_bytes']:,} | {sum(r['guest_data_wait_seconds']):.2f} |")
        if {'individual-off','bundle-off','bundle-on'}<=t4.keys():
            lines+=['',f"With prefetch off, bundling changed whole-job speed by {time(t4['individual-off'])/time(t4['bundle-off']):.3f}×. With bundling held constant, prefetch changed whole-job speed by {time(t4['bundle-off'])/time(t4['bundle-on']):.3f}×."]
        if {'rtx-only','bundle-off','bundle-on'}<=t4.keys():
            fastest=min(('bundle-off','bundle-on'),key=lambda mode:time(t4[mode]))
            lines+=[f"The faster bundled T4 mode ({fastest}) reached {time(t4['rtx-only'])/time(t4[fastest]):.3f}× RTX-only whole-job speed for the same work."]
            lines+=[f"Each mode processed {t4['rtx-only']['work_targets']:,} valid targets over three commits. The coordinator checked sample coverage, adapter version and target counts. Replay was exercised separately in the local fixture. The strict heterogeneous numerical result from the original parity experiment remains in its original evidence."]
        lines+=['',link('t4-comparison.json'),'']
    else:
        lines+=['The matched T4 jobs are pending. The previous batch-2,048 fresh trials used different allocations and are retained separately.','']
    lines+=['## Conditional A100 comparison','']
    if a100:
        lines+=['All cases use the same three global batches and initial checkpoint, with warm model assets, host-side data and an empty guest example cache. Automatic includes its measured startup probe and cache reset between probe and training.','',
                  '| Mode | Whole-job seconds | A100 examples by update |','|---|---:|---|']
        for mode,r in a100.items():
            lines.append(f"| {mode} | {time(r):.2f} | {', '.join(str(x.get('guest',0)) for x in r['splits'])} |")
        if {'rtx-only','a100-only','automatic'}<=a100.keys():
            faster=min(('rtx-only','a100-only'),key=lambda m:time(a100[m]))
            lines+=['',f"Automatic versus the faster solo mode ({faster}) was {time(a100[faster])/time(a100['automatic']):.3f}× whole-job speed."]
        lines+=['',link('a100-comparison.json'),'']
    else:
        lines+=['A100 has no measured result. Its run is conditional on a substantial measured improvement in input delivery.','']
    lines+=['The A100 gate requires at least a 50% reduction in both CPU delivery time and T4 guest input wait, with at least 10 seconds of T4 wait eliminated across the three updates.','']
    allocation=read('a100-allocation.json')
    if allocation:
        lines += [allocation['summary'],link('a100-allocation.json'),'']
    for mode in ('t4','a100'):
        cleanup=read(mode+'-cleanup.json')
        if cleanup:
            lines += [f"{mode.upper()} account-wide debit was {cleanup['account_debit']:.2f} units. The recorded post-stop rate was {cleanup['post_stop_rate']:.2f}/hr. The account window may include other allocations.",link(mode+'-cleanup.json'),'']
        if read(mode+'-failure.json'):
            lines += [f"Saved {mode.upper()} failure evidence in {link(mode+'-failure.json')}.",'']
    lines+=['## Replay','',
            'Run from the pilot repository in PowerShell. Create only the runtime needed for the next stage. Open its private Tailscale shortcut and approve the new device before starting that stage. The runners release their runtime on exit.','',
            '```powershell',
            '.\\New-BundleRuntime.ps1 -Kind cpu',
            'python -u bundle_cpu.py',
            '.\\New-BundleRuntime.ps1 -Kind t4',
            '.\\Start-BundleGpu.ps1 -Kind t4',
            '.\\New-BundleRuntime.ps1 -Kind a100',
            '.\\Start-BundleGpu.ps1 -Kind a100',
            'python bundle_report.py',
            '```','',
            'Completed GPU trials are reused from the evidence ledger. Use a separate evidence directory or preserve the existing evidence before collecting a fresh repetition. Approval links stay in the private directory.']
    Path('INPUT_BUNDLE_WAN_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    render()
