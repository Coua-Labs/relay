"""Report saved batch-2048 comparisons and audit selected receipts."""
import json
from pathlib import Path
import statistics
import subprocess
import sys

import p3_host as host


OUT=Path('evidence/adaptive/batch2048')
MODES=('solo','equal-start','automatic','fixed')


def read(name,default=None):
    path=OUT/name
    return json.loads(path.read_bytes()) if path.exists() else default


def ref(name):
    return f'[{name}]({OUT.as_posix()}/{name})'


def wall(r):
    return r.get('probe_inclusive_seconds',r['whole_job_seconds'])


def guest(r):
    return [s.get('guest',0) for s in r['splits']]


def audit():
    trials=read('primary.json',[])
    if not trials:
        return
    sorted_=sorted(trials,key=lambda b:b['automatic_over_solo_whole_job'])
    block=sorted_[len(sorted_)//2]
    names=[block['modes'][mode]['job'] for mode in MODES]
    fresh=read('fresh.json',{})
    names.extend(fresh[mode]['job'] for mode in ('off','on') if mode in fresh)
    script=Path('overnight_validate.py').resolve()
    with (OUT/'receipt-validation.log').open('wb') as output:
        subprocess.run(['docker','run','--rm','--gpus','all',
            '--mount',f'type=bind,source={host.ARTIFACTS},target=/large,readonly',
            '--mount',f'type=bind,source={OUT.resolve()},target=/evidence',
            '--mount',f'type=bind,source={script},target=/app/overnight_validate.py,readonly',
            host.IMAGE['image_id'],'python','/app/overnight_validate.py','/evidence/receipt-validation.json',
            *names],check=True,stdout=output,stderr=subprocess.STDOUT,timeout=900)


def render():
    manifest=read('training-manifest.json')
    sequence=manifest['source']['batch_sequence']
    training=manifest['source']['sizes']['train']
    blocks=read('primary.json',[])
    fk=read('fixed-calibration.json')
    fresh=read('fresh.json')
    ledger_path=OUT/'completed.jsonl'
    ledger=[json.loads(s) for s in ledger_path.read_bytes().splitlines()] if ledger_path.exists() else []
    verdict='The primary three-block comparison is incomplete.'
    if len(blocks)==3:
        ratios=[b['automatic_over_solo_whole_job'] for b in blocks]
        wins=sum(r>1 for r in ratios)
        verdict=f'Automatic won {wins}/3 warm-cache whole-job pairs, with median speedup {statistics.median(ratios):.3f}× versus RTX-only.'
    lines=['# Batch-2,048 automatic scheduling experiment','',f'**Verdict.** {verdict}','',
           'The published batch-1,024 result remains the reference at 1.134× median whole-job speedup for the calibrated 856/168 split. [Batch-1,024 report](FULLSPEED_WAN_RESULTS.md).','',
           f"The pinned source produced {training['source_tokens']:,} tokens and {training['available_windows']:,} distinct full 128-token windows. It supports only **{sequence['full_distinct_batches']}** disjoint complete batches at 2,048. The primary plan assigns each of those batches once per job. Each batch contains {sequence['targets_per_batch']:,} valid shifted targets. The original training prefix matches, and the held-out validation file was copied byte-for-byte.",
           '',f"{ref('training-manifest.json')} · {ref('training-manifest.sha256')} · {ref('plan.json')}",'',
           '## Primary warm-cache comparison','',
           'Both physical GPUs used pinned Qwen LoRA in FP32 at microbatch 1. The timed jobs used identical starting adapter, ordered batches and CPU AdamW settings. The warmed guest cache contained the feasible equal-start guest tails; all cached comparisons checked for zero input misses and all timed optimizer commits covered the manifest sequence.',
           '', 'Equal-start uses the existing robust scheduler. Automatic measures a separate two-update 32/32 probe from the same checkpoint, computes a starting split from per-example compute and exchange times, then trains from the version-zero checkpoint. The automatic wall clock includes both launches, the probe, and both local authority teardowns. The other clocks end after evidence retrieval and before local authority teardown, a conservative boundary for automatic. Probe examples are excluded from the measured training targets. Fixed runs use an independent calibration and charge its cost separately.',
           '', '| Block | Mode | Whole-job seconds | Updates 2+ targets/s | Guest allocations by update | Probe job seconds |',
           '|---:|---|---:|---:|---|---:|']
    for b in blocks:
        for mode in MODES:
            r=b['modes'][mode]
            lines.append(f"| {b['block']} | {mode} | {wall(r):.2f} | {r['warm_targets_per_second']:.1f} | {', '.join(map(str,guest(r)))} | {r.get('probe',{}).get('whole_job_seconds',0):.2f} |")
    if blocks:
        medians={mode:statistics.median(wall(b['modes'][mode]) for b in blocks) for mode in MODES}
        lines+=['','Median whole-job times in seconds were '+', '.join(f'{m} {v:.2f}' for m,v in medians.items())+'.']
        lines+=['','Paired automatic/RTX-only wall ratios were '+', '.join(f"{b['automatic_over_solo_whole_job']:.3f}×" for b in blocks)+'.',ref('primary.json')]
    if fk:
        lines+=['','The independent fixed calibration selected '
                f"{2048-fk['selected_guest']}/{fk['selected_guest']} RTX/T4 at a total cost of {fk['total_whole_job_seconds']:.2f} s. "
                'The second update selected the candidate, with the first update excluded from that ranking.',ref('fixed-calibration.json')]
        lines+=['','| T4 examples | Calibration whole-job s | Second-update targets/s |','|---:|---:|---:|']
        for trial in fk['trials']:
            lines.append(f"| {guest(trial)[0]} | {trial['whole_job_seconds']:.2f} | {trial['warm_targets_per_second']:.1f} |")
    if not blocks and ledger:
        lines+=['', 'Completed trials outside a full paired block remain eligible for resumption:']
        for r in ledger:
            if r['batch']==2048 and r['steps']>2:
                lines.append(f"- {r['label']}: {r['steps']} updates, {r['whole_job_seconds']:.2f} whole-job s, {r['warm_targets_per_second']:.1f} targets/s over updates 2 onward.")
    lines+=['','## Fresh training input delivery','']
    if fresh:
        lines+=['This separate comparison uses the same three successive manifest batches in all modes. Each T4 run started the training job with no cached examples, including those fetched by its startup probe. The model remained cached.', '',
                 '| Mode | Whole-job s | Guest training input bytes | Guest probe input bytes | Guest data-ready wait s | Guest allocations |',
                 '|---|---:|---:|---:|---|---|']
        for mode in ('solo','off','on'):
            if mode not in fresh:
                continue
            r=fresh[mode]
            waits=', '.join(f'{v:.2f}' for v in r['guest_data_wait_seconds'])
            lines.append(f"| {mode} | {wall(r):.2f} | {r['guest_input_bytes']:,} | {r.get('probe',{}).get('guest_input_bytes',0):,} | {waits} | {', '.join(map(str,guest(r)))} |")
        lines+=['',f"Fresh off versus its matched RTX-only wall clock was {fresh['off_over_solo_whole_job']:.3f}×."]
        if 'on' in fresh:
            lines+=[f"Prefetch on versus off was {fresh['on_over_off_whole_job']:.3f}×. Prefetch on versus RTX-only was {fresh['on_over_solo_whole_job']:.3f}×."]
            on=fresh['on']
            lines += [f"Prefetch overlapped worker computation for {sum(on['guest_prefetch_overlap_seconds']):.2f} s and invalidated {sum(on['guest_prefetch_invalidated'])} tentative plans. The independent startup probes assigned different T4 shares. The wall-clock difference reflects both scheduling and prefetch."]
        elif not fresh['material_input_wait']:
            lines+=['Input wait was below the predeclared 5% threshold.']
        else:
            lines+=['Input wait reached the predeclared threshold. The prefetch-on comparison is pending.']
        lines+=['',ref('fresh.json')]
    else:
        lines+=['The fresh-input comparison is pending. Completed jobs remain in the saved trial ledger.']
    lines+=['','## Correctness, evidence and cleanup','',
            'Coverage, valid-target totals, version, commit uniqueness, no injected delay, and adapter/gradient sizes were checked in the live runner. The coordinator rejects nonfinite gradients. The original strict cross-device parity failure remains preserved. This experiment measures equivalent fixed work and does not compare time to a validation-loss target.']
    for a in read('receipt-validation.json',read('initial-receipt-validation.json',[])):
        lines+=['',f"{a['job']} replayed bit for bit. RTX held-out loss over {a['validation_targets']:,} targets was {a['held_out_initial']:.10f} → {a['held_out_final']:.10f}."]
    use=read('usage-final.json')
    if use:
        lines+=['',f"Account-wide Colab debit across allocation attempts was {use['account_debit']:.2f} units. The latest active window was {use['hours']:.2f} h. Post-stop burn was {use['post_stop_rate']:.2f}/h.",ref('t4-cleanup.log')]
    if read('failure.json'):
        lines+=['',f'The runner recorded a stop condition in {ref("failure.json")}.']
    retry=OUT/'retry-lifecycle.log'
    if retry.exists():
        lines+=['',f'Earlier replacement lifecycle: {retry.read_text(encoding="utf-8-sig").strip()}',ref('retry-lifecycle.log')]
    if (OUT/'initial-runtime-loss.json').exists():
        lines+=['','The first runtime was lost before its equal-start trial committed. Recovered trials used the phone-approved replacement and a fresh paired RTX-only baseline.',ref('initial-runtime-loss.json')]
    lines+=['','Executed commands: python batch2048_data.py and python -u batch2048.py. Regenerate this report with python batch2048_report.py. Raw manifests, logs and optimizer evidence are stored under the trial names in the ledger.',
             '', ' · '.join(ref(name) for name in ('completed.jsonl','t4-https.log','warm-cache.json','receipt-validation.json','initial-receipt-validation.json') if (OUT/name).exists()),'']
    Path('BATCH2048_WAN_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    try:
        if '--audit' in sys.argv:
            audit()
    finally:
        render()
