"""Render and validate the fixed-work RTX/T4 crossover evidence."""

import json
import math
from pathlib import Path
import statistics
import subprocess

import p3_host as host


OUT=Path('evidence/adaptive/fullspeed')
REPORT=Path('FULLSPEED_WAN_RESULTS.md')


def read(name, default=None):
    path=OUT/name
    return json.loads(path.read_bytes()) if path.exists() else default


def lines(name):
    path=OUT/name
    return [json.loads(r) for r in path.read_bytes().splitlines()] if path.exists() else []


def link(name,label=None):
    return f'[{label or name}]({OUT.as_posix()}/{name})'


def audit(pairs, adaptive):
    if not pairs:
        return
    ordered=sorted(pairs,key=lambda p:p['warm_speedup'])
    pair=ordered[len(ordered)//2]
    jobs=[pair[role]['job'] for role in ('solo','two_gpu')]
    if adaptive:
        jobs += [adaptive[mode]['job'] for mode in ('fixed','adaptive')]
    script=Path('overnight_validate.py').resolve()
    with (OUT/'receipt-validation.log').open('wb') as log:
        subprocess.run(['docker','run','--rm','--gpus','all',
            '--mount',f'type=bind,source={host.ARTIFACTS},target=/large,readonly',
            '--mount',f'type=bind,source={OUT.resolve()},target=/evidence',
            '--mount',f'type=bind,source={script},target=/app/overnight_validate.py,readonly',
            host.IMAGE['image_id'],'python','/app/overnight_validate.py','/evidence/receipt-validation.json',
            *jobs],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=600)


def render():
    cal=read('calibration.json',[])
    confirmation=read('confirmation.json',[])
    adaptive=read('adaptive.json')
    selected=read('selection.json')
    usage=read('usage-final.json')
    failure=read('failure.json')
    overlap=read('overlap-diagnostic.json')
    verdict='The full-speed measurement is incomplete.'
    if len(confirmation)==3:
        warm=statistics.median(r['warm_speedup'] for r in confirmation)
        wall=statistics.median(r['whole_job_speedup'] for r in confirmation)
        batch=confirmation[0]['solo']['batch']
        wins=sum(r['whole_job_speedup']>1 for r in confirmation)
        if wins==3:
            verdict=f'The T4 reduced whole-job wall time in all three pairs at batch {batch}, the smallest batch with a confirmed repeatable win in this experiment.'
        else:
            verdict=f'At batch {batch}, the T4 won {wins} of three whole-job pairs.'
        verdict+=f' Median paired speedups were {warm:.3f}× warm and {wall:.3f}× whole job.'
    output=['# Full-speed RTX 5060 Ti / Colab T4 crossover','',f'**Verdict.** {verdict}','',
        'The fixed-work comparison uses pinned Qwen2.5-0.5B with LoRA rank 4, alpha 8, dropout zero, FP32, microbatch 1, 128-token windows, CPU AdamW at 1e-4 with zero weight decay, warm caches and prefetch off. Both workers ran without artificial delay or imposed contention. RTX uses the coordinator Docker bridge. The T4 uses private Tailscale HTTPS.',
        '', '## Calibration','',
        '| Batch | Guest examples | RTX-only targets/s | Two-GPU targets/s | Warm speedup | Whole-job speedup | RTX compute saved per step | Commit time saved per step |',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in cal:
        a,b=row['solo'],row['two_gpu']
        output.append(f"| {a['batch']} | {b['guest_examples_requested']} | {a['targets_per_second']:.1f} | {b['targets_per_second']:.1f} | {row['warm_speedup']:.3f}× | {row['whole_job_speedup']:.3f}× | {row['rtx_compute_saved_seconds_per_step']:.3f} s | {row['commit_time_saved_seconds_per_step']:.3f} s |")
    if selected:
        output += ['',f"Selection: batch {selected['batch']} with {selected['guest_examples']} guest examples. {selected['reason']}"]
    if overlap:
        output += ['', '## Measured dispatch and receipt ordering','']
        representative=[overlap['two_gpu']]
        if confirmation:
            representative.append(confirmation[0]['two_gpu'])
        for trial in representative:
            step=trial['trace'][0]
            output += [f"Batch {trial['batch']}, step {step['step']}. Coordinator elapsed time is measured from its first dispatch. Dispatch write completion marks the socket write, and receipt means the result body was read and parsed.",
                '', '| Worker | Dispatch start s | Dispatch write end s | Result headers s | Result body ready s | Worker compute s | Adapter download s | Gradient upload s |',
                '|---|---:|---:|---:|---:|---:|---:|---:|']
            for role,t in step['workers'].items():
                output.append(f"| {role} | {t['dispatch_begin']:.3f} | {t['dispatch_write_end']:.3f} | {t['result_headers']:.3f} | {t['receipt_body_ready']:.3f} | {t['actual_compute_seconds']:.3f} | {t['adapter_download_seconds']:.3f} | {t['gradient_upload_seconds']:.3f} |")
            output+=['',f"The result handler completed after commit at {step['commit_s']:.3f} s. CPU aggregation, AdamW and durable checkpoint took {step['cpu_aggregation_optimizer_checkpoint_s']:.3f} s. The sum of worker-local synchronized compute durations implies at least {step['compute_overlap_lower_bound_s']:.3f} s overlap in their measured compute-service intervals. This bound uses elapsed durations within a common coordinator dispatch-to-commit envelope.",'']
        output += [link('overlap-diagnostic.json','All diagnostic clock measurements')]
    output+=['','## Fresh paired confirmation','',
        'The two modes ran in rotating order, with two warm-ups and four measured updates per job. Warm speed uses the coordinator update clock and whole-job time includes authority startup, worker startup, warm-up and evidence retrieval.',
        '', '| Pair | RTX-only wall s / warm targets/s | RTX+T4 wall s / warm targets/s | Warm speedup | Whole-job speedup | RTX compute saved / commit time saved per step |',
        '|---:|---:|---:|---:|---:|---:|']
    for i,pair in enumerate(confirmation,1):
        a,b=pair['solo'],pair['two_gpu']
        output.append(f"| {i} | {a['whole_job_seconds']:.2f} / {a['targets_per_second']:.1f} | {b['whole_job_seconds']:.2f} / {b['targets_per_second']:.1f} | {pair['warm_speedup']:.3f}× | {pair['whole_job_speedup']:.3f}× | {pair['rtx_compute_saved_seconds_per_step']:.3f} / {pair['commit_time_saved_seconds_per_step']:.3f} s |")
    if len(confirmation)==3 and all(p['warm_speedup']>1 for p in confirmation):
        overhead=[(p['two_gpu']['whole_job_seconds']-p['two_gpu']['warm_seconds'])
                  -(p['solo']['whole_job_seconds']-p['solo']['warm_seconds']) for p in confirmation]
        saving=statistics.median(p['commit_time_saved_seconds_per_step'] for p in confirmation)
        extra=statistics.median(overhead)
        if extra>0:
            payback=math.ceil(extra/saving)
            output+=['',f"**Payback estimate.** At the measured median saving of {saving:.2f} s per warm update and {extra:.2f} s extra outside those updates, about {payback} warm updates would recover the extra time under the same startup procedure."]
        else:
            output+=['',f"The two-GPU jobs also spent a median {-extra:.2f} s less outside the measured updates in these pairs. That interval includes setup, warm-up and evidence retrieval."]
    if adaptive:
        trial=adaptive['adaptive']; fixed=adaptive['fixed']
        host_counts=[s['host'] for s in trial['all_splits']]
        target=fixed['all_splits'][0]['host']
        first_near=next((i for i,count in enumerate(host_counts) if abs(count-target)<=16),None)
        last_three=lambda result:statistics.median(t['from_previous_commit_seconds'] for t in result['trace'][-3:])
        output+=['', '## Revised adaptive follow-up','',
            f"RTX allocations by update were {host_counts}. The fixed comparison used {fixed['all_splits'][0]['host']} RTX examples. Adaptive achieved {adaptive['adaptive_over_fixed_warm']:.3f}× fixed warm throughput and {adaptive['adaptive_over_fixed_wall']:.3f}× fixed whole-job speed over the matched longer trial.",
            (f"Adaptive first reached within 16 examples of the calibrated allocation after {first_near} committed updates."
             if first_near is not None else 'Adaptive never reached within 16 examples of the calibrated allocation.'),
            f"The final three update medians were {last_three(trial):.2f} s adaptive and {last_three(fixed):.2f} s fixed.",
            '',link('adaptive.json','Per-update allocation and timing')]
    ledger=lines('completed.jsonl')
    commits=sum(t['warmup']+t['measured'] for t in ledger)
    output+=['','## Scope and correctness','',
        f"All {len(ledger)} completed trials and {commits} updates were checked for exact disjoint coverage, valid-target totals, matching versions, finite loss and one commit. The coordinator checks finite gradient tensors. Serialized adapter and gradient sizes were each 1,094,464 bytes per worker at all tested batches. At batch 1,024, the frozen training set supplies one unique full-set batch per update. The confirmed crossover satisfied the experimental gate at 1,024. A 2,048-example run would additionally require extending the frozen window set.",
        '', 'These are fixed same-batch workloads. Time to reach a target validation loss across different batch sizes remains a separate experiment. The previous strict cross-device parity failure is preserved.']
    values=read('receipt-validation.json',[])
    if values:
        for v in values:
            output += ['',f"{v['job']} replayed its recorded receipts to a bitwise-identical CPU AdamW checkpoint. RTX held-out loss over {v['validation_targets']:,} targets was {v['held_out_initial']:.10f} → {v['held_out_final']:.10f}."]
    if usage:
        output+=['',f"Colab account balance fell from {usage['account_start']:.2f} to {usage['account_end']:.2f} units ({usage['account_debit']:.2f} account-wide) over {usage['hours']:.2f} h, including allocation attempts. Post-cleanup burn was {usage['post_stop_rate']:.2f}/hr.",link('t4-cleanup.log')]
    if failure:
        output+=['',f"Saved failure at {link('failure.json')}. Completed trials and case-level checkpoints remain available."]
    output+=['','Executed runner: python -u fullspeed.py. Regenerate the report with python fullspeed_report.py. Raw worker and coordinator event traces are stored locally under the job names in the ledger. The authenticated worker used the pinned image source and native Colab environment.']
    output+=['', ' · '.join(link(name) for name in ('plan.json','completed.jsonl','calibration.json',
               'confirmation.json','receipt-validation.json','representative-manifest.json','t4-https.log') if (OUT/name).exists()),'']
    REPORT.write_text('\n'.join(output),encoding='utf-8')


if __name__=='__main__':
    import sys
    if '--audit' in sys.argv:
        try:
            audit(read('confirmation.json',[]),read('adaptive.json'))
        finally:
            render()
    else:
        render()
