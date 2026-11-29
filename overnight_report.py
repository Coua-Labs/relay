"""Render the overnight report and plots from completed records, including partial runs."""

import json
from pathlib import Path
from statistics import median
import subprocess

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


OUT=Path('evidence/adaptive/overnight')


def read(name, default=None):
    path=OUT/name
    return json.loads(path.read_bytes()) if path.exists() else default


def link(name,label=None):
    return f'[{label or name}]({OUT.as_posix()}/{name})'


def split(s):
    return f"{s.get('host',0)}/{s.get('guest',0)}"


def plots(headline, dynamic):
    palette={'solo':'#263e64','equal':'#687781','fixed':'#087e78','adaptive':'#af5524'}
    labels={'solo':'RTX-only','equal':'Equal','fixed':'Calibrated fixed','adaptive':'Robust adaptive'}
    fig,ax=plt.subplots(figsize=(8.8,4.6),layout='constrained')
    for mode in labels:
        pts=[(b,v[mode]['tps']) for b,v in sorted(headline.items())]
        if pts:
            x,y=zip(*pts)
            ax.plot(x,y,'o-',label=labels[mode],color=palette[mode])
    ax.set(title='Warm Qwen LoRA throughput | three completed blocks per point',
           xlabel='Global batch (microbatch 1)',ylabel='Valid targets per second',xticks=[32,64,128])
    if headline:
        ax.legend()
    else:
        ax.text(.5,.5,'Three-block measurements pending',transform=ax.transAxes,ha='center')
    ax.grid(axis='y',alpha=.25)
    fig.savefig(OUT/'throughput.png',dpi=170)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.8,4.6),layout='constrained')
    measured=len(dynamic)==2
    ax.axvspan(5.5,13.5,color='#e7cfb1',alpha=.45,label='RTX delay phase')
    for mode in ('fixed','adaptive'):
        seq=(dynamic[mode]['splits'] if measured else
             [r['split'] for r in read('controlled-model-replay.json')['results'][mode]['trace']])
        ax.step(range(len(seq)),[r['host'] for r in seq],where='mid',label=mode.capitalize(),
                linestyle='-' if measured else '--',color=palette[mode])
    ax.set(title='Changing availability | '+('measured WAN controlled delay' if measured else 'modeled replay'),
           xlabel='Update',ylabel='RTX examples (T4 gets the remainder)',ylim=(0,33))
    ax.legend()
    ax.grid(axis='y',alpha=.25)
    fig.savefig(OUT/'allocation.png',dpi=170)
    plt.close(fig)


def main():
    audit=read('historical-replay.json')
    ledger=OUT/'completed.jsonl'
    trials=[json.loads(r) for r in ledger.read_bytes().splitlines()] if ledger.exists() else []
    dynamic={r['mode']:r for r in trials if r['delay']}
    headline={}
    for batch in (32,64,128):
        paired=read(f'pairs-{batch}.json',[])
        if len(paired)!=3:
            continue
        headline[batch]={}
        for mode in ('solo','equal','fixed','adaptive'):
            rows=[next(r for r in b['trials'] if r['mode']==mode) for b in paired]
            headline[batch][mode]={
                'tps':median(x['tps'] for x in rows),'blocks':[x['tps'] for x in rows],
                'wall':median(x['whole_job_wall_seconds'] for x in rows),
                'splits':[split(x['splits'][-1]) for x in rows],
                'over_solo':median(b['ratios'][mode]['over_solo'] for b in paired),
                'over_equal':median(b['ratios'][mode]['over_equal'] for b in paired)}
    plots(headline,dynamic)
    close=max(((r['tps']/rows['solo']['tps'],batch,mode) for batch,rows in headline.items()
               for mode,r in rows.items() if mode!='solo'),default=None)
    verdict='Historical scheduler replay verified. Fresh three-block results are pending.'
    if close:
        verdict=f'The closest two-GPU median was {close[0]:.3f}× RTX-only at batch {close[1]} ({close[2]}).'
        verdict+=(' RTX-only led at every completed batch size.' if close[0]<1 else ' A median crossover was measured.')
    lines=['# Overnight WAN scheduler and crossover results','',f'**Verdict.** {verdict}','',
           '## Original allocation diagnosis','',
           'All 105 historical assignments replayed exactly. Host and guest worker logs agreed with the receipt role, assigned IDs, completed valid targets and adapter version. Host was the RTX 5060 Ti Docker worker. The authenticated guest identified itself as a Tesla T4.','',
           '| Block, observed step | RTX/T4 before | RTX assignment component | Transfer EMA RTX / T4 | Original next | Revised next on same inputs |','|---|---:|---:|---:|---:|---:|']
    for block in audit:
        w=block['worked_transition']; h=w['measured']['host']; ema=w['original_ema']
        lines.append(f"| {block['block']}, {w['observed_step']} | {split(w['old_split'])} | {h['adapter_download_seconds']:.2f} s | {ema['host']['exposed_transfer_seconds_ema']:.2f} / {ema['guest']['exposed_transfer_seconds_ema']:.2f} s | {split(w['next_split'])} | {split(w['robust_counterfactual_split'])} |")
    lines += ['', 'In block 1, the controller interpreted a 67.82 s RTX assignment-request residual as transfer service. Its EMA reached 38.27 s for RTX versus 19.95 s for T4 despite estimated compute rates of 1,967 versus 716 valid targets/s. It moved 31/1 to 27/5 because its model reduced the predicted slowest finish from 40.27 s to 40.01 s. The revised replay kept 31/1.',
              '', 'The original compute-service clock includes adapter installation, synchronized backward, result serialization and deliberate delay. Barrier polling is tracked separately after submission. The accepted assignment RPC excludes queue and service time measured inside the handler. Its residual can include delays outside the handler. The traces show receipt order and worker-local durations, but do not establish overlapping CUDA intervals or the precise cause of the 68 s spikes. The legacy transfer estimator also combined the current download with the prior upload. The revised opt-in policy pairs current assignment with current ingress, uses a five-sample median and a three-sample bootstrap, and bases compute on synchronized gradient time plus deliberate delay. An isolated 68 s spike now passes the focused regression. Sustained latency still enters the estimate.',
              '', 'The earlier 2,252.65 targets/s measured in-process model work and CPU AdamW. The WAN-suite RTX-only result of 1,221.47 included assignment and receipt handling, serialization, durable commits and its worker route. GPU compute was similar, about 1.75 s in the WAN suite versus a 1.78 s earlier in-process update. Overnight ratios use only contemporaneous same-path baselines.',
              '',link('historical-replay.json','105-step replay and timing evidence'),'',
              '## Fixed calibration','',
              'Two warm-ups and four measured updates per split. The fastest two-worker calibration is selected, with ties favoring more RTX work. Receipt offsets use the coordinator clock and include data sent before the receipt. They are not raw cross-machine timestamp differences.','',
              '| Batch | RTX/T4 | Targets/s | s/update | RTX compute s | T4 compute s | RTX receipt s | T4 receipt s | Whole job s |',
              '|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(x):
        return '—' if x is None else f'{x:.3f}'
    for b in (32,64,128):
        for t in [r for r in trials if r['name'].startswith(f'on-cal-{b}-')]:
            h=t['worker_median']['host']; g=t['worker_median'].get('guest',{})
            lines.append(f"| {b} | {t['share']}/{b-t['share']} | {t['tps']:.1f} | {t['measured_seconds']/t['measured']:.2f} | {fmt(h['actual_compute_seconds'])} | {fmt(g.get('actual_compute_seconds'))} | {fmt(h['_arrival_elapsed_seconds'])} | {fmt(g.get('_arrival_elapsed_seconds'))} | {t['whole_job_wall_seconds']:.1f} |")
    for b in (32,64,128):
        cal=read(f'calibration-{b}.json')
        if not cal:
            continue
        solo=cal['calibration'][0]
        best=next(r for r in cal['calibration'] if r['share']==cal['selected'])
        saved=solo['worker_median']['host']['actual_compute_seconds']-best['worker_median']['host']['actual_compute_seconds']
        gained=(solo['measured_seconds']-best['measured_seconds'])/solo['measured']
        lines += ['',f"Batch {b} selected {best['share']}/{b-best['share']}. It saved {saved:.3f} s of RTX compute and {gained:.3f} s end to end per step (positive is faster)."]
    cal=read('calibration-32.json')
    if cal:
        solo,tiny=cal['calibration'][:2]
        t=tiny['worker_median']['guest']
        transfer=t['adapter_download_seconds']+t['gradient_upload_seconds']
        minimum=(transfer+t['actual_compute_seconds'])/(solo['worker_median']['host']['actual_compute_seconds']/32)
        lines+=['',f"One guest example still transferred a {tiny['adapter_bytes']:,}-byte adapter and a {tiny['gradient_bytes_per_worker']:,}-byte gradient. The measured guest download plus upload took {transfer:.2f} s and its example took {t['actual_compute_seconds']:.3f} s to compute. **Prediction:** under fixed transfer and linear RTX compute, perfect overlap and zero coordinator overhead would still require about {minimum:.0f} RTX examples per update to outrun that one-example guest branch. This is a necessary condition."]
    lines += ['', '## Fresh paired throughput','',
              'Three warm-ups and seven measured updates per mode and block were declared before running. Global batches, initialization and prefetch-off warm-cache state match within a batch size. RTX used the same Docker bridge path in all overnight modes. T4 used private HTTPS. Whole-job wall includes startup, warm-up and log retrieval. Calibration costs are above.','',
              '| Batch | Mode | Final RTX/T4 per block | Targets/s per block | Median targets/s | Median wall s | Median paired / equal | Median paired / RTX |',
              '|---:|---|---|---|---:|---:|---:|---:|']
    for b,rows in headline.items():
        for mode,r in rows.items():
            lines.append(f"| {b} | {mode} | {', '.join(r['splits'])} | {', '.join(f'{x:.1f}' for x in r['blocks'])} | {r['tps']:.1f} | {r['wall']:.1f} | {r['over_equal']:.3f}× | {r['over_solo']:.3f}× |")
    lines += ['',f'![Throughput plot]({OUT.as_posix()}/throughput.png)','', '## Changing availability','']
    if len(dynamic)==2:
        f,a=(dynamic[k] for k in ('fixed','adaptive'))
        lines += [f"Real WAN controlled post-backward delay used six normal, eight delayed and six restored updates. Both began at {split(f['splits'][0])}. Whole-job wall was {f['whole_job_wall_seconds']:.1f} s fixed and {a['whole_job_wall_seconds']:.1f} s adaptive ({f['whole_job_wall_seconds']/a['whole_job_wall_seconds']:.3f}×).",
                  f"Adaptive RTX allocation by phase was {[x['host'] for x in a['splits'][:6]]}, {[x['host'] for x in a['splits'][6:14]]}, and {[x['host'] for x in a['splits'][14:]]}. All transition steps are included."]
    else:
        lines += ['The dashed lines are a modeled controlled-rate replay. No complete measured changing-load pair was available.',link('controlled-model-replay.json')]
    lines += ['',f'![Allocation plot]({OUT.as_posix()}/allocation.png)','', '## Correctness, budget and demo','',
              'Completed trials checked disjoint membership, matching versions, valid target counts, finite losses and one commit per step. The original six-step protocol pass and strict parity failure at atol 1e-5 and rtol 1e-4 are unchanged. Its initial / RTX final / WAN final held-out losses remain 3.073161001280537 / 3.064788870924101 / 3.0647888521509845.']
    v=read('receipt-validation.json',[])
    for r in v:
        lines += ['',f"{r['job']} reproduced its CPU AdamW checkpoint bit for bit. RTX held-out loss over 8,128 targets was {r['held_out_initial']:.10f} → {r['held_out_final']:.10f}."]
    if v:
        lines+=['', 'These are short-run losses on the same 64 validation windows.',link('receipt-validation.json')]
    else:
        lines+=['','Fresh receipt replay and validation are pending.']
    usage=read('usage-final.json')
    if usage:
        lines += ['',f"Colab displayed {usage['account_start']:.2f} → {usage['account_end']:.2f} units, a {usage['account_debit']:.2f} account-wide debit over {usage['elapsed_hours']:.2f} h. Other account activity limits T4 attribution. Post-stop burn was {usage['post_stop_rate']:.2f}/h.", link('t4-cleanup.log')]
    if read('failure.json'):
        lines += ['',f"The recorded stop condition is in {link('failure.json')}. Completed trials remain in the ledger.",
                  'To resume within the recorded budget, run python overnight_prepare.py, approve the new shortcut, then run python -u overnight.py. The runner skips completed cases and gives any interrupted case a new job ID. Next experiment is the first unfinished case in the declared priority order.']
    head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    lines += ['', 'For the instructor, run this on the experiment host with the saved traces:', '',
              '    python overnight_audit.py', '',
              'It replays all 105 decisions. Block 1 prints original 31/1 to 27/5 and revised 31/1. The saved trace and plots provide an offline demo.',
              '', f"Branch experiment/wan-scheduler-crossover, source snapshot {head}. The detached run used python -u overnight.py. Run python overnight_report.py to regenerate this report from finished records.",
              '', f"{link('plan.json')} · {link('completed.jsonl','local trial ledger')} · {link('t4-https.log','guest HTTPS proof')} · [runner](overnight.py)",'']
    Path('OVERNIGHT_WAN_RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    main()
