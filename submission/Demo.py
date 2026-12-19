"""Display and recompute comparisons from the bundled, recorded evidence."""
import json
from pathlib import Path
from statistics import median


EVIDENCE = Path(__file__).resolve().with_name('evidence')


def load(name):
    return json.loads((EVIDENCE / name).read_bytes())


def split(row):
    return f"{row.get('host', 0)}/{row.get('guest', 0)}"


def main():
    print('SE-315 | RECORDED EVIDENCE | OFFLINE REPLAY')
    print('This replay reads measurements from JSON. It performs no training.')

    small = load('small-batch.json')
    print(f"\nBatch 128 fixed split   {median(r['ratios']['fixed']['over_solo'] for r in small):.3f}x warm vs RTX")
    cal = next(r for r in load('calibration.json')
               if r['two_gpu']['batch'] == 512 and r['two_gpu']['guest_examples_requested'] == 48)
    print(f"Batch 512 calibration  {cal['warm_speedup']:.3f}x warm, {cal['whole_job_speedup']:.3f}x whole job")
    pairs = load('confirmation.json')
    print('Batch 1024    RTX-only -> fixed 856/168')
    ratios = []
    for i, row in enumerate(pairs, 1):
        solo, joint = (row[key]['whole_job_seconds'] for key in ('solo', 'two_gpu'))
        ratios.append(solo / joint)
        print(f"  pair {i}  {solo:7.2f} s -> {joint:7.2f} s   {ratios[-1]:.3f}x")
    print(f'  median whole-job speedup {median(ratios):.3f}x')

    replay = load('scheduler-replay.json')
    sample = replay[0]['worked_transition']
    lag = sample['measured']['host']['adapter_download_seconds']
    print(f"\nScheduler replay        {sum(row['matching_steps'] for row in replay)} saved decisions")
    print(f"  RTX request residual  {lag:.2f} s")
    print(f"  original              {split(sample['old_split'])} -> {split(sample['next_split'])}")
    print(f"  corrected replay      {split(sample['old_split'])} -> {split(sample['robust_counterfactual_split'])}")
    auto = load('cached-auto.json')
    auto_ratios = [r['automatic_over_solo_whole_job'] for r in auto]
    print(f'Batch 2048 cached auto  {median(auto_ratios):.3f}x median against RTX with probes')
    print('  Automatic includes teardown. RTX timing ends before teardown.')

    cpu, fresh = load('cpu-delivery.json'), load('fresh-training.json')
    print(f"\nCPU delivery, {cpu['examples']} matched examples")
    for mode in ('individual', 'bundle'):
        row = cpu[mode]
        print(f"  {mode:<17} {row['requests']:>4} requests  {row['body_bytes']:>8,} bytes  {row['seconds']:>7.2f} s")
    print('Batch 2048 fresh inputs | one three-update match | 1628/420 fixed')
    for mode in ('rtx-only', 'individual-off', 'bundle-off', 'bundle-on'):
        row = fresh[mode]
        print(f"  {mode:<17} {row['whole_job_seconds']:>7.2f} s wall  {sum(row['guest_data_wait_seconds']):>7.2f} s input wait")

    audit, parity = load('six-update-audit.json'), load('original-parity.json')
    losses = audit['held_out']
    verdict = 'PASS' if audit['protocol_pass'] else 'FAIL'
    strict = 'PASS' if parity['adapter_delta']['pass'] else 'FAIL'
    print(f"\nProtocol {verdict} | commits {audit['commit_ids']} | original strict parity {strict}")
    print(f"  bit-identical receipt replay: {audit['checkpoint_replay_bit_identical']}")
    print(f"  held-out loss: {losses['before_both']} initial")
    print(f"                 {losses['after_rtx']} RTX, {losses['after_wan']} WAN")


if __name__ == '__main__':
    main()
