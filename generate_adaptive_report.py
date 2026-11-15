"""Render a paste-ready report directly from measured, sanitized evidence."""
import json
import os
from pathlib import Path
import statistics as S
import sys

ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence/adaptive'
def read(name):return json.loads((E/name).read_text(encoding='utf-8-sig'))
def fmt(x,n=3):return f'{x:.{n}f}'

def main(output):
    d=read('summary.json');image=read('image.json');manifest=read('manifest.json')
    numerical=read('gradient-delta-comparisons-final.json');checks=read('checks-final.json')
    controlled=[r for r in d['controlled'] if not r['prefetch']]
    gains=[100*r['throughput_gain_fraction'] for r in controlled]
    cpu_error=max(c['comparison']['max_abs'] for c in d['cases'] if c['device']=='cpu')
    cpu_rel=max(c['comparison']['max_relative_l2'] for c in d['cases'] if c['device']=='cpu')
    grad_abs=max(s['gradient_comparison']['max_abs'] for c in numerical['cases'] for s in c['steps'])
    grad_rel=max(s['gradient_comparison']['max_relative_l2'] for c in numerical['cases'] for s in c['steps'])
    delta_abs=max(c['adapter_deltas']['max_abs'] for c in numerical['cases'])
    delta_rel=max(c['adapter_deltas']['max_relative_l2'] for c in numerical['cases'])
    pairs=[p for p in d['prefetch_pairs'] if p['device']=='cuda']
    prefetch_rows=[]
    for p in pairs:
        candidates=[c for c in d['cases'] if c['device']=='cuda' and c['data_case']==p['data_case'] and c['policy']=='adaptive']
        sizes={c['prefetch']:sum(w['input_bytes'] for w in c['measured_worker_totals'].values()) for c in candidates}
        prefetch_rows.append(f"| {p['data_case']} | {fmt(p['off']['median_worker_data_ready_wait_seconds']*1000,1)} / {fmt(p['on']['median_worker_data_ready_wait_seconds']*1000,1)} ms | {fmt(p['off']['median_step_seconds'])} / {fmt(p['on']['median_step_seconds'])} s | {sizes[False]:,} / {sizes[True]:,} B |")
    solo_rows=[]
    for b in ['8','32','64']:
        v=d['solo'][b]
        trials=', '.join(fmt(x['valid_targets_per_second'],2) for x in v['blocks'])
        solo_rows.append(f"| {b}{' (10 Nov, historical)' if b=='8' else ''} | {fmt(v['median_targets_per_second'],2)} | {fmt(v['median_step_seconds'])} s | {trials} |")
    trials='; '.join(f"block {r['block']}: {fmt(100*r['throughput_gain_fraction'],2)}%" for r in controlled)
    equal_wait=S.median(r['equal']['median_worker_peer_wait_seconds'] for r in controlled)
    adaptive_wait=S.median(r['adaptive']['median_worker_peer_wait_seconds'] for r in controlled)
    eq=next(c for c in d['cases'] if c['device']=='cuda' and c['policy']=='equal' and c['data_case']=='warm example cache')
    source=manifest['source'];load=read('archive-load-final.json');preload=read('preload.json')
    host=read('launcher-host-final-join.json');guest=read('launcher-guest-final-join.json')
    network=read('tailscale-stage.json')
    network_ready=all(network.get(k) for k in ('serve_configured','host_https_authenticated','worker_https_authenticated'))
    host_verdict='HOST PREPARED' if network_ready else 'HOST PARTIAL'
    network_result=('Private Serve is configured; authenticated HTTPS passed from Windows and the exact worker image. HTTPS invites are ready under ignored private/p3/. Independent-network access is untested.' if network_ready else 'Tailscale installed and signed in; Serve approval/HTTPS verification is pending. No host/container HTTPS pass or WAN measurement.')
    next_action=('Host approval is complete. When the second physical NVIDIA GPU on another network is available, share the host device with that trusted owner, restrict access to TCP 443 and relay the next assignment. Optional status command: `python p3_host.py status --name adaptive-final`.' if network_ready else 'Run `.\\\\HOST_NETWORK_SETUP.cmd`, approve Serve in the local browser and press Enter for Windows/worker HTTPS verification. Then relay a new assignment when the second physical GPU is available.')
    feature=os.environ.get('SE315_FEATURE_SHA','origin/feature/adaptive-scheduling (resolve with git rev-parse origin/feature/adaptive-scheduling)')
    assert load['pass'] and load['image_id']==image['image_id']
    assert all(c['comparison']['pass'] for c in d['cases'])
    text=f'''# SE-315 adaptive scheduling handoff — 16 November 2026

**LOCAL ENGINEERING VERIFIED; {host_verdict}.** The scheduler, bounded prefetch, numerical checks and restart/replay behavior passed locally. This uses one physical RTX 5060 Ti and logical CPU workers. **P3/WAN and independent-GPU speedup remain unverified.** The 10% scheduling target is met only in the explicitly injected CPU imbalance experiment.

Private repository: https://github.com/crankysmh47/distributed-gpu-finetuning

Workspace: `C:\\sem5\\Cloud\\Project5\\pilot`. Verified remote `main`: **291606ef0f65dd4240644db4db6d454b813564f5**, exactly the clean handoff HEAD. Feature: **{feature}**. The feature branches from that published baseline; main remains the default and retains the independently runnable original pilot. No unrelated remote/history was reused, no visibility changed, and all pushes are normal non-force pushes. The authenticated personal account is `crankysmh47`. Whole-history and candidate-content audits found no publication blocker; models, data, archives, caches, invites and private network logs remain outside Git.

| Gate | Observed result / status | Topology | Evidence under evidence/ |
|---|---|---|---|
| P0 | Host PASS: Windows 11 build 26200, driver 616.92, RTX 5060 Ti 16,311 MiB, Docker 29.6.1; exact-image real CUDA forward/backward passed. Guest pending. | One PC | adaptive/inventory.json, launcher smoke records |
| P1 | PASS: unchanged FP64 1e-10/1e-8 and FP32 1e-5/1e-4 gates; matched microbatch 1. Original microbatch-8 failure preserved. | CPU fixture and one physical GPU | adaptive/checks-final.json, gradient-delta-comparisons-final.json; original qwen-parity*.json |
| P2 | PASS: durable adaptive plans, unequal counts, 2/3 logical workers, conflicting replay rejection, guest interruption, coordinator death before/after commit, real launcher updates 0 and 1. | Logical CPU workers / two containers sharing one GPU | adaptive/faults-final-runtime/, crash-checks-final.json, launcher-reference-final.json |
| P3 | {host_verdict} / real guest DEFERRED. {network_result} | Host staging only | adaptive/tailscale-stage.json, ADAPTIVE_GUEST_HANDOFF.md |
| P4 | PARTIAL: new host-only batches 32/64 measured; three matched blocks per size. Two-host matrix prepared, not run. | One GPU only | adaptive/solo-b32/, solo-b64/, two-host-plan.json |

The real preset remains Qwen/Qwen2.5-0.5B, FP32, microbatch 1 including the reference, LoRA r4 q_proj/v_proj, alpha8/dropout0, 128-token windows, seed315, CPU-authoritative AdamW 1e-4/zero decay. Trainable parameters: **270,336**. Model/tokenizer revision: `{source['model_revision']}`. WikiText-2-raw-v1 revision: `{source['dataset_revision']}`. Preprocessing is unchanged: newline join, no special tokens, nonoverlapping windows, first 1,024 training and 64 separate validation windows, drop tail, deterministic even/odd pools and cyclic batches. Validation never leaves the host. Initial adapter SHA: `11cf6acba149c2bf436593c14be5083e541f34c71048a2ed4f97caf5a545332c`. Per-size comparisons use identical IDs, valid targets, initialization, optimizer and held-out data; global coverage and version assertions passed.

Equal/adaptive and prefetch off/on are normal `p3_host.py create` options. The scheduler enumerates integer splits, uses EMA(alpha .5) valid-target compute rates plus exposed transfers and cache costs, starts equal, limits each boundary change to ceil(batch/8), and prevents crossing equal in one noisy observation. Every configured active worker receives at least one example. Membership is fixed per bounded job; a disconnect waits/retries the checkpointed plan. Example objects are authorized only for current or one tentative assignment, and explicit host-only records remain host-only. Tentative inputs confer no training authority; only a committed adapter/version starts forward. One executor holds at most current plus one future batch and joins identical in-flight work. Files are SHA-verified before atomic cache insertion. Only the coordinator divides summed gradients by global valid targets and steps AdamW.

**Measured scheduling target:** three varied-order blocks, 18 fixture updates per mode, global batch32, FP64 fixture AdamW (lr .01, zero decay). This is real CPU autograd plus an injected .002-second service cost per target; guest cost is multiplied by four at steps4–11, restored at12. During the complete predefined slowdown window, median paired-block throughput gain over equal is **{S.median(gains):.2f}%** ({trials}). First changed allocation is step5 (blocks 0/2: 16+16 to20+12; block 1: 16+16 to19+13): response **one committed step**, within the five-step target. Median per-worker peer wait falls from **{equal_wait:.3f} to {adaptive_wait:.3f} seconds**. Recovery starts at step13; all final splits and predictions are logged. All three adaptive-without-prefetch runs return to16+16 by step17. No miss of the injected-imbalance target; warm shared-GPU runs did not establish a speedup. A real heterogeneous-GPU 10% gain is still pending.

**Measured numerical/recovery evidence:** final fixture runs have max absolute / per-tensor relative-L2 parameter error **{cpu_error:.6g} / {cpu_rel:.6g}** at atol1e-10/rtol1e-8. Final FP32 Qwen batch32 gradient comparisons: **{grad_abs:.6g} / {grad_rel:.6g}**; adapter-delta comparisons: **{delta_abs:.6g} / {delta_rel:.6g}**, at unchanged atol1e-5/rtol1e-4, no failing tensor. The earlier batch8/32/64 image checks also passed and are retained as initial numerical evidence; final runtime reruns cover batch32. The old reference-microbatch8 failure remains a failure, not a widened gate. After killing a guest after its first backward and before upload, committed steps were `[]`, version0; rejoin reused its plan/examples and committed `[0,1,2,3,4,5]` once. Clean/retry parameter comparison passed. Coordinator exit71 before commit restarted at `[]`/v0; exit72 after commit restarted at `[0]`/v1; replay finished `[0,1,2]` with exact parameters and optimizer moments against clean. Three logical workers and the 18/20-target equal-example fixture passed.

**Measured host-only kernel baselines:** 3 blocks × (5 warm-up +30 measured), sequential with no other training mode running. These include CPU AdamW but omit SQLite protocol durability; use the prepared same-authority solo modes for a fair future protocol comparison. Batch8 is historical and is not a matched across-date speedup control.

| Global batch | Median valid targets/s across blocks | Median of block median step | Individual block targets/s |
|---|---:|---:|---|
{chr(10).join(solo_rows)}

Batch32 fixed 35-update elapsed trials: 62.601, 63.589, 63.189 seconds; batch64: 132.660, 138.988, 132.264 seconds (warm files, setup/validation excluded). Initial held-out loss is3.073161; after35 updates it is2.979523 for32 and2.969674 for64. Token budgets differ between sizes; these losses are not a matched-work quality claim. Actual solo32 image is in solo-runtime.json and solo64 image in solo64-runtime.json; their train/benchmark source hashes equal the final release.

**Measured prefetch comparison:** real Qwen batch32, one physical GPU shared by two workers, one short block/mode, steps1–2 below after excluding startup step0. The missing case fetches genuinely absent input files over local HTTP with injected20ms/file latency; it is not a WAN test. Static model content is preloaded in every case. Warm input caches are emulated by offline preloading the shareable objects used by the run into separate logical-worker caches; normal launcher authorization/isolation is checked separately.

| Input case | Median worker data-ready wait off/on | Median coordinator step off/on | Whole-run new input bytes off/on |
|---|---:|---:|---:|
{chr(10).join(prefetch_rows)}

These are short engineering timings, not a three-block independent-GPU speedup result. Extra speculative bytes remain counted when a tentative split changes. **Prefetch stays off by default**; larger-batch cache staging can help locally, but a default change needs the matched real-guest comparison. Existing baseline batch8 warm staging was small and did not establish an end-to-end benefit.

Per-worker records include example IDs/counts, valid targets, actual compute, injected service delay, adapter request/download/prepare, gradient upload, input-ready wait, coordinator queue wait, peer wait, fetch intervals/overlap and bytes by class. Coordinator logs use its own elapsed clock through durable completion. In final equal batch32 warm runs, median adapter download is **{eq['median_worker_adapter_download_seconds']*1000:.2f}ms**, exposed gradient upload **{eq['median_worker_gradient_upload_seconds']*1000:.2f}ms**, aggregation/optimizer/checkpoint **{eq['median_coordinator_commit_seconds']:.3f}s**. Queue wait is separated from download; overlapping fetch/compute and both workers' waits are not added to a global elapsed time. The timing-only log is flushed without an additional durable optimizer transaction; critical receipts, plans, optimizer and cursor retain SQLite WAL/FULL durability. Live heartbeats avoid repeated durable writes. A crash can lose a noncritical timing-log tail; SQL remains the commit authority, and missing crash-tail timing is not inferred. Gradient streaming is only a possible follow-up: uploads occur after backward, but local exposed upload is small compared with durable commit cost; establish its WAN critical tail first.

**Modeled, not measured:** raw adapter and gradient are1,094,464 bytes each; base64 tensor bodies alone are2,918,576 bytes per guest round trip, before control. At assumed symmetric100Mbps plus20ms round-trip latency this is .2535 seconds; at20Mbps it is1.1874 seconds. With host batch32 compute1.7744 seconds and an assumed equally fast guest, the optimistic compute saving is .8872 seconds, implying about26.9Mbps minimum if checkpoint/control overhead is ignored. Current measured durable commit cost invalidates that optimistic kernel-only break-even at32. The prepared protocol solos include identical durability, so measure those before drawing a speedup conclusion. Summary.json also models guest rates .5/1/2 against the *faster assumed solo* (C/max(1,r)), not always the host. Cold static transfer, image import, prerequisites and hands-on time are separate; no cold WAN fixed-work time is claimed.

Immutable final worker: `{image['image_id']}`, linux/amd64. Archive SHA256: `{image['archive_sha256']}`, **{image['archive_bytes']:,} bytes**, `artifacts/adaptive-worker-final.tar.gz`; export **{image['export_seconds']:.3f}s**. Archive validation/load passed in **{load['seconds']:.3f}s with the exact image already installed**, not a fresh-Docker/cold onboarding measurement. Original baseline image/archive remain available and their archive SHA was rechecked. Final source hashes, pinned coordinator snapshot and full model/tokenizer/shard hashes are in release-verification.json and manifest.json.

Normal launcher rehearsal passed by full image ID, no clone/Python/pip on the guest path. Host/guest static network bytes are **{sum(host['network_content_bytes'].values()):,}/{sum(guest['network_content_bytes'].values()):,}**; assigned input, update and probe traffic are separate. Ready times are **{host['ready_seconds']:.3f}/{guest['ready_seconds']:.3f}s** in this host-only rehearsal, not friend prerequisite/hands-on/WAN times. The preloaded static inventory is **{preload['static_bytes_excluding_metadata']:,}+{preload['metadata_bytes']:,} metadata bytes**, with no training/validation shard. Earlier Docker-stop and corrupted-cache retries are preserved separately and excluded from performance conclusions. Fixed failures: restart an owned stopped authority; PowerShell5.1 File.Replace requires NullString.Value; reuse an already verified temporary download; completed jobs report JOB_COMPLETE before large downloads/false Ready; adapter sends no longer hold the coordinator lock. The shipped bundle/instructions are dist/se315-friend.zip and FRIEND_README.md, hash in friend-bundle.json.

Exact executed history and current replay commands: **ADAPTIVE_COMMANDS.md**. Code: scheduling.py, adaptive.py, adaptive_worker.py, session.py, p3_host.py and Join-SE315.ps1. Sanitized per-case/step records: evidence/adaptive/cpu-final-runtime/, qwen32-final-runtime/ and their workers/ JSONL files; solo-b32/ and solo-b64/ contain individual trials. Numerical/fault paths: checks-final.json, gradient-delta-comparisons-final.json, faults-final-runtime/, fault-clean-retry-comparison.json, crash-checks-final.json, launcher-reference-final.json. Full local records and SQLite state stay under ignored artifacts/adaptive-*-final-runtime and artifacts/jobs/. Sanitization removes repeated cache-ID inventories only (count+SHA retained); no numerical/timing/sample-coverage fields were removed. Inventory, artifact manifest, audits and raw structured metrics are under evidence/adaptive/. Live invite/approval/network files are deliberately excluded.

**Next owner/planning action:** {next_action} Until then the fresh six-update equal-batch8 `adaptive-final` authority stays at step/version0 with no GPU workers. Simple eventual friend procedure: extract the four-file zip, open Join.cmd, paste the private invite, leave it running; Stop.cmd leaves with caches intact. Fresh Windows/NVIDIA prerequisites and USB/LAN preload are on one screen in FRIEND_README.md. No friend Docker data is cleared.

Still pending: physical guest inventory, independent-network route/bandwidth, invite-to-Ready/first correct WAN commit, cold/partly cached/preloaded WAN bytes/times, actual human actions/time, heterogeneous parity and interruption/rejoin, faster-solo/equal/adaptive/prefetch three-block benchmark. The proposed15-job matrix (5 warm-up+30 measured/mode/block) is two-host-plan.json. It uses the same host CPU authority/durability in every mode; guest-only compute includes the host link. No WAN, two-GPU speedup, elastic failover or larger-microbatch claim is made.
'''
    for old,new in [('batch32','batch 32'),('batch64','batch 64'),('batch8','batch 8'),('microbatch8','microbatch 8'),('alpha8/dropout0','alpha 8/dropout 0'),('seed315','seed 315'),('steps4','steps 4'),('at12','at 12'),('step5','step 5'),('step13','step 13'),('step17','step 17'),('to20','to 20'),('to19','to 19'),('to16','to 16'),('atol1','atol 1'),('rtol1','rtol 1'),('version0','version 0'),('exit71','exit 71'),('exit72','exit 72'),('is3.','is 3.'),('after35','after 35'),('is2.','is 2.'),('for32','for 32'),('for64','for 64'),('injected20','injected 20'),('20ms','20 ms'),('100Mbps','100 Mbps'),('20Mbps','20 Mbps'),('compute1.','compute 1.'),('about26.9','about 26.9'),('proposed15','proposed 15')]:text=text.replace(old,new)
    Path(output).write_text(text,encoding='utf-8')
    print('Wrote '+str(output))

if __name__=='__main__':main(sys.argv[1] if len(sys.argv)>1 else ROOT/'ADAPTIVE_REPORT.md')
