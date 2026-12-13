# SE-315 final verification

## Test environment

Windows x64 and the Ubuntu 26.04 WSL test instance ran the 0.5.0 installer. The enrolled workstation exposed one physical RTX 5060 Ti with 16,311 MiB. The packaged runner used the pinned shared image and offline model files. No paid resources were used.

| Area | Result |
| --- | --- |
| Windows installation | The actual installer created a Start menu shortcut, started the packaged controller, and rejected unauthenticated status with HTTP 404. A fresh app payload plus its installer occupied 33,082,735 bytes. The pre-existing shortcut was restored after the isolated test. |
| Ubuntu installation and upgrade | WSL installed and opened the candidate. Settings persisted during an upgrade and a repeat open. Removing the isolated shortcuts preserved the state. CUDA training on native Ubuntu and complete Windows uninstall were not exercised. |
| Regression suite | All seven installer checks passed. The pinned container passed ten elastic tests, selection, 12 adaptive protocol cases, three transaction/crash scenarios, FP64 fixture parity, polling retry checks, and the historical scheduling replays. |
| Pairing, idle lending, standby, late join, departure, re-entry, and revocation | Loopback protocol tests, idle-detection samples, and deterministic multi-worker recovery passed. Prior installed shared-GPU VM evidence remains available in [Feature 8 verification](installer/FEATURE8_ELASTIC.md). An independent physical guest was unavailable. |
| Custom datasets and both architectures | TXT, CSV, JSON, JSONL and map-style previews passed fixtures. Packaged Qwen and SmolLM2 jobs trained, exported and independently loaded adapters using real local CUDA in the compatibility phase. Two logical workers per model matched an independent CPU reference within documented tolerances. |
| Queue and reports | Capacity, FIFO order, idempotent submission, cancellation, restart and failed-start promotion passed. The desktop dashboard and JSON/CSV use committed records. Tests cover uneven valid-token counts and abandoned receipts. |
| Cache cleanup | The matching cached 4,011,648,851-byte archive was removed in an isolated app state while its original hardlink and installed image remained. Warm local CUDA training then worked without a host archive. A cold Docker import still requires the supported disk budget. |
| Worker optimization | FP32 tuning, BF16, FP16, Auto and FP32 fallback were exercised for SmolLM2 on the RTX 5060 Ti. The combined package completed matched one-update FP32 and Auto jobs, including adapter reload. See [measured results](PRODUCT_COMPLETION.md#phase-5). |
| Backup integrity | A local encrypted snapshot of a completed real checkpoint restored into a separate directory in 0.031 seconds. The restored SQLite database passed integrity and version checks. A modified archive failed authentication. An ephemeral key was used in the drill. Independent off-host restore and its 30-minute target remain open. See [the AEAD API used in the test](https://cryptography.io/en/latest/hazmat/primitives/aead/). |

## Windows restart repair

The first hard-stop trial left a committed update readable from Windows. The restarted container reported a disk I/O error while reopening the WAL on the Windows-mounted checkpoint volume. The launcher now uses SQLite to fold retained WAL data before starting a stopped Windows authority and selects a rollback journal for new Windows authorities. A regression fixture preserved a committed update after abrupt process death. In the original stopped job, the recovery command preserved update 1 and SQLite reported an intact database. See [SQLite’s WAL and shared-memory requirements](https://sqlite.org/wal.html).

New notebook coordinator names include a per-job identifier. The launcher verifies the existing container's backing checkpoint mount before starting it. This prevents isolated app state directories using the same notebook submission from reopening the wrong coordinator.

## Final installed Windows run

The 0.5.0 build submitted a Qwen notebook job, cancelled another waiting job, and committed the first eight-example update. The drill killed both the desktop controller and its actual Docker authority. The database contained exactly one commit at the kill boundary. After restart the original job ID and checkpoint produced the second eight-example update and exported the adapter. The injection used to hold the first completed-update window was deliberate. The 173.62-second trial is a recovery result and has no benchmark value.

Independent replay matched the final Qwen adapter and optimizer state bit for bit from two host receipts, covering 120 and 126 valid targets. A fresh pinned process reproduced the 5.7700624 training-row reload loss. The installed SmolLM2 JSONL run chose BF16 and microbatch 4, committed 84 valid targets, and completed in 59.67 seconds including construction and reload. Its adapter and optimizer also replayed bit for bit from the accepted receipt. Fresh-process held-out loss matched within the verification tolerance.

The live and completed charts rendered at 1440×1000 and 1024×768. JSON and CSV contained two committed update points, and the job remained visible in the desktop history. The final worker log showed one host receipt per commit. No stale experimental or paired endpoint was bundled in the installers. The historical source scanner flagged a synthetic pairing-test hostname. The pairing test file is outside the package file list.

The release bundle's actual example script trained SmolLM2 using its bundled JSONL and installed app. The run took 64.59 seconds including a fresh-process adapter reload, with held-out loss 5.1962700.

## Assignment targets

| Target | Status | Evidence |
| --- | --- | --- |
| Exact example coverage and one optimizer update per version | Achieved in the tested scopes | SQLite commits, independently replayed gradients and optimizer states, and deterministic multi-worker fixtures. |
| Reject stale, conflicting and invalid receipts | Achieved in fixtures | Duplicate replay is idempotent. The coordinator rejects conflicting and obsolete receipts. |
| Worker disconnect and recovery | Achieved in fixture and historical shared-GPU VM scopes | Final physical-machine failure and re-entry drill remains pending. |
| At least 1.10× median whole-job speedup, warm batch 1,024 | Historical pass. Candidate untested. | The course submission measured 1.134× median for the matched fixed split using an RTX 5060 Ti and Colab T4. |
| Automatic scheduling on fresh batch 2,048 with bundles | Untested for the candidate | Historical bundled fixed allocation took 327.29 s versus 417.63 s local once. The separate warm automatic result was 1.078× median. |
| Bounded queue and p95 start within one hour | Bound achieved. Waiting-time target untested. | One operation and up to eight waiting notebook jobs. No demand-window p95 was measured. |
| At least 95% authenticated health minutes | Authentication exercised. Availability untested. | Authorized loopback queries succeeded and an unauthenticated request was rejected. No representative scheduled observation window ran. |
| Resource consumption | Partially achieved | Committed targets, measured compute, successful inputs, gradient payloads, and receipt-backed retry data are reported. Unsubmitted work, some control traffic and full device busy time are unavailable. |
| Encrypted off-host restore in 30 minutes | Partially achieved | Local encrypted restoration and authentication checked. Separate host and off-host storage still needed. |
| Revocation and data protection | Achieved in fixture scope | Revoked credentials are rejected in the loopback protocol tests. Pairing and workload transfers use authenticated, private routes. Paired workers can read the model and the tokenized examples assigned to them. |

The validation files and package build outputs live under `dist/final-validation/` and `dist/integrated-release/`. The branch retains the historical course measurements. No new WAN speedup or production availability claim follows from these tests.


## Reproduce validation

From the integration worktree, run the local launcher checks and then the isolated CPU fixtures. The worker image identifier is the manifest digest used by the installers.

```powershell
Get-ChildItem installer/check_*.py | ForEach-Object { python -X utf8 $_.FullName }
node --check installer/app.js
$src = (Get-Location).Path
$image = 'sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa'
foreach ($check in 'check_elastic.py','check_execution.py','verify_worker_polling.py') {
    docker run --rm --pull never --network none --mount "type=bind,source=$src,target=/feature,readonly" $image python "/feature/$check"
}
python replay_elastic.py
python replay_execution.py
python installer/build.py --out dist/rebuilt --base-archive PATH_TO_PINNED_WORKER_ARCHIVE
```

For the local encrypted snapshot drill, run `python verify_checkpoint_backup.py PATH_TO_CHECKPOINT NEW_EMPTY_DESTINATION` using a Python environment with Cryptography. The script uses a disposable key and is a verification fixture, not a persistent backup workflow.

On this workstation the Windows install and GPU integration harnesses are under `dist/final-validation/`. Run `check_windows_install.ps1` from the worktree. Then invoke `python -X utf8 dist/final-validation/check_coordinator_restart.py PATH_TO_MATCHING_CHROMEDRIVER`. For the second architecture use the notebook environment to run `dist/final-validation/check_integration_smollm.py dist/integrated-release auto`. The harnesses use isolated state and the retained local reference assets.
