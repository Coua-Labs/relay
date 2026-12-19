# Operate the Relay pilot

## Back up and recover a retained job

Use regular Python 3.11 or newer with `cryptography` for the backup utility in the installed application folder. The embedded Windows Python runs the launcher and has no backup dependency. Use a private Windows profile directory or a Unix directory accessible only to the operator for the key. The commands below assume those two directories already exist.

```sh
python -m pip install cryptography
python checkpoint_backup.py key --key /private/operator/relay.key
python checkpoint_backup.py create /path/to/project-jobs/p3-JOB /backups/JOB-DATE.relay --key /private/operator/relay.key
python checkpoint_backup.py restore /backups/JOB-DATE.relay /recovery/new-state --key /private/operator/relay.key --host-assets /path/to/verified-assets --port 8871
```

Keep the recovery key in a separate protected store. Keep versioned encrypted backups before upgrades and at least daily when jobs run. Publish the encrypted file to your approved off-host backup store after creating it on an NTFS or Linux filesystem that supports hard links. After retrieval, verify the transfer hash and run the restore command. The utility authenticates the archive, checks SQLite integrity and committed update continuity, and publishes the new state folder only after those checks pass.

For a retained local notebook job, use the matching Relay release and start `python gui.py --state-dir /recovery/new-state`. Select **Resume**. Compare the first new committed update and independently reload the final artifact before returning the job to use. The snapshot contains the database, pinned job metadata and the saved submission inputs. It excludes launcher credentials and installed worker images. Restore model dependencies and approved workload factories with matching hashes where applicable. The utility creates new worker tokens. A shared job may still need its original private route, freshly enrolled guests and compatible hardware before it can progress.

The 30-minute gate is measured from coordinator failure to the first successful restored update. A separate storage drill retrieves a synthetic encrypted backup from Google Drive and restores it to a clean profile on the same workstation.

## Observe authenticated service availability

Start the app in the profile you intend to measure. On that same machine, schedule the observer during an agreed pilot window. It reads the protected local discovery file and authenticates every request against the loopback controller. A missing service or failed authentication counts as a failed probe. A monitor that wakes after the slot closes records a missed observation. The summary counts missed slots in the availability denominator and reports them separately.

```sh
python health_monitor.py --state-dir /path/to/app-state --output pilot-window-01.jsonl --minutes 30
```

One observation represents one scheduled minute at the default frequency. Report the percentage, sampled downtime and elapsed probe intervals until service returns. The calculation does not measure second-by-second downtime, remote reachability, or GPU readiness.

## Queue and resource reports

```sh
python reporting.py /path/to/app-state
```

The queue report includes each submission, first start, completion, cancellation or failure, and the queue depth prior to admission. Wait percentiles include jobs that started, using nearest-rank for p95. Throughput covers elapsed time from the first submission to the last recorded terminal status or current observation, whichever applies. Launcher-slot utilization includes setup and job recovery and is separate from GPU utilization.

Download the per-job JSON report to see successful compute, calibration, input bytes, gradient traffic, observed peer wait, and abandoned receipt costs. Worker wall time in a local record covers the worker attempt, including setup and waiting. An open attempt has no measured final duration. Model and runtime transfer counts are bytes written by the coordinator and may include retransfers. Recovery event-to-commit measures elapsed time until progress, including replay. The job report keeps missing measurements empty. Timings can overlap and cannot be summed into a device-hours or financial claim.

## Assignment 2 acceptance scope

| Gate | Pilot evidence and remaining scope |
| --- | --- |
| 30-minute recovery drill | Time from coordinator stop to a newly committed update on the restored profile. Compare the final weights against the original job. |
| Daily off-host backup | The private cloud round trip verifies transfer and restoration. A daily schedule and retention policy depend on the operator and storage destination. |
| 95% of scheduled minutes | Use the fixed health window. Report local or remote observation scope and every failed or missed slot. |
| 60-minute queue p95 | Use submission-to-first-start wait under the recorded demand. The burst test includes setup, cancellation and an induced restart. |
| Usage and cost | Attribute committed and abandoned receipts where measured. Keep accelerator utilization and provider charges separate from worker wall time. |
| Access control | Desktop monitoring requires the ephemeral app key. Coordinator operations continue to use per-role tokens and the existing private pairing route. Retest an off-host profile with fresh credentials before opening admission. |

The [operations evidence](../verification/operations.json) gives the measurements. The [performance report](history/PERFORMANCE.md) records matched scheduling trials, negative results and the single-device limits.
