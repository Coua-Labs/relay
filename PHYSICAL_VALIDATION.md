# Physical-machine drill for SE-315 0.6.0rc1

Use the 0.6.0rc1 candidate and trusted data. Use the same application version and worker digest on both machines. Measure onboarding before preloading if cold installation is in scope. Record the network type and whether the private route is direct or relayed. Keep pairing items, private endpoints, device UUIDs and discovery files private.

## Prepare both machines

1. From the release directory, run `python verify_baseline_release.py .`. Install the platform on the host and guest. Start Docker and run **First-run checks and storage**.
2. Use a supported NVIDIA driver. Budget 20 GiB of free host disk space and 14 GiB in the Docker engine filesystem for the cold import, plus room for the model and job. Keep one GPU visible for the trial, or record the exact selected index.
3. On each machine, run `python verify_physical.py device INSTALLED_RELEASE_DIRECTORY --index 0`. Save the output as `host.json` and `guest.json`. These records include the app version, worker digest, driver, VRAM and a hash of the physical GPU UUID.
4. The host sets a private HTTPS route in the app using the existing trusted lab or device-sharing configuration. Test it from the guest and its Docker runtime. On Windows, make sure Docker is using Linux containers. On Ubuntu, make sure the app's CUDA container preflight passes. The guest owner must consent to lending and have permission to receive the pinned model and the assigned example tokens.
5. Submit the pinned Qwen notebook workload with Standard FP32, six updates, batch eight and at least 50 input rows, including two held-out rows. Use **Shared session** during the cold drill so the operator can admit the guest manually. Exercise Automatic separately once compatible measurements exist.

## Operate and sample

Run `python verify_physical.py capture HOST_APP_STATE events.jsonl EVENT` on the host at each milestone. Use a fresh events file. The recorder reads the authenticated local status and captures the coordinator's start timestamp. The recording excludes app keys and invites.

| Event | When to capture |
| --- | --- |
| `host-ready` | The coordinator is listening and the host appears in the planning group. |
| `local-commit` | Start with the host, then wait for a local commit. |
| `guest-enrolled` | The invited owner verifies the link, selects **Lend when free**, passes preflight and appears on the host. |
| `shared-commit` | Permit the guest and wait until both roles have accepted receipts for the same update. |
| `guest-interrupted` | Interrupt the guest while another shared update is in progress. Record the last durable update number. |
| `recovered-local` | Wait for the next recovered commit with only the host in its accepted plan. |
| `guest-rejoined` | Restore the guest's connection and rejoin the original job. Capture this before a later shared commit. |
| `coordinator-restarted` | Restart the actual authority and check that it reopens the same job and last committed version. Use the documented **Resume** path if the application needs a restart. |
| `complete` | Wait for completion and export. |

Record setup start and finish, route type, actual operator intervention, and network conditions in the run notes. Pair, interrupt and restart only the machines and job designated for the drill.

## Verify the result

After completion, use the job containing `state.sqlite`, the staged submission containing `initial.safetensors` and `data`, and the original pinned Qwen model directory containing `config.json` and the model weights. Run the bundled replay script in the exact worker image identified in `runtime/worker-release.json`. Replace the paths and image below. Save the JSON as `replay.json`.

```sh
docker run --rm --pull never --network none --env PYTHONPATH=/app --mount "type=bind,source=RELEASE_DIRECTORY/audit_elastic.py,target=/audit_elastic.py,readonly" --mount "type=bind,source=CHECKPOINT_DIRECTORY,target=/job,readonly" --mount "type=bind,source=SUBMISSION_DIRECTORY,target=/submission,readonly" --mount "type=bind,source=QWEN_MODEL_DIRECTORY,target=/submission/model,readonly" WORKER_IMAGE_ID python /audit_elastic.py /job /submission
```

In a fresh Python process, set `SE315_BASE_MODEL` to the matching local Qwen directory and run `python installer/examples/load_adapter.py ADAPTER_DIRECTORY`. Save the JSON as `reload.json`, then run:

```sh
python verify_physical.py audit CHECKPOINT_DIRECTORY independent --host host.json --guest guest.json --events events.jsonl --replay replay.json --reload reload.json
```

This check compares the version and image, matches the two device identities reported by the coordinator, validates the exact planned coverage and receipt version on each update, checks for contribution before and after interruption, checks a host-only commit, and confirms the coordinator's start time changed. Keep the timing report for measured transfers and compute. The `shared-gpu` audit is for runs with multiple logical roles on one physical GPU. Do not use it to infer WAN performance or scaling.

If only one physical GPU is available, use the [recorded fallback](DEMO_RUNBOOK.md#recorded-fallback) and keep the independent-machine result pending.
