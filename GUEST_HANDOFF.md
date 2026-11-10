# Guest handoff (proposed; not executed on a second computer)

The owner is arranging a guest. WAN and two-GPU performance remain pending. No invite secret or private endpoint belongs in the evidence packet.

## Owner prerequisites

Use a trusted **linux/amd64 NVIDIA GPU** computer with a driver compatible with CUDA 12.8, enough free VRAM for a full FP32 Qwen2.5-0.5B model plus microbatch 1, Python 3.10+, Docker, and NVIDIA container support. Windows needs Docker Desktop's Linux/WSL2 GPU backend; Linux needs the NVIDIA Container Toolkit. The actual image's CUDA smoke test is the acceptance check. Reserve at least 20 GB free for the image, compressed archive, model and working files; the exact artifact sizes are in `evidence/image.json` and `evidence/manifest.json`.

On both computers install Tailscale from the official installer. On Windows an owner can run:

```powershell
winget install --exact --id Tailscale.Tailscale
& 'C:\Program Files\Tailscale\tailscale.exe' up
```

Owner login is required. On the host enable HTTPS certificates for the tailnet, share only the coordinator device with the trusted guest, and restrict the guest's access to the host's TCP 443 service with tailnet policy. Start the CPU service published to `127.0.0.1:8765`, then on the host:

```powershell
& 'C:\Program Files\Tailscale\tailscale.exe' serve --bg --https=443 http://127.0.0.1:8765
```

Use **Serve**, the private tailnet HTTPS service. Copy the resulting HTTPS URL privately. Do not enable Funnel. The guest container must reach this HTTPS URL too; host-shell reachability alone is insufficient. If the Docker bridge cannot resolve/reach the private name, fix Docker/WSL's Tailscale route and DNS before joining. Do not fall back to a public endpoint.

## Files to give the guest

Send only `launcher.py`, `guest_inventory.py`, and their SHA-256 values from `evidence/source-hashes.json`, plus the private HTTPS URL and a guest-role token through your trusted private channel. The image, model and assigned training shard come from the authenticated host service. Do not send the host token, `secrets.json`, validation data, source parquet files, or the host shard. The bearer token is job-scoped and guest-role scoped. Rotate it by generating a new job when access should end.

From the folder containing those two scripts (Windows PowerShell shown; the Python commands work on Linux too):

```powershell
python guest_inventory.py
New-Item -ItemType Directory -Force private | Out-Null
python -c "from pathlib import Path; import getpass; Path('private/guest.token').write_text(getpass.getpass('Paste guest job token: ').strip())"
python launcher.py join --url https://HOST-PRIVATE-NAME --token-file private/guest.token --cache C:\se315-guest-cache --role guest --log guest-join-cold.json
```

On Linux use a cache such as `$PWD/guest-cache` instead of `C:\se315-guest-cache`. Keep token files private to the current user. The URL is a placeholder to replace privately. The token is prompted without echo and is never placed in process arguments.

Expected behavior: missing content downloads to temporary files; hashes and sizes are verified before atomic cache insertion; the full Docker image ID and linux/amd64 platform are checked; a real CUDA forward/backward at FP32, microbatch 1 passes; the worker then submits gradient sums and valid shifted target counts. Only the coordinator increments committed steps. A waiting message/idle worker while its peer is absent is normal.

For a warm rejoin run the exact same command with `--log guest-join-warm.json`. The job must be extended/resumed on the host before timing another commit. Unchanged image, base model, tokenizer and dataset **content bytes must all be zero**. Hash checking and HTTP manifest/control bytes still occur. A fresh worker fetches the current adapter and returns new gradients.

## Measurements and returned evidence

1. Record prerequisite installation minutes and owner hands-on minutes separately from the invite-to-first-commit interval. Start the invite clock after prerequisites, before pasting the private URL/token. Count every manual intervention.
2. Run `tailscale ping` against the host privately. Return only direct or DERP/relayed, latency summary, and whether these are genuinely different internet networks; redact IPs, device names and tailnet names. Record connection changes during the run. Application download timings alone are not a two-direction bandwidth measurement; the planning agent must arrange a bounded bidirectional transfer probe before P3 is complete.
3. Return `guest-inventory.json` (review WSL distribution names), `guest-join-cold.json`, `guest-join-warm.json`, and `worker.jsonl` from the guest cache. These files omit credentials and private endpoints. The host keeps the authoritative manifest and per-step commit records.
4. Drop/stop the guest container during a step, reconnect using the same command/cache, and retain the host's before/after committed step IDs and final parameter comparison. Never infer WAN recovery from the local fault suite.
5. After P3, run host-alone, guest-alone and distributed with the same initialization, FP32, batch IDs, optimizer, target budget and validation split. Each of three matched blocks needs five warm-up and thirty measured updates per mode, varying mode order. Host-only results from this packet are a baseline, not a matched comparison with an unknown guest.

Official references: [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve), [Serve CLI](https://tailscale.com/docs/reference/tailscale-cli/serve), [PyTorch CUDA 12.8 wheels](https://pytorch.org/get-started/previous-versions/), [Qwen model](https://huggingface.co/Qwen/Qwen2.5-0.5B), [WikiText](https://huggingface.co/datasets/Salesforce/wikitext).
