# SE-315 CLI Quickstart

The thin `se315` CLI reuses the authenticated local SE-315 controller (`gui.py --serve`), state directory, and `gpu_pool` SDK. It opens no extra ports and performs no direct SQLite writes.

## Installed Commands

- **Windows (installed via `SE315-Setup.exe`):**
  - `%LOCALAPPDATA%\SE315\bin\se315.cmd <command>` (or `SE315-Setup.exe <command>`)
  - Open UI directly: Start Menu → **SE-315**, `SE315-Setup.exe`, or `se315 ui`
- **Ubuntu (installed via `SE315-Ubuntu-x64.run`):**
  - `~/.local/bin/se315 <command>`
  - Open UI directly: `~/.local/bin/se315` or `~/.local/bin/se315 ui`
- **Python fallback (with `gpu_pool-0.6.1-py3-none-any.whl` installed):**
  - `se315 <command>` or `python -m se315_cli <command>`

## Core Commands

```sh
se315 --version
se315 doctor
se315 ui                        # Start controller and open web UI (use --no-browser for headless)
se315 status --json             # Redacted controller status (exit 3 if controller is offline)
se315 devices                   # Reported GPUs, status, VRAM, and committed contributions
se315 jobs list                 # Active, queued, and historical jobs
se315 jobs show JOB_ID          # Detailed report and status for one job
se315 jobs watch JOB_ID         # Poll progress until completion (Ctrl+C detaches without cancelling)
se315 jobs submit --config installer/examples/tabular_example.json
se315 jobs export JOB_ID --format json --out report.json
se315 jobs cancel JOB_ID --yes  # Explicit ID + --yes confirmation required
se315 jobs resume JOB_ID        # Resume retained interrupted job
```

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Controller API or job execution error |
| `2` | Invalid arguments, invalid declarative config, or missing `--yes` confirmation |
| `3` | Local SE-315 controller is offline (`se315 ui` to start it) |
| `130` | Detached from `se315 jobs watch` via `Ctrl+C` (job keeps running) |
