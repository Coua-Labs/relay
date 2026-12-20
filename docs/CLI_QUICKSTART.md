# Relay CLI Quickstart

The thin `relay` CLI reuses the authenticated local Relay controller (`gui.py --serve`), state directory, and `relay` SDK. It opens no extra ports and performs no direct SQLite writes.

For a fresh setup, follow the [Quick Start](../QUICKSTART.md) to install the wheel, start Relay Desktop, and select a verified GPU runtime. The v0.7.0 public release has no runtime download. If you already have the pinned archive, download [tabular_example.json](https://github.com/Coua-Labs/relay/releases/download/v0.7.0/tabular_example.json) and run the submission command from that file's directory.

## Installed Commands

- **Windows (installed via `Relay-Setup.exe`):**
  - `%LOCALAPPDATA%\Relay\bin\relay.cmd <command>` (or `Relay-Setup.exe <command>`)
  - Open UI directly: Start Menu → **Relay GPU Training**, `Relay-Setup.exe`, or `relay ui`
- **Ubuntu (installed via `Relay-Ubuntu-x64.run`):**
  - `~/.local/bin/relay-desktop <command>`
  - Open UI directly: `~/.local/bin/relay-desktop` or `~/.local/bin/relay ui`
- **Python fallback (with `relay_training-0.7.0-py3-none-any.whl` installed):**
  - `relay <command>` or `python -m relay_cli <command>`

Use the wheel command in the training environment for `jobs submit`. The Windows desktop shim uses embedded Python without PyTorch. The wheel's `ui` command opens the installed desktop. On a machine with another `relay` executable, use `python -m relay_cli` inside the dedicated environment.

## Core Commands

```sh
relay --version
relay doctor
relay ui                        # Start controller and open web UI (use --no-browser for headless)
relay status --json             # Redacted controller status (exit 3 if controller is offline)
relay devices                   # Reported GPUs, status, VRAM, and committed contributions
relay jobs list                 # Active, queued, and historical jobs
relay jobs show JOB_ID          # Detailed report and status for one job
relay jobs watch JOB_ID         # Poll progress until completion (Ctrl+C detaches without cancelling)
relay jobs submit --config tabular_example.json
relay jobs export JOB_ID --format json --out report.json
relay jobs cancel JOB_ID --yes  # Explicit ID + --yes confirmation required
relay jobs resume JOB_ID        # Resume retained interrupted job
```

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success |
| `1` | Controller API or job execution error |
| `2` | Invalid arguments, invalid declarative config, or missing `--yes` confirmation |
| `3` | Local Relay controller is offline (`relay ui` to start it) |
| `130` | Detached from `relay jobs watch` via `Ctrl+C` (job keeps running) |
