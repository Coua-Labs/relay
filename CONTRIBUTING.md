# Contributing to Relay

Thank you for your interest in contributing to **Relay**!

## Getting Started

1. Fork the repository and create a feature branch from `main`:
   ```bash
   git checkout -b feat/your-change
   ```
2. Review [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) to understand the coordinator-worker runtime, installer layout, and verification workflow.
3. Set up a local Python 3.11+ environment with the locked dependencies (`requirements.lock`) and Docker with NVIDIA Container Toolkit if working on GPU execution.

## Development Guidelines

- **Keep changes focused:** Prefer small, testable pull requests with clear scope.
- **Preserve runtime integrity:** Do not weaken worker digest verification, path/symlink protections, or custom workload approval checks.
- **Do not commit large artifacts or secrets:** Never commit runtime tarballs (`.tar.gz`), model weights, checkpoints, pairing links, private keys, or personal logs.
- **Cross-platform consistency:** Worker scripts and packaged payloads must produce identical canonical digests across Windows (CRLF) and Linux (LF) checkouts.

## Running Tests

Run the installer and core regression suites before opening a pull request:

```bash
python installer/check_cli.py
python installer/check_gui.py
python installer/check_assets.py
python installer/check_pairing.py
python installer/check_project.py
python installer/check_release_fixes.py
python installer/check_reporting.py
python installer/check_storage.py
```

Additional end-to-end and distributed verification scripts live under `tests/` and `verify_*.py`.

## Pull Request Process

1. Ensure all relevant checks pass locally.
2. Update documentation (`README.md`, `docs/`) if user-facing CLI, SDK, or architecture behavior changes.
3. Open a pull request against `main` using the repository PR template.

## License

By contributing to Relay, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
