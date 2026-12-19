# Security Policy

## Supported Versions

Security fixes are maintained for the current Relay release series:

| Version | Supported |
| ------- | --------- |
| `0.7.x` | Yes |
| `< 0.7.0` | No |

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately through GitHub Private Vulnerability Reporting:

- **Report privately:** https://github.com/Coua-Labs/relay/security/advisories/new

Include as much of the following as possible:

- Affected Relay version and component (host coordinator, pairing/TLS proxy, Docker worker runtime, installer, CLI, or SDK).
- Steps to reproduce or a minimal proof of concept.
- Expected security impact and any suggested mitigation.

We aim to acknowledge reports within 72 hours and coordinate a fix before public disclosure.

## Security Model & Scope

Relay is designed for **private, trusted-peer GPU pooling** (e.g., personal workstations, university labs, and user-owned cloud burst instances):

- **Authenticated local control plane:** Local UI, CLI, and Python SDK requests require the per-profile controller token.
- **Private peer transport:** Remote workers connect over authenticated HTTPS/TLS with short-lived pairing links and pinned runtime digests.
- **Explicit code trust:** Custom PyTorch workload factories require explicit owner approval tied to exact source and runtime digests.
- **Out of scope:** Running untrusted third-party training code or exposing the coordinator directly on the public internet without private tunneling/authentication.
