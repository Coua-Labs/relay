# SE-315 Feature 4 verification

Both installers were built from `0ed9046654d982c3c5730a10e7c2a0cf2cc8853f` on `feature/one-code-pairing`. The branch starts at the Feature 3.1 handoff `d75ae624f2ae09e1bf614dbadfdf0262076094ac`. The previous installers and existing job checkpoints were preserved.

## Private release

| Installer | Bytes | SHA-256 |
| --- | ---: | --- |
| `SE315-Setup.exe` | 11,042,304 | `d621a54d72fa75ac66c36e17d2f56976c75917d654819f064f48d3de0ef7545c` |
| `SE315-Ubuntu-x64.run` | 83,924 | `df207a3ad09ec5aa35908c97037e3ea7462a044e97576670e33deaf3946b4dbe` |

Drive reported matching SHA-256 values and owner-only permissions for both installers. [Restricted Drive release](https://drive.google.com/drive/folders/1qi2b0i_X7bSF8dyrT8w1u95ctovtklKf)

The shared worker retains the Feature 3.1 `linux/amd64` image `sha256:9cfa492a70ab7dfdae168bbedbf177fc2523920291ef5ab1fff064bb608624fa`. New jobs with pairing use a job-pinned coordinator module and enrollment module. Legacy jobs retain their original coordinator and invite format. Live user checkpoints were left alone during testing.

## Windows installed shortcut

The Start menu shortcut targeted a byte-identical copy of the release executable. The installed app used isolated smoke-test state. On the RTX 5060 Ti it finished a batch-8 Qwen LoRA solo run with prefetch in 68.33 seconds from Start to Completed. SQLite recorded steps 0 and 1 with one host receipt each. The idle lab VMs were shut down for the smoke check and restarted afterward. [Windows result](../../installer/evidence/feature4/windows-result.json) · [Screenshot](../../installer/evidence/feature4/windows-solo.png)

The Windows host had private Tailscale HTTPS Serve on TCP 443 with public Funnel disabled. Its existing SE-315 route was saved in the local app profile. An independent Windows guest and first-time device-share acceptance still require a friend test.

## Installed two-VM pairing

Both prepared Ubuntu VMs downloaded the matching installer through private HTTPS, verified its SHA-256 and ran the installed Applications command with fresh application state. The lab had already configured its SSH tunnels and private certificate. The host app used a provisioned route profile. The test selected the prepared host asset directory and guest model cache. Both VMs shared one physical RTX 5060 Ti and GPU startup was staggered.

| Check | Observed result |
| --- | --- |
| Link controls | The installed host copied one pairing item. An expired link and a revoked link each returned HTTP 410. Preview of a replacement left it unused. |
| Interrupted enrollment | The relay dropped the response after redemption committed. Rejoin recovered the original slot. A second device was rejected with HTTP 409. |
| Saved enrollment | The guest stopped after commit 1. The installed app controller restarted, reopened the saved enrollment, and continued the same job without another paste. |
| Training | Automatic allocation, verified bundles and prefetch. SQLite contains four commits and eight receipts, with one host and one guest receipt per update. The host recorded one worker attempt and the guest recorded two, starting at commits 0 and 1. |

The committed splits were 4 + 4, 4 + 4, 4 + 4 and 5 + 3. The guest made one bundle request for each of the first two updates and reused its cache for the final two. After a Windows restart stopped the test harness, the completed checkpoint and the guest's retained enrollment were still present. A read-only replay in the worker image reproduced the adapters and AdamW state bit for bit. [Replay evidence](../../installer/evidence/feature4/vm-checkpoint-replay.json)

From the open app home screen, the happy path took three host clicks (**Host a shared session**, **Start shared session**, **Copy pairing link**) and two guest clicks (**Lend my GPU**, **Join**), plus one paste. This count starts with the asset folder and network route configured. The operator sent one item, typed zero network addresses and ran zero terminal commands during pairing. The harness prepared the tunnel and asset paths outside these counts. Fresh standalone Ubuntu installation still uses the package setup command. The lab required no Tailscale sign-in or device share.

[Host pairing](../../installer/evidence/feature4/host-pairing.png) · [Guest preview](../../installer/evidence/feature4/guest-preview.png) · [Successful enrollment](../../installer/evidence/feature4/guest-enrolled.png) · [Durable attempts and receipt audit](../../installer/evidence/feature4/vm-attempts.json)

## Automated checks

`python installer/check_pairing.py` tested preview without redemption, expiry, revocation, device-specific recovery across reopening the database, a conflicting device, and validation that the pairing item carries no worker token.

`python installer/check_gui.py` verified that an existing shared GUI checkpoint remained resumable after a failed setup. `node --check installer/app.js` and `git diff --check` passed.

Start with [one-code pairing](PAIRING.md) for the operator flow and prerequisites.
