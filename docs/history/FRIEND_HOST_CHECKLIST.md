# Optional independent Windows guest test

## Before inviting the friend

1. Keep the verified Windows RTX worker image and export recorded in `evidence/adaptive/image.json`, plus the pinned files under `artifacts/qwen`. The course ZIP intentionally omits these training artifacts. The original worker image remains the Windows compatibility release. It uses individually authorized example objects. The later Colab bundle and batch-2,048 runner remain separate experiment paths.
2. Start Docker Desktop with Linux containers and its WSL2 engine, then check `docker info` and `nvidia-smi`. Keep the PC awake. Sign in to Tailscale locally if its tray app asks. Use private Serve on TCP 443 and share only this host device with the friend's trusted account. The friend accepts the share from another connection. Keep Funnel disabled.
3. Check the friend's available disk space and drivers against [their checklist](../../FRIEND_README.md). Only share the small launcher ZIP, the Tailscale device-share link and the private guest invite. Optionally move the verified `artifacts/adaptive-final-preload` folder by USB or LAN. The folder contains the image and model assets, with training and validation kept on the host.

## When the friend is ready

From the `pilot` directory, run this once. It creates or resumes the bounded six-update, batch-8, equal 4+4 job, verifies private HTTPS, writes the invites, repacks the Windows launcher, and runs the RTX worker. Reissuing it after an interruption resumes the same job and tokens. Use `-Name friend-repeat` once the prior job is complete and a new run is wanted.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\Start-FriendTest.ps1
```

Send `dist/relay-friend.zip` and `private/p3/friend-final-guest.invite` when the command prints their paths. Ask the friend to click **Join.cmd**, paste the complete invite, and tell you when **Ready** appears. In a second terminal, check `python p3_host.py status --name friend-final`. Check that the two GPU identities differ and that one commit advances each adapter version. Capture route, cache condition, per-class bytes and invite-to-Ready time if needed. Preserve the same invite and caches for a controlled reconnect.

To stop, have the friend click **Stop.cmd**. For the host use Ctrl+C in the worker terminal, then `python p3_host.py stop --name friend-final`. Restarting the coordinator preserves committed state.

## Verification boundary

The unchanged `Join-Relay.ps1` in the four-file Windows launcher passed prior one-host, two-container training and was rechecked on the RTX 5060 Ti with the existing prepared coordinator, verified image, and a CUDA forward/backward. The recheck stopped at **Ready**. The launcher hash and image ID are in [final verification](../../submission/evidence/friend-launcher.json). The new convenience wrapper is an operator handoff command. The independent laptop, device-share acceptance, its cold downloads, and its WAN training are pending.
