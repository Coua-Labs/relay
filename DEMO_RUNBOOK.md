# Five-minute SE-315 demonstration

## Before the demo

Install the same 0.5.0 package on both machines, preload the model and worker assets, and verify the private route. Record distinct physical GPU UUIDs locally. Keep UUIDs and invites out of the slides. Run one spare job through adapter reload. Use a workload long enough to observe one local update, admission, departure and re-entry. Start the demonstration workload early if setup or training would exceed the stage window.

Use **Shared session** for the live handoff when a new device has no compatible timing history. Use a separate prepared Automatic session or recorded decision to show that the planner can keep a job local. Automatic admission needs measurements and may leave a cold guest in standby.

| Time | Show |
| --- | --- |
| 0:00–0:50 | Submit from the notebook or show the submission cell from the prepared run. Open the live job and show one host GPU with its current update and batch. |
| 0:50–1:35 | Pair the second machine over the private route. Explain the recorded selection decision. Once the guest contributes, point out its allocated examples and measured throughput. |
| 1:35–3:30 | Disconnect or pause the guest during an unfinished update. Show the recovery event and the durable checkpoint. Rejoin and show a later accepted guest contribution when it arrives. |
| 3:30–4:40 | Use the precompleted run if needed. Open the adapter, show the fresh-process reload result, and download the JSON or CSV job report. |
| 4:40–5:00 | State the lab limits. Each GPU runs its own model replica. The evidence demonstrates pooling and recovery. Quote historical speedups only with their profile and hardware. |

## Recorded fallback

Use the included `demo-evidence` directory when a second physical GPU or the private route is unavailable. The current Qwen screenshots show live metrics and completion on one RTX 5060 Ti. The recorded controller and coordinator restart occurred after commit 1. The final checkpoint contains two eight-example updates.

The shared-session screenshots are historical Feature 8 evidence from two virtual machines on the same physical RTX 5060 Ti. Show shared allocation first, then membership history, then the completed export. The VM drill recorded a 119.91-second pause-to-next-commit interval. Use the recording if the live guest recovery will run beyond the stage window. The fallback does not establish independent GPU scaling.

Use [Final verification](FINAL_VERIFICATION.md) for the assignment status and [Product completion](PRODUCT_COMPLETION.md) for the performance trial details.
