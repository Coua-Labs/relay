# Five-minute Relay demonstration

## Live path

Install 0.7.0 on both machines. Preload the runtime and pinned Qwen model, test the authorized private HTTPS route, and verify distinct NVIDIA GPU UUIDs. Keep credentials off the presentation. Have one Qwen and one vision export ready before going live. The five minutes start after setup.

Set **Shared session** under **Open notebook or project**. Submit this job from a terminal with the Relay wheel installed.

```powershell
python installer/examples/train_text.py --model qwen --model-dir host-assets/qwen/model --steps 3
```

Open the shared job and send its pairing link privately to the second operator. Start with the host selected. On the other computer open **Join & lend GPU**, preview the link, select **Lend when free**, and allow the ready guest in the host execution controls. Rehearse this sequence. If three updates finish before the guest can join and re-enter, use a longer demonstration dataset and enough updates for the rehearsal.

| Time | Demonstrate |
| --- | --- |
| 0:00–0:45 | Submit Qwen. Show the job ID, selected host, update counter and loss. |
| 0:45–1:45 | Enroll the guest. Show a commit with a nonzero example allocation for both roles. Point out work rate and communication time. |
| 1:45–3:10 | Pause lending during an unfinished update. Show the departure or lease event and the later commit. Resume lending if time allows. |
| 3:10–4:00 | Open the resulting adapter or the rehearsed equivalent and run the independent reload. |
| 4:00–5:00 | Submit the CNN. Show progress and run fresh-process inference on the included CNN export. Compare image accuracy with causal loss. |

```powershell
$env:RELAY_BASE_MODEL = (Resolve-Path host-assets/qwen/model).Path
python installer/examples/load_adapter.py "QWEN_ADAPTER_DIRECTORY"
python installer/examples/train_workloads.py vision --dataset example-data/fashion
python installer/examples/load_torch.py demo-evidence/vision-artifact
```

If vision training is still active, run inference in a second terminal. Use the [physical validation drill](PHYSICAL_VALIDATION.md) to capture device and receipt evidence. A second visible worker counts only after its authenticated receipt contributes to a committed update.

## Recorded fallback

1. Open the [Relay dashboard capture](dashboard.png) and [two-machine results](history/FINAL_INDEPENDENT_GPU_VALIDATION.md). The display uses recorded CNN data. The original training ran on the 0.6.0rc2 validation build.
2. Show the nine lifecycle events in the [physical audit evidence](../evidence/final-independent-gpu/enrollment/pairing-and-milestones.json). The guest left during an update and contributed again after recovery.
3. From the release folder run `python installer/examples/load_torch.py demo-evidence/vision-artifact` to reload the included CNN. This separate example was trained for an execution check. Its accuracy is not a convergence benchmark.
