# Five-minute SE-315 demonstration

## Live path

Install 0.6.0rc1 on both machines. Preload the runtime and pinned Qwen model, test the authorized private HTTPS route, and verify distinct NVIDIA GPU UUIDs. Keep credentials off the presentation. Have one Qwen and one vision export ready before going live. The five minutes start after setup.

Set **Shared session** under **Open notebook or project**. Submit this job from a terminal with the candidate wheel installed.

```powershell
python installer/examples/train_text.py --model qwen --model-dir host-assets/qwen/model --steps 3
```

Open the shared job and send its pairing link privately to the second operator. Start with the host selected. On the other computer open **Lend my GPU**, preview the link, select **Lend when free**, and allow the ready guest in the host execution controls. Rehearse this sequence. If three updates finish before the guest can join and re-enter, use a longer demonstration dataset and enough updates for the rehearsal.

| Time | Demonstrate |
| --- | --- |
| 0:00–0:45 | Submit Qwen. Show the job ID, selected host, update counter and loss. |
| 0:45–1:45 | Enroll the guest. Show a commit with a nonzero example allocation for both roles. Point out work rate and communication time. |
| 1:45–3:10 | Pause lending during an unfinished update. Show the departure or lease event and the later commit. Resume lending if time allows. |
| 3:10–4:00 | Open the resulting adapter or the rehearsed equivalent and run the independent reload. |
| 4:00–5:00 | Submit the CNN. Show progress and run fresh-process inference on the included CNN export. Compare image accuracy with causal loss. |

```powershell
$env:SE315_BASE_MODEL = (Resolve-Path host-assets/qwen/model).Path
python installer/examples/load_adapter.py "QWEN_ADAPTER_DIRECTORY"
python installer/examples/train_workloads.py vision --dataset example-data/fashion
python installer/examples/load_torch.py demo-evidence/vision-artifact
```

If vision training is still active, run inference in a second terminal. Use the [physical validation drill](PHYSICAL_VALIDATION.md) to capture device and receipt evidence. A second visible worker counts only after its authenticated receipt contributes to a committed update.

## Recorded fallback

1. Start the local notebook or Qwen example on **This PC only**. For a time-limited rehearsal, open the included local dashboard screenshots and the [integrated workload records](verification/integrated.json).
2. Open `demo-evidence/historical-shared-gpu-vm-elastic-active.png`, then `historical-shared-gpu-vm-membership-history.png`. Say that the two VMs share one physical GPU. Show the allocation and recovery event. The candidate's separate same-GPU loopback drill recorded a 13.68-second stop-to-commit interval.
3. Run `python installer/examples/load_torch.py demo-evidence/vision-artifact` to reload the included CNN. The recorded CNN reached 39.06% accuracy on 64 test images. Compare the image count and accuracy with the causal token count and loss.

Use the fallback if the second machine or private route is unavailable or the live stage exceeds its time. The independent-machine gate remains open until two physical GPUs contribute.
