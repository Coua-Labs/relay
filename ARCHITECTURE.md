# SE-315 architecture

```mermaid
flowchart LR
    Notebook["Notebook or Python project"] --> Desktop["Authenticated local controller"]
    Browser["Desktop browser"] --> Desktop
    Desktop --> Queue["Local FIFO and job history"]
    Desktop --> Authority["Host coordinator"]
    Authority --> SQLite["SQLite checkpoints and receipts"]
    Host["Host GPU worker"] <--> Authority
    Guest["Guest GPU worker"] <-->|Private HTTPS| Authority
    Authority --> Adapter["PEFT adapter and reports"]
```

The local controller persists the notebook FIFO and job history. It admits one operation at a time and holds up to eight waiting notebook submissions. The coordinator stores optimizer state, accepted training receipts and committed updates in SQLite.

Workers pull plans that identify a weight version and specific examples. Each worker has its own replica of the frozen model and computes LoRA gradient sums and the count of valid next-token targets. The coordinator divides the combined gradient sums by the combined target count and commits one AdamW update. A matching retry is idempotent. Stale versions and conflicting receipts are rejected.

The scheduler estimates the remaining job time using available devices, measured throughput, setup, transfers, and cache state. It may choose one GPU. Workers with compatible cached assets reuse them. The elastic coordinator tracks readiness, leases and enrollment changes. If a lender disappears before a step commits, it can replace the plan and replay the same global batch from the last committed weights. The coordinator stays on the host.

Pairing uses private HTTPS and per-job credentials. Lenders receive the frozen model and their authorized tokenized examples. This is a trusted-worker deployment. Each participating GPU must fit a replica in its own VRAM.

The desktop reads committed SQLite records for loss, progress and receipt-backed resource metrics. JSON reports include the recorded decision and recovery data where available. During export, the app evaluates the optional held-out rows and writes a standard PEFT adapter. The notebook can load it in a separate Python process with the pinned base.
