# Recovery during independent local training

**Proposed contract.** Separate the local optimizer step, global reconciliation, local snapshot and off-device replication schedules. Keep the current synchronous commit guarantees intact.

## Choose a recovery budget

Ask how much work may be lost on a process crash and on permanent loss of a machine. Measure step duration, snapshot duration, outstanding writes and time since the last verified replica. A fixed 100-step interval exposes 20 seconds at 200 ms per step and over three hours at two minutes per step. Start with elapsed-time budgets and enforce them at safe step boundaries. Flag infeasible budgets when a single step or replication exceeds the allowance.

- Capture immutable state at the boundary. Write in the background with bounded memory, verify checksums and atomically publish the manifest. Retain the previous complete generation until verification succeeds.
- Include job, branch, lease generation, base version, local step, input cursor, sample identities, model or adapter, optimizer, scheduler, precision scaler, RNG and runtime identity. Reference immutable base weights by digest.
- Replicate to authorized storage in a different failure domain. Encrypt sensitive snapshots and exclude credentials. A local copy covers process recovery only while that disk remains accessible.
- Track the age of both recovery points. Apply backpressure if the durable copy falls behind the promised budget.

## Recover exactly once

1. Restore the coordinator's last committed weights, optimizer, cursor and accepted contribution ledger together. Fence superseded worker leases.
2. Identify each contribution by logical round, branch and input range. A retry reuses its identity. Record a winning payload and its effect in one durable transition, or maintain a replayable transaction log.
3. Restore a compatible snapshot and replay only the unaccepted suffix. A cumulative delta covering an accepted prefix must never be added twice. If no valid prefix exists, replay from the last shared base with the original assignment.
4. For independent synchronous slices, a late original and replacement may race if both remain authorized and share the same starting state. A later local step depends on earlier local steps. Require matching branch lineage before substituting it.
5. Record lost work, bytes replicated, snapshot pauses and elapsed time to the first new durable commit.

Test crashes before publication, after publication but before acknowledgement, during replication and after coordinator commit. Include corrupt snapshots, permanent guest loss, duplicate messages, stale leases and coordinator restart. See the [test matrix](EXPERIMENT_PLAN.md).
