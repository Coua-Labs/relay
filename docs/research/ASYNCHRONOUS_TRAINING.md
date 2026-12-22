# Can fast workers keep training during a global update?

**Research proposal.** Relay currently computes gradients on full replicas and commits a single optimizer state on the CPU coordinator. See [architecture](../ARCHITECTURE.md). The goal is to reduce idle GPU time at a fixed quality target. Traffic reduction is a secondary metric.

## Separate the causes of waiting

A fast worker can wait for an unfinished slice, a transfer, a coordinator update or a durable acknowledgement. Capture each interval separately. First test smaller disjoint assignments, earlier input staging and overlap of independent work. Synchronous training can prefetch the next batch while committing. Its next forward pass still depends on the new weights.

## Candidate algorithms

1. **Periodic local updates.** Start round r from parameters w. Each worker i performs K steps and sends one delta d_i = w_i - w. With equal local step counts, test w_next = w + sum(a_i * d_i), where a_i is the fraction of valid work for the round. Use the workload contract for sample or token counts. Compare against fixed-weight gradient accumulation, which takes only one optimizer step over the accumulated gradients.
2. **Two optimizers.** Test local AdamW with a separate outer momentum optimizer. Feed the outer optimizer a pseudo-gradient with sign w - w_i. Set explicit learning rates and persist both moment histories. Compare retaining and resetting local moments at round boundaries in separate runs.
3. **Bounded asynchronous updates.** Tag every contribution with its base version. Limit outstanding work per worker, queue depth and maximum version lag. At the limit, pause or refresh the worker. On refresh, retire the old branch and explicitly reassign unaccepted inputs. Never silently apply an outdated delta to the latest weights.

A weighted sum over N workers and P trainable parameters takes O(NP) arithmetic. It cannot generally recover synchronous training after multiple local steps. Subsequent gradients were evaluated at different weights. Logging those weights alone cannot produce the missing gradients. Unequal local step counts can also overweight fast workers. Start with equal K, then evaluate normalized updates for heterogeneous workers.

For LoRA, record the adapter parameterization. Averaging two pairs of factors generally differs from averaging the two products. Check the effective weight change and held-out loss. Budget local optimizer memory before admitting any replica.

## Research basis

- [Local SGD](https://arxiv.org/abs/1805.09767) motivates varying synchronization intervals. Its convergence assumptions do not establish equivalence for Relay workloads.
- [DiLoCo](https://arxiv.org/abs/2311.08105) separates inner and outer optimization. [Streaming DiLoCo](https://arxiv.org/abs/2501.18512) explores overlapping synchronization with training.
- [FedNova](https://arxiv.org/abs/2007.07481) analyzes heterogeneous local step counts. [Asynchronous Federated Optimization](https://arxiv.org/abs/1903.03934) motivates measuring delay explicitly.

Use a separate protocol version and opt-in job type. See [recovery rules](ADAPTIVE_CHECKPOINTING.md) and the [experiment plan](EXPERIMENT_PLAN.md).
