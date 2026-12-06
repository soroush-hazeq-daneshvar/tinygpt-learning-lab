# Session 12 — Distributed Training (DDP Concepts)

**Level:** Advanced  
**Goal:** Understand **Distributed Data Parallel (DDP)** — how multi-GPU LLM training synchronizes gradients.

## Theory

### Data parallel in one picture

```
GPU0: batch_0 → loss_0 → grad_0 ─┐
GPU1: batch_1 → loss_1 → grad_1 ─┼→ all-reduce (average grads) → each GPU steps
GPU2: batch_2 → loss_2 → grad_2 ─┘
```

Every rank holds a **full copy** of the model. After `backward()`, DDP averages gradients so copies stay in sync.

### Key APIs

```python
torch.distributed.init_process_group(backend="nccl")  # nvidia
model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
sampler = DistributedSampler(dataset)  # shard data across ranks
```

Launch:

```bash
torchrun --standalone --nproc_per_node=2 sessions/12_distributed_training/ddp_train.py
```

### Other strategies (awareness)

| Strategy | Idea |
|----------|------|
| DDP | Full model per GPU, shard data |
| FSDP | Shard parameters / grads / optimizer state |
| Pipeline parallel | Shard layers across GPUs |
| Tensor parallel | Shard individual matrices |

This session focuses on **DDP concepts** with a CPU-friendly simulation when multi-GPU is unavailable.

## How to use

```bash
# Concept demo (always works on 1 process)
python sessions/12_distributed_training/main.py

# Real multi-process DDP (2 processes, Gloo CPU or NCCL GPU)
torchrun --standalone --nproc_per_node=2 sessions/12_distributed_training/ddp_train.py
```

The real demo uses a `finally` block to destroy its process group after failures and
reports a loss aggregated across all ranks. It is intentionally a small DDP example,
not a fault-tolerant distributed training system.

## Exercises

1. Explain why each rank needs a different `DistributedSampler` seed/epoch.
2. What goes wrong if only rank 0 steps the optimizer?
3. Read the all-reduce simulation output and relate it to real DDP.

## Next

→ [Session 13 — Evaluation Metrics](../13_evaluation_metrics/)
