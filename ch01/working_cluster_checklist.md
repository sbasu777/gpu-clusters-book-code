# Working cluster checklist (chapter 1, section 1.4)

A cluster is *working* when all 5 of these hold under realistic load,
not under a demo. Check them in order. Each row names the command that
tests the criterion and the chapter where that command is introduced.

| # | Criterion | How to test | Where |
|---|-----------|-------------|-------|
| 1 | A healthy model FLOPs utilization (MFU) on a representative training run. For full-parameter training on 8 to 64 GPUs, 40 percent is the working threshold and 50 percent is a stretch goal. Adapter methods such as LoRA have their own expected range, so judge a LoRA run by tokens per second against your saved baseline | `ch04/mfu.py` against the tokens per second your run reports; `ch04/train_ddp.py` prints MFU directly | Ch. 4 |
| 2 | The RDMA fabric delivers close to line rate on synthetic tests: at least 80 percent of line rate point to point with `ib_write_bw`, no drops or retransmissions in the port counters, and `all_reduce_perf` bus bandwidth in the same range relative to the NIC capacity behind each GPU | Single node: `ch04/03_run_all_reduce.sh`. Between nodes: `ib_write_bw` and multi-node `all_reduce_perf` | Ch. 4, Ch. 6, Ch. 7 |
| 3 | Single-node failures do not bring down the cluster: the job stops promptly, the scheduler takes the bad node out of service, and the run resumes from its last checkpoint while other jobs carry on | Kill one node mid-run and observe the job | Ch. 15 |
| 4 | Checkpoints save and restore correctly under load: save mid-run, kill the job, restart, and the loss curve picks up where it left off, within normal step-to-step noise | Checkpoint-resume drill | Ch. 15 |
| 5 | Observability is sufficient to diagnose a degraded run within an hour: GPU utilization, memory pressure, communication timing across the fabric, and per-step throughput are all visible | `ch02/gpu_health_snapshot.sh`, `ch02/dcgm_watch.sh`, per-step logging in the training scripts | Ch. 2, Ch. 14 |

Date the output of every check and keep it. Validation has to be
repeated: a kernel upgrade, a NIC firmware bump, or a noisy neighbor can
turn a working cluster into a broken one between checks.

These criteria describe a healthy cluster, not an optimal one. Know the
cluster is sound before you optimize it.
