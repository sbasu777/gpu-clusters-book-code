#!/usr/bin/env python3
"""Chapter 4, section 4.6.1: DDP on one 8-GPU node, the "sane single-node fine-tune".

  Llama 3 8B, LoRA rank 16 on q_proj and v_proj, BF16, Adam (FP32 states),
  sequence 4,096, micro-batch 8 per GPU, no accumulation, effective batch 64.

Launch:  torchrun --standalone --nproc_per_node=8 train_ddp.py
Expect:  40 to 50 percent MFU and ~4,500 tok/s per GPU on 8 H100 SXM5 with
         NCCL 2.21 and NVLS enabled. 20 percent means a host, fabric, or
         kernel problem.
"""
import argparse

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from _common import StepTimer, init_distributed, load_model_and_tokenizer, packed_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="meta-llama/Meta-Llama-3-8B")
    p.add_argument("--gpu", default="h100")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    args = p.parse_args()

    rank, world, local_rank = init_distributed()
    model, tok = load_model_and_tokenizer(args.model, local_rank, args.rank)
    n_params = sum(x.numel() for x in model.parameters())   # base + adapter; the 6N estimate uses all of them

    # The DDP wrapper is one line. gradient_as_bucket_view saves memory for free;
    # bucket_cap_mb=25 is the default bucket size that starts AllReduce early enough to overlap.
    model = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True, bucket_cap_mb=25)
    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=args.lr)

    data = packed_dataset(tok, args.seq_len)
    sampler = DistributedSampler(TensorDataset(data), num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(TensorDataset(data), batch_size=args.micro_batch, sampler=sampler,
                        num_workers=2, pin_memory=True, drop_last=True)   # num_workers > 0 needs --ipc=host

    timer = StepTimer(n_params, args.micro_batch * args.seq_len, args.gpu, rank)
    model.train()
    step = 0
    while step < args.steps:
        sampler.set_epoch(step)
        for (batch,) in loader:
            batch = batch.cuda(local_rank, non_blocking=True)
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            timer.tick(loss.item())
            step += 1
            if step >= args.steps:
                break
    if rank == 0:
        model.module.save_pretrained("outputs/llama3-8b-lora-ddp")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
