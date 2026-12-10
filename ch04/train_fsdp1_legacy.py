#!/usr/bin/env python3
"""Chapter 4, section 4.6.2: the same configuration under the older
FullyShardedDataParallel API (FSDP1, maintenance mode since PyTorch 2.4).

Kept so you can read the wrapper you will meet in existing code. Write new
code against train_fsdp2.py.

Launch:  torchrun --standalone --nproc_per_node=8 train_fsdp1_legacy.py
"""
import argparse
import functools

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from _common import StepTimer, init_distributed, load_model_and_tokenizer, packed_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--gpu", default="h100")
    p.add_argument("--seq-len", type=int, default=4096)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--rank", type=int, default=16)
    args = p.parse_args()

    rank, world, local_rank = init_distributed()
    model, tok = load_model_and_tokenizer(args.model, local_rank, args.rank, device_map=False)
    n_params = sum(x.numel() for x in model.parameters())
    block_cls = type(model.base_model.model.model.layers[0])   # the decoder block class of whichever model was loaded

    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16)
    model = FSDP(model,
                 sharding_strategy=ShardingStrategy.FULL_SHARD,
                 mixed_precision=mp,
                 device_id=local_rank,
                 use_orig_params=True,
                 auto_wrap_policy=functools.partial(transformer_auto_wrap_policy,
                                                    transformer_layer_cls={block_cls}))

    opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad], lr=args.lr)
    data = packed_dataset(tok, args.seq_len)
    sampler = DistributedSampler(TensorDataset(data), num_replicas=world, rank=rank, shuffle=True, seed=0)
    loader = DataLoader(TensorDataset(data), batch_size=args.micro_batch, sampler=sampler,
                        num_workers=2, pin_memory=True, drop_last=True)

    timer = StepTimer(n_params, args.micro_batch * args.seq_len, args.gpu, rank)
    model.train()
    step = 0
    while step < args.steps:
        sampler.set_epoch(step)
        for (batch,) in loader:
            batch = batch.cuda(local_rank, non_blocking=True)
            loss = model(input_ids=batch, labels=batch).loss
            loss.backward()
            model.clip_grad_norm_(1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            timer.tick(loss.item())
            step += 1
            if step >= args.steps:
                break
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
