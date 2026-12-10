"""Shared pieces for the Chapter 4 training scripts: model, LoRA, data, MFU logging."""
import os
import time

import torch
import torch.distributed as dist
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from mfu import PEAK_BF16_TFLOPS, mfu

# The anchor configuration: rank 16 on all the linear projections in every block, as in chapter 3.
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def init_distributed() -> tuple[int, int, int]:
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return dist.get_rank(), dist.get_world_size(), local_rank


def load_model_and_tokenizer(name: str, local_rank: int, lora_rank: int, device_map: bool = True):
    tok = AutoTokenizer.from_pretrained(name)
    tok.pad_token = tok.pad_token or tok.eos_token
    kwargs = dict(torch_dtype=torch.bfloat16, attn_implementation="sdpa")
    if device_map:
        kwargs["device_map"] = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=2 * lora_rank, lora_dropout=0.05,
                                             target_modules=ALL_LINEAR, bias="none", task_type="CAUSAL_LM"))
    return model, tok


def packed_dataset(tok, seq_len: int, n_tokens: int = 20_000_000):
    """Pack a public text corpus into fixed seq_len blocks so every step moves the same tokens."""
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="train")
    ids = []
    for row in ds:
        if row["text"].strip():
            ids.extend(tok(row["text"])["input_ids"] + [tok.eos_token_id])
        if len(ids) >= n_tokens:
            break
    n = len(ids) // seq_len
    return torch.tensor(ids[: n * seq_len], dtype=torch.long).view(n, seq_len)


class StepTimer:
    """Prints tokens/s/GPU and MFU every `every` steps on rank 0."""

    def __init__(self, params: float, tokens_per_step_per_gpu: int, gpu: str, rank: int, every: int = 10):
        self.params, self.tps, self.gpu, self.rank, self.every = params, tokens_per_step_per_gpu, gpu, rank, every
        self.t0, self.n = time.perf_counter(), 0

    def tick(self, loss: float) -> None:
        self.n += 1
        if self.n % self.every == 0:
            torch.cuda.synchronize()
            dt = time.perf_counter() - self.t0
            tok_s = self.every * self.tps / dt
            if self.rank == 0:
                m = mfu(tok_s, self.params, PEAK_BF16_TFLOPS[self.gpu])
                mem = torch.cuda.max_memory_allocated() / 1e9
                print(f"step {self.n:5d}  loss {loss:.3f}  {tok_s:,.0f} tok/s/GPU  MFU {100*m:.0f}%  "
                      f"peak mem {mem:.1f} GB", flush=True)
            self.t0 = time.perf_counter()
