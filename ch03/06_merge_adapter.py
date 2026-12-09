#!/usr/bin/env python3
"""Chapter 3, section 3.6: fold the LoRA adapter into the base weights.

The merged model is about 14 GB, the same as the base, and is what vLLM and
TensorRT-LLM load. The adapter alone is what you share when you do not want
to redistribute the full base weights.
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="mistralai/Mistral-7B-v0.3")
    p.add_argument("--adapter", default="outputs/mistral-7b-lora")
    p.add_argument("--output", default="outputs/mistral-7b-merged")
    args = p.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.bfloat16, device_map={"": 0})
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    merged.save_pretrained(args.output, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.output)
    print(f"merged model saved to {args.output}")


if __name__ == "__main__":
    main()
