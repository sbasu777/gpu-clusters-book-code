# Building and Operating GPU Clusters for LLMs: source code

Companion code for chapters 1 through 4 of *Building and Operating GPU
Clusters for LLMs* (Manning Publications) by Sanjay Basu.

```bash
git clone https://github.com/sbasu777/gpu-clusters-book-code
```

Every script here corresponds to a command, listing, or worked example in
the book. The README in each chapter folder maps each file to the section
it supports and gives the order in which the chapter runs them.

## Layout

```
ch01/   A working cluster: the operational reality (no listings; a checklist and the table 1.1 data)
ch02/   The modern NVIDIA GPU: health snapshot, topology check, memory and roofline calculators
ch03/   A single GPU, end to end: container runtime, validation ladder, LoRA fine-tune, serving
ch04/   Eight GPUs in one server: topology preflight, NUMA pinning, NCCL, nccl-tests, DDP and FSDP
tests/  Tests for the calculators and parsers, which need no GPU
```

## Hardware and software assumptions

- NVIDIA H100 SXM 80 GB is the reference part. H200, A100, and L40S notes
  appear where the chapters call them out.
- Host: Ubuntu 22.04 LTS, NVIDIA driver 550-series.
- Container: `nvcr.io/nvidia/pytorch:24.05-py3` (CUDA 12.4, NCCL 2.21).
  Pull the dated tag. Never pull `latest`.
- The FSDP2 step in chapter 4 (`ch04/train_fsdp2.py`) needs PyTorch 2.6 or
  newer, which the 24.05 image predates. Use a newer NGC PyTorch image for
  that one step.
- Python packages are pinned in each chapter's `requirements.txt` and are
  installed inside the container, never on the host.
- Mistral 7B v0.3, the model the labs use, is a gated repository on
  Hugging Face. Accept its terms on the model page once, and export
  `HF_TOKEN` before you start the container.

## Running anything

GPU work runs inside the pinned container from chapter 3. The wrapper
`ch03/run_container.sh` starts it with this repository mounted at
`/workspace/code`. The bare command it wraps is:

```bash
docker run --gpus all --ipc=host --rm -it \
  -v "$PWD":/workspace/code -w /workspace/code \
  nvcr.io/nvidia/pytorch:24.05-py3 bash
```

The `--ipc=host` flag matters. Without it, a PyTorch DataLoader with
`num_workers` above 0 dies with a bus error (chapter 3, section 3.3). On a
shared host, use an explicit `--shm-size=16g` instead.

Two things run on the host and not in that container: `dcgmi diag`
(`ch03/03_dcgmi_diag.sh`), because the NGC PyTorch image does not carry
DCGM, and the vLLM server, which chapter 3 starts from vLLM's own pinned
image.

The pure-Python calculators and parsers (`memory_budget.py`, `roofline.py`,
`decode_ceiling.py`, `check_topo.py`, `check_busbw.py`, `parse_nccl_log.py`,
`mfu.py`) need no GPU and run on any machine with Python 3.10 or newer.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/
```

The tests cover the calculators and parsers. They need no GPU.
