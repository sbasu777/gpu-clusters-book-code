# Chapter 3: A single GPU, end to end

Everything here runs on one rented H100 80 GB over an evening: 4 to 6
hours, roughly $15 to $30 at on-demand rates. An A100 or an L40S works too,
with the caveats in section 3.1.

Before you start: Mistral 7B v0.3 is a gated repository on Hugging Face.
Open the model's page, accept its terms once, and export `HF_TOKEN` for
the account you used. Without that, the download in step 7 fails with an
authorization error.

| File | Book reference | Purpose |
|------|----------------|---------|
| `01_install_container_toolkit.sh` | 3.3, listing 3.2 | Adds the NVIDIA Container Toolkit repository, installs the toolkit, registers the Docker hook, and runs `nvidia-smi` on the host and inside the pinned container |
| `01b_podman_cdi.sh` | 3.3, listing 3.4 | The Podman variant: generates the CDI specification and runs the same test |
| `run_container.sh` | 3.3, 3.4 | Wrapper around the canonical `docker run --gpus all --ipc=host`: interactive shell, this repository mounted at `/workspace/code`, `HF_TOKEN` passed through, and a model cache mounted |
| `requirements.txt` | 3.4 | Pinned Python packages, installed inside the container. PyTorch comes from the image |
| `make_run_log.sh` | 3.4, listing 3.5 | Writes the 5-item run log: driver version, NGC tag, `pip freeze`, model revision, dataset revision |
| `02_bandwidth_test.sh` | 3.5, listing 3.6 | Builds `bandwidthTest` from the CUDA samples if needed and runs it with `--memory=pinned` |
| `03_dcgmi_diag.sh` | 3.5, listing 3.7 | Starts `nv-hostengine` if it is not running and runs `dcgmi diag -r 2`. Run it from the host |
| `04_smoke_train.py` | 3.5 | A small PyTorch loop: 10 optimizer steps on random data, printing the loss, the step time, and the peak GPU memory |
| `dolly_filter.py` | 3.6 | Filters `databricks-dolly-15k` to the `closed_qa` category |
| `05_finetune_mistral_lora.py` | 3.6, listing 3.8 | The LoRA fine-tune with the chapter's configuration: rank 16, alpha 32, dropout 0.05, all linear projections, BF16, gradient checkpointing, micro-batch 4, accumulation 4, sequence length 2,048, learning rate 2e-4 with a cosine schedule and 5 percent warmup, 8-bit Adam. Pass `--targets qv` for the cheaper query-and-value variant |
| `06_merge_adapter.py` | 3.6, listing 3.8 | Folds the adapter into the base weights and saves the merged model that the serving engines load |
| `07_serve_vllm.sh` | 3.7 | Starts vLLM's OpenAI-compatible server with the chapter's flags, for an environment that already has vLLM installed. The chapter itself starts vLLM from its own pinned container image (listing 3.9), which is the route to prefer |
| `08_bench_decode.py` | 3.7 | Measures prefill and decode tokens per second against the OpenAI-compatible endpoint at batch 1 and batch 32. Needs only Python and the `openai` package |
| `decode_ceiling.py` | 3.7 | The derivation: 14 GB of weights against 3.35 TB/s is about 4 ms per token, a ceiling near 240 tokens per second |
| `09_trtllm_build.sh` | 3.7 | Converts the merged model, builds a BF16 TensorRT-LLM engine, and serves it |

## The 9 steps of the lab

`$` marks a command on the host and `#` a command inside the container.

```bash
# Step 1: record the driver version
$ nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

# Step 2: install the toolkit and test the runtime
$ cd ch03
$ ./01_install_container_toolkit.sh

# Step 3: start the pinned container, install the pinned packages, write the run log
$ export HF_TOKEN=<your Hugging Face access token>
$ ./run_container.sh
# pip install -r requirements.txt
# ./make_run_log.sh

# Step 4: bandwidthTest, inside the container
# ./02_bandwidth_test.sh

# Step 5: dcgmi diag, from a second terminal on the host
$ ./03_dcgmi_diag.sh

# Step 6: the smoke-test training loop, inside the container
# python 04_smoke_train.py

# Step 7: fine-tune with LoRA, then merge the adapter
# python 05_finetune_mistral_lora.py --output outputs/mistral-7b-lora
# python 06_merge_adapter.py --adapter outputs/mistral-7b-lora \
    --output outputs/mistral-7b-merged

# Step 8: exit the lab container, then serve the merged model from vLLM's own image
$ docker run --gpus all --ipc=host --rm -p 8000:8000 \
    -v "$PWD/outputs/mistral-7b-merged":/model \
    vllm/vllm-openai:v0.5.0.post1 \
    --model /model --served-model-name mistral-7b-ft \
    --max-model-len 4096 --gpu-memory-utilization 0.9

# Step 9: measure decode throughput from a second terminal
$ python 08_bench_decode.py
```

Do not install vLLM with pip inside the lab container. vLLM pins its own
PyTorch build, and pip would replace the PyTorch that NVIDIA compiled for
the image.

`03_dcgmi_diag.sh` runs from the host because the NGC PyTorch image does
not carry DCGM. If `dcgmi` is missing, install the
`datacenter-gpu-manager` package on the host.
