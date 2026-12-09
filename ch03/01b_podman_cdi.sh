#!/usr/bin/env bash
# Chapter 3, section 3.3: the Podman path. Podman uses the Container Device
# Interface (CDI) instead of the Docker runtime hook, so the toolkit needs to
# generate a CDI spec once. Everything else is the same.
set -euo pipefail

NGC_IMAGE="${NGC_IMAGE:-nvcr.io/nvidia/pytorch:24.05-py3}"

sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
podman run --device nvidia.com/gpu=all --ipc=host --rm "$NGC_IMAGE" nvidia-smi
