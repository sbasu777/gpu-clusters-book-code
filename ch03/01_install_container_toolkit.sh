#!/usr/bin/env bash
# Chapter 3, section 3.3: install the NVIDIA Container Toolkit on an Ubuntu
# 22.04 host and verify the runtime hook. Run as a user with sudo.
#
# The toolkit does not install CUDA. It forwards the host driver into the
# container when you pass --gpus all. CUDA, cuDNN, NCCL, and PyTorch live in
# the NGC image.
set -euo pipefail

NGC_IMAGE="${NGC_IMAGE:-nvcr.io/nvidia/pytorch:24.05-py3}"

# 1. Add the repository.
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null

# 2. Install.
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 3. Register the hook with Docker and restart the daemon.
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# 4. The test: nvidia-smi inside the container must match nvidia-smi on the host.
echo "=== host ==="
nvidia-smi --query-gpu=index,name,driver_version --format=csv
echo "=== container ($NGC_IMAGE) ==="
docker run --gpus all --ipc=host --rm "$NGC_IMAGE" \
  nvidia-smi --query-gpu=index,name,driver_version --format=csv
