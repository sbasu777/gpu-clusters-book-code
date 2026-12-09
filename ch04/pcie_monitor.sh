#!/usr/bin/env bash
# Chapter 4, section 4.3: per-GPU PCIe receive/transmit throughput, once a second.
# PCIe Gen5 x16 is 64 GB/s per direction. Either direction sustained near half
# of that for long stretches means PCIe is being used as a workload path,
# which is almost always a bug (KV-cache offload being the exception).
exec nvidia-smi dmon -s t
