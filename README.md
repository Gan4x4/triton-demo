# Triton Inference Demo

Small demo project for running image inference with NVIDIA Triton Inference Server using a ResNet-18 ONNX model.

## Contents
- `triton.ipynb` — step-by-step notebook (setup, export, server run, client calls, metrics).
- `export_resnet18_onnx.py` — exports ResNet-18 to ONNX.
- `client.py` — sends inference requests to Triton.
- `model_repo/` — Triton model repository with `resnet18_onnx`.
- `run.sh` — helper script for launching Triton.

## Quick Start
1. Install Docker and NVIDIA Container Toolkit.
2. Install Python dependencies:
   - GPU: `pip install -r requirements.txt`
   - CPU: `pip install -r requirements-cpu.txt`
3. Run the notebook `triton.ipynb` to export model, start Triton, and test inference.

## Notes
- Triton server runs inside Docker.
- For systems without GPU, remove `--gpus all` from Docker commands.
