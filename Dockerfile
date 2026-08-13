# Template for BraTS Path-style challenge Docker submissions.
# Interface: mount input data at /input and write all required outputs to /output.
# ADAPT: For a different inference algorithm, update the base image,
# requirements, source files, checkpoint folders, and optional environment
# variables here. Keep /input and /output stable for challenge compatibility.

# ADAPT: Change this image if your code requires a different PyTorch/CUDA stack.
FROM pytorch/pytorch:2.2.0-cuda12.1-cudnn8-runtime
# Other possible GPU base-image examples. Pick one that matches your
# model checkpoint, CUDA requirement, and cluster GPU driver compatibility.
# Verify the tag exists before building if you choose a different version.
#
# Newer PyTorch/CUDA runtime examples:
# FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
# FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime
# FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
# FROM pytorch/pytorch:2.1.2-cuda12.1-cudnn8-runtime
#
# Older CUDA compatibility examples:
# FROM pytorch/pytorch:2.1.2-cuda11.8-cudnn8-runtime
# FROM pytorch/pytorch:2.0.1-cuda11.7-cudnn8-runtime
# FROM pytorch/pytorch:1.13.1-cuda11.6-cudnn8-runtime
#
# Use a devel image only if you must compile custom CUDA/C++ extensions:
# FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel
# FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-devel
#
# NVIDIA NGC PyTorch containers are another GPU option on some clusters:
# FROM nvcr.io/nvidia/pytorch:24.12-py3
# FROM nvcr.io/nvidia/pytorch:24.06-py3
#
# Lower-level CUDA base option if you want to install PyTorch yourself:
# FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

WORKDIR /workspace

# ADAPT: Add local-only/offline flags, cache paths, or thread settings here.
ENV PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# ADAPT: Put algorithm-specific pip dependencies in requirements.txt.
COPY requirements.txt /workspace/requirements.txt
RUN pip install --no-cache-dir -r /workspace/requirements.txt

# ADAPT: Keep run.py stable unless your evaluator changes the container
# interface. Replace src/ contents with your model code, checkpoints, and utils.
COPY run.py /workspace/run.py
COPY src/ /workspace/src/

# Optional RUNTIME knobs. The challenge CMD passes no extra args, so overriding these env vars is the
# only way to tune the run: `docker run -e BATCH_SIZE=32 ...` lowers GPU VRAM if it OOMs (LOWER batch =
# less VRAM, slightly slower; does NOT change predictions — per-patch softmax). NUM_WORKERS speeds up the
# WebDataset loader if CPU allows; PROGRESS_EVERY controls progress-print frequency (batches).
ENV BATCH_SIZE=64 \
    NUM_WORKERS=0 \
    PROGRESS_EVERY=50

# Keep this interface stable. Challenge runners usually call the image without
# extra arguments and only provide mounted /input and /output directories.
# ADAPT: Change only if the challenge requires different CLI arguments.
CMD ["python", "run.py", "--input", "/input", "--output", "/output"]
