# foldchain/esmfold — ESMFold protein structure prediction image
#
# GPU variant (default):
#   docker build -t foldchain/esmfold:latest -f docker/esmfold.Dockerfile .
#
# CPU-only variant (slower, for CI):
#   docker build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu \
#                -t foldchain/esmfold:cpu -f docker/esmfold.Dockerfile .
#
# Hardware check:
#   The container checks for CUDA at startup. If no GPU is available the model
#   falls back to CPU automatically (controlled by the foldchain DAG executor).
#
# Note: ESMFold requires ~16 GB of VRAM for full sequences; use chunk_size<=32
# for CPU inference to cap RAM usage.

FROM nvidia/cuda:12.1.0-cudnn8-runtime-ubuntu22.04

LABEL maintainer="shenoy.am@husky.neu.edu"
LABEL description="ESMFold (facebook/esmfold_v1) for foldchain fold stage"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/hf_cache

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu121

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 \
        python3.11-dev \
        python3-pip \
        git \
        wget \
        ca-certificates \
    && ln -sf python3.11 /usr/bin/python3 \
    && ln -sf pip3 /usr/bin/pip \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch (GPU) + HuggingFace transformers with ESMFold support
RUN pip install --no-cache-dir \
        torch==2.2.0 torchvision torchaudio --index-url "${TORCH_INDEX_URL}" \
    && pip install --no-cache-dir \
        transformers[torch]==4.38.2 \
        accelerate==0.27.2 \
        biopython==1.83

# Pre-download model weights at build time (optional; comment out to defer to runtime)
# Requires ~2.7 GB download; cache is shared via Docker volume in production.
# RUN python3 -c "from transformers import EsmForProteinFolding, AutoTokenizer; \
#     AutoTokenizer.from_pretrained('facebook/esmfold_v1'); \
#     EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', low_cpu_mem_usage=True)"

COPY docker/entrypoints/esmfold_infer.py /app/esmfold_infer.py

WORKDIR /work

# Usage: docker run foldchain/esmfold python /app/esmfold_infer.py \
#            --sequence MTEYKLVVV... --output /work/structure.pdb
ENTRYPOINT ["python3", "/app/esmfold_infer.py"]
