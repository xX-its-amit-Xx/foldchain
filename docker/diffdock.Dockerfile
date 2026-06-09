# foldchain/diffdock — DiffDock diffusion-based docking image
#
# DiffDock (Corso et al., 2022) frames docking as a generative diffusion process
# over ligand pose, rotation, and torsion. It outperforms Vina on many targets
# but requires PyTorch and benefits greatly from GPU.
#
# Build:
#   docker build -t foldchain/diffdock:latest -f docker/diffdock.Dockerfile .
#
# CPU-only build (slow but functional for testing):
#   docker build --build-arg TORCH_URL=https://download.pytorch.org/whl/cpu \
#                -t foldchain/diffdock:cpu -f docker/diffdock.Dockerfile .
#
# Hardware note:
#   The foldchain DAG executor checks for GPU availability BEFORE launching this
#   container (see foldchain/core/hw_detect.py). If no GPU is detected and the
#   stage has gpu=false, --device cpu is passed to inference.py automatically.

FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

LABEL maintainer="shenoy.am@husky.neu.edu"
LABEL description="DiffDock for foldchain dock stage (GPU backend)"

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

ARG TORCH_URL=https://download.pytorch.org/whl/cu121

RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        python3.11 \
        python3.11-dev \
        python3-pip \
        libopenbabel-dev \
        wget \
        ca-certificates \
    && ln -sf python3.11 /usr/bin/python3 \
    && rm -rf /var/lib/apt/lists/*

# Clone DiffDock repository
RUN git clone --depth 1 https://github.com/gcorso/DiffDock /opt/diffdock

WORKDIR /opt/diffdock

# Install dependencies
RUN pip install --no-cache-dir \
        torch==2.2.0 torchvision --index-url "${TORCH_URL}" \
    && pip install --no-cache-dir \
        torch-geometric \
        torch-scatter torch-sparse torch-cluster torch-spline-conv \
        -f https://data.pyg.org/whl/torch-2.2.0+cu121.html \
    && pip install --no-cache-dir -r requirements.txt

# Download pre-trained model weights
RUN mkdir -p /opt/diffdock/workdir && \
    wget -q "https://zenodo.org/record/7758602/files/diffdock_weights.zip" \
        -O /tmp/weights.zip \
    && python3 -c "import zipfile; zipfile.ZipFile('/tmp/weights.zip').extractall('/opt/diffdock/')" \
    && rm /tmp/weights.zip

WORKDIR /work

ENTRYPOINT ["python3", "/opt/diffdock/inference.py"]
CMD ["--help"]
