# foldchain/gnina — GNINA CNN-based docking/rescoring image
#
# GNINA combines AutoDock Vina with a deep learning scoring function.
# GPU strongly recommended for CNN scoring; falls back to CPU automatically.
#
# Build:
#   docker build -t foldchain/gnina:latest -f docker/gnina.Dockerfile .
#
# Manual test:
#   docker run --rm --gpus all foldchain/gnina:latest gnina --version

FROM ubuntu:22.04

LABEL maintainer="shenoy.am@husky.neu.edu"
LABEL description="GNINA CNN rescoring for foldchain rescore stage"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget \
        ca-certificates \
        libboost-all-dev \
        openbabel \
        python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Download pre-built GNINA binary
ARG GNINA_VERSION=1.1
RUN wget -q "https://github.com/gnina/gnina/releases/download/v${GNINA_VERSION}/gnina" \
        -O /usr/local/bin/gnina \
    && chmod +x /usr/local/bin/gnina

# Verify
RUN gnina --version 2>&1 | head -3

WORKDIR /work

# GPU access: pass --gpus all to docker run, or gnina uses --no_gpu automatically
# when CUDA is absent (GNINA handles this gracefully on its own).
ENTRYPOINT ["gnina"]
CMD ["--help"]
