# foldchain/vina — AutoDock Vina docking image
# CPU-only; builds on any x86_64 host without GPU drivers.
#
# Build:
#   docker build -t foldchain/vina:latest -f docker/vina.Dockerfile .
#
# Usage (via foldchain):
#   foldchain run examples/pipeline_kinase_screen.yaml
#
# Manual test:
#   docker run --rm foldchain/vina:latest vina --version

FROM ubuntu:22.04

LABEL maintainer="shenoy.am@husky.neu.edu"
LABEL description="AutoDock Vina 1.2 for foldchain docking stage"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        wget \
        ca-certificates \
        python3 \
        python3-pip \
        openbabel \
        libboost-all-dev \
    && rm -rf /var/lib/apt/lists/*

# Download Vina 1.2.5 static binary
ARG VINA_VERSION=1.2.5
RUN wget -q "https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v${VINA_VERSION}/vina_${VINA_VERSION}_linux_x86_64" \
        -O /usr/local/bin/vina \
    && chmod +x /usr/local/bin/vina

# ADFRsuite for prepare_receptor / prepare_ligand
# (Optional — comment out if bandwidth is a concern; foldchain falls back to obabel.)
# RUN wget -q "https://ccsb.scripps.edu/adfr/download/1055/ADFRsuite_x86_64Linux_1.0.tar.gz" \
#         -O /tmp/adfr.tar.gz \
#     && tar xzf /tmp/adfr.tar.gz -C /opt \
#     && /opt/ADFRsuite*/install.sh -d /opt/adfr -c 0 \
#     && rm /tmp/adfr.tar.gz
# ENV PATH="/opt/adfr/bin:${PATH}"

# meeko: Python library for receptor/ligand preparation (lighter than ADFRsuite)
RUN pip3 install --no-cache-dir meeko==0.5.0

WORKDIR /work
ENTRYPOINT []
CMD ["vina", "--help"]
