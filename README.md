# foldchain

**Composable orchestration for open-source structural-biology drug-discovery pipelines.**

[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://python.org)
[![Tests](https://img.shields.io/badge/tests-pytest-green.svg)]()

---

## The Problem

Open-source structural-biology tools (ESMFold, AutoDock Vina, DiffDock, GNINA)
each solve one piece of the drug-discovery puzzle — but they live in separate
conda environments, require different input formats, write outputs to different
directories, and fail silently when a GPU isn't present. Wiring them together
into a reproducible pipeline is hours of shell scripting that breaks every time
one tool updates.

**foldchain** fixes this by giving every tool a common interface (`BaseStage`),
linking them with a typed DAG executor, and handling I/O, caching, containers,
and hardware detection transparently.

---

## The DAG Model

A foldchain pipeline is a directed acyclic graph of **stages**. Each stage:

1. Declares what tool it runs (`tool: vina`).
2. Declares its dependencies (`depends_on: [fold]`).
3. Receives resolved inputs — including `{{fold.structure_pdb}}` references to
   prior-stage outputs.
4. Writes its outputs to a content-addressed cache so identical runs are instant.

```mermaid
graph LR
    A[fold\nesmfold] -->|structure_pdb| B[dock\nvina / diffdock]
    A -->|structure_pdb| C[rescore\ngnina]
    B -->|poses_sdf| C
    C -->|scores_csv| D[rank\nranker]

    style A fill:#4a90d9,color:#fff
    style B fill:#e67e22,color:#fff
    style C fill:#27ae60,color:#fff
    style D fill:#8e44ad,color:#fff
```

---

## Architecture

```mermaid
flowchart TB
    CLI["foldchain CLI\ntyper"] --> DAG["DAGExecutor\ncore/dag.py"]
    DAG --> HW["HW probe\ncore/hw_detect.py"]
    HW -->|"gpu=true?\nauto-downgrade"| DAG
    DAG --> REG["Stage Registry\ncore/registry.py"]
    REG --> FOLD["FoldStage\nstages/fold.py"]
    REG --> DOCK["VinaDockStage\nDiffDockStage\nstages/dock.py"]
    REG --> RESCORE["GninaRescoreStage\nstages/rescore.py"]
    REG --> RANK["RankStage\nstages/rank.py"]
    DAG --> CACHE["CacheBackend\ncore/cache.py"]
    CACHE --> STORE["StorageBackend\ncore/storage.py\nfsspec local+S3"]
    DAG --> CONT["ContainerRunner\ncore/containers.py\ndocker SDK"]
    CONT -->|"fallback"| SUB["subprocess\n(local binary)"]
    DAG --> MAN["RunManifest\nschemas.py\nPydantic v2"]

    classDef core fill:#2c3e50,color:#ecf0f1
    classDef stage fill:#16a085,color:#fff
    classDef infra fill:#7f8c8d,color:#fff
    class DAG,REG,CACHE,STORE,CONT,HW core
    class FOLD,DOCK,RESCORE,RANK stage
    class CLI,MAN,SUB infra
```

---

## Install

```bash
# Basic install (no GPU extras)
pip install -e .

# With RDKit (for SMILES→SDF conversion)
pip install -e ".[rdkit]"

# With GPU extras (ESMFold local mode)
pip install -e ".[gpu]"

# Development (tests + linting)
pip install -e ".[dev]"
```

Docker images for the compute-heavy stages:

```bash
docker build -t foldchain/vina:latest -f docker/vina.Dockerfile .
docker build -t foldchain/gnina:latest -f docker/gnina.Dockerfile .
docker build -t foldchain/esmfold:latest -f docker/esmfold.Dockerfile .   # needs GPU
docker build -t foldchain/diffdock:latest -f docker/diffdock.Dockerfile . # needs GPU
```

---

## 5-Minute Quickstart

### 1. Check hardware

```bash
foldchain hw
# Hardware: 8 CPU core(s), 32.0 GB RAM, No GPU detected — CPU mode
```

### 2. List available stages

```bash
foldchain stages
```

```
Tool Name    Class                 Version  Description
-----------  --------------------  -------  ---------------------------------------
diffdock     DiffDockStage         1.0.0    DiffDock diffusion-based docking (GPU-preferred)
esmfold      FoldStage             1.0.0    Protein structure prediction (ESMFold)
gnina        GninaRescoreStage     1.0.0    GNINA CNN-based rescoring
ranker       RankStage             1.0.0    Score aggregation and ligand ranking
vina         VinaDockStage         1.0.0    AutoDock Vina docking (CPU)
vina_rescore VinaRescoreStage      1.0.0    Vina force-field rescoring (CPU)
```

### 3. Validate a pipeline

```bash
foldchain validate examples/pipeline_kinase_screen.yaml
# ✓ Pipeline is valid.
```

### 4. Run with mock tools (no Docker or GPU needed)

```bash
FOLDCHAIN_MOCK_DOCK=1 FOLDCHAIN_MOCK_RESCORE=1 \
  foldchain run examples/pipeline_notebook_demo.yaml
```

```
Hardware: 8 CPU core(s), 32.0 GB RAM, No GPU detected — CPU mode
Pipeline: notebook-demo  Run ID: a1b2c3d4  Stages: 4
Stage         Status   Cache  Duration
----------    -------  -----  --------
fold          success  —      0.1s
dock          success  —      0.3s
rescore       success  —      0.2s
rank          success  —      0.1s

Pipeline SUCCESS in 0.7s
```

### 5. Inspect results

```bash
foldchain results a1b2c3d4 --storage-root ./foldchain_results/notebook_demo
```

### 6. Run a real CDK2 screen

```bash
# Download data
wget https://files.rcsb.org/download/1HCK.pdb -O examples/data/1HCK.pdb

# Full pipeline (Vina CPU + GNINA rescore via Docker)
foldchain run examples/pipeline_kinase_screen.yaml
```

---

## Pipeline YAML format

```yaml
version: "1.0"
name: "my-pipeline"
work_dir: "./foldchain_run"

storage:
  backend: local          # or s3
  root: "./foldchain_results"
  # For MinIO/S3:
  # endpoint_url: http://localhost:9000
  # bucket: my-bucket
  # access_key: minioadmin
  # secret_key: minioadmin

stages:

  - name: fold
    tool: esmfold
    inputs:
      pdb_path: "./receptor.pdb"
    params:
      mode: stub           # stub | api | local

  - name: dock
    tool: vina             # or diffdock
    depends_on: [fold]
    gpu: false             # true = request GPU; auto-downgraded if absent
    cache: true            # skip re-runs with identical inputs
    inputs:
      receptor: "{{fold.structure_pdb}}"   # reference prior stage output
      ligands: "./ligands.sdf"
    params:
      exhaustiveness: 8
      num_poses: 9

  - name: rescore
    tool: gnina
    depends_on: [fold, dock]
    inputs:
      receptor: "{{fold.structure_pdb}}"
      poses: "{{dock.poses_sdf}}"

  - name: rank
    tool: ranker
    depends_on: [rescore]
    inputs:
      scores: "{{rescore.scores_csv}}"
    params:
      top_n: 10
      output_format: csv   # csv | parquet | both
```

---

## Stage Plugin API

Add a new tool in four steps:

**1. Subclass `BaseStage`:**

```python
from foldchain import BaseStage, register_stage
from foldchain.schemas import StageConfig
from foldchain.core.stage import RunContext

@register_stage
class MyDockingStage(BaseStage):
    name = "my_docker"
    version = "1.0.0"
    description = "My custom docking tool"
    required_inputs = ["receptor", "ligands"]
    default_params = {"precision": "SP"}

    def run(self, inputs, config, ctx):
        params = self.merged_params(config)
        # Check hardware before using GPU
        if config.gpu and not ctx.hw_info.gpu_available:
            raise RuntimeError("No GPU available")
        # ... your implementation ...
        return {
            "poses_sdf": str(poses_path),
            "scores_csv": str(scores_path),
            "best_score": -10.5,
        }
```

**2. Register via entry points** in your `pyproject.toml`:

```toml
[project.entry-points."foldchain.stages"]
my_docker = "my_package.stages:MyDockingStage"
```

**3. Use in a pipeline YAML:**

```yaml
- name: dock
  tool: my_docker
  inputs: ...
```

**4. Verify registration:**

```bash
pip install -e .   # re-install to activate entry points
foldchain stages   # should list 'my_docker'
```

---

## Testing

```bash
# Run all tests (no GPU or Docker required)
pytest

# Run with coverage
pytest --cov=foldchain --cov-report=term-missing

# Skip slow integration tests
pytest -m "not integration"
```

---

## Key design decisions

| Decision | Rationale |
|----------|-----------|
| Pydantic v2 for schemas | Helpful error messages on misconfigured pipelines |
| Per-stage Docker images | No dependency hell; tools stay isolated |
| Content-addressed cache | Changing one stage doesn't bust the whole pipeline |
| GPU auto-downgrade | Pipelines run in CI without GPU flags causing failures |
| fsspec for storage | One API for local + S3-compatible backends |
| Entry-point registration | New tools integrate without touching core |
| `{{stage.output}}` templates | DAG I/O is explicit and type-safe (validated at run time) |

---

## Cookbook

| # | Topic | File |
|---|-------|------|
| 1 | CDK2 virtual screen (10 ligands, fold→dock→rescore→rank) | [01_virtual_screen.md](docs/cookbook/01_virtual_screen.md) |
| 2 | Re-docking staurosporine, RMSD vs crystal pose | [02_redocking.md](docs/cookbook/02_redocking.md) |
| 3 | Swapping Vina → DiffDock GPU backend | [03_diffdock_backend.md](docs/cookbook/03_diffdock_backend.md) |
| 4 | Driving foldchain from a Jupyter notebook + RDKit analysis | [04_notebook_integration.md](docs/cookbook/04_notebook_integration.md) |

---

## License

GNU General Public License v3.0 — see [LICENSE](LICENSE).

> foldchain is research software. It is not intended for clinical use.
> Always validate docking predictions with experimental assays.
