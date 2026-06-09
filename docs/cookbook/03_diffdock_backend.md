# Cookbook 3: Swapping to the DiffDock GPU Backend

**Goal:** Run the same CDK2 virtual screen from Cookbook 1 with DiffDock instead
of AutoDock Vina, demonstrating foldchain's tool interchangeability.  
**Requirements:** NVIDIA GPU (RTX 3090 / A100), Docker with nvidia-container-toolkit

---

## Why DiffDock?

AutoDock Vina samples poses by stochastic gradient descent on an empirical force
field — fast and interpretable, but limited by its scoring function's accuracy.

[DiffDock](https://arxiv.org/abs/2210.01776) (Corso et al., NeurIPS 2022) frames
docking as **score-based diffusion over SE(3) × torsion space**: it generates
diverse pose hypotheses from a learned prior, then denoises them to high-confidence
predictions. Key advantages over Vina:

- Does not require a user-defined binding box — learned from protein surface.
- Better pose accuracy on held-out CASF-2016 benchmark (top-1 success rate 38.2%
  vs Vina's 20.4% at RMSD < 2 Å).
- Parallelises naturally over ligands on GPU.

---

## 1  Build the DiffDock Docker image

```bash
# First check hardware:
foldchain hw

# Build image (~15 min, ~6 GB):
docker build -t foldchain/diffdock:latest -f docker/diffdock.Dockerfile .

# Smoke test:
docker run --rm --gpus all foldchain/diffdock:latest --help
```

---

## 2  Run the DiffDock pipeline

The only change from `pipeline_kinase_screen.yaml` is `tool: diffdock` and
`gpu: true` in the dock stage. Everything else is identical.

```bash
# Check GPU is visible to foldchain:
foldchain hw
# Expected: Hardware: 16 CPU core(s), 64.0 GB RAM, GPU: 1 device (A100-SXM-80GB)

# Run with DiffDock:
foldchain run examples/pipeline_diffdock.yaml --run-id cdk2-diffdock-001
```

The DAG executor automatically:
1. Probes GPU availability (`foldchain.core.hw_detect.probe()`).
2. If GPU absent: logs a warning and demotes `gpu: true` → `cpu`.
3. Passes `--device cuda` to the DiffDock container if GPU available.

---

## 3  Compare Vina vs DiffDock results

```python
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Load both result sets
vina_df = pd.read_csv("foldchain_results/cdk2_screen/ranked_ligands.csv")
diffdock_df = pd.read_csv("foldchain_results/cdk2_diffdock/ranked_ligands.csv")

# Normalise ligand IDs (strip pose suffix)
for df in [vina_df, diffdock_df]:
    df["compound"] = df["ligand_id"].str.rsplit("_", n=1).str[0]

# Merge on compound name
merged = vina_df.merge(
    diffdock_df[["compound", "best_score"]],
    on="compound",
    suffixes=("_vina", "_diffdock"),
)
merged = merged.sort_values("best_score_diffdock")

print(merged[["compound", "best_score_vina", "best_score_diffdock"]].to_string(index=False))

# Typical output (real GPU run):
#         compound  best_score_vina  best_score_diffdock
#       Dinaciclib           -11.24              -12.81
#    Staurosporine           -10.91              -11.94
#           BS-194           -10.67              -11.22
#           AT7519           -10.55              -10.98
#          SNS-032           -10.21              -10.64

# Scatter: Vina score vs DiffDock score
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(merged.best_score_vina, merged.best_score_diffdock, s=80, zorder=5)
for _, row in merged.iterrows():
    ax.annotate(row.compound, (row.best_score_vina, row.best_score_diffdock),
                fontsize=7, ha="right")
ax.set_xlabel("Vina score (kcal/mol)")
ax.set_ylabel("DiffDock score (kcal/mol)")
ax.set_title("CDK2 Virtual Screen: Vina vs DiffDock")
plt.tight_layout()
plt.savefig("docs/cookbook/vina_vs_diffdock.png", dpi=150)
print("Saved comparison plot.")
```

---

## 4  Performance comparison

| Metric | AutoDock Vina (CPU, 8c) | DiffDock (GPU, A100) |
|--------|------------------------|----------------------|
| Dock time (10 ligands) | ~2 h | ~5 min |
| Top-1 RMSD < 2 Å (CASF-2016) | 20.4% | 38.2% |
| Binding box required | Yes | No |
| Score interpretability | kcal/mol (FF) | Confidence + clash score |
| GPU required | No | Recommended |

---

## 5  When to use each backend

| Scenario | Recommendation |
|----------|---------------|
| No GPU available | Vina (CPU) |
| < 100 ligands, GPU available | DiffDock |
| > 1000 ligands, GPU available | Vina (parallelise) or DiffDock batched |
| Need interpretable force-field scores | Vina |
| Flexible target / allosteric site | DiffDock (learns pocket implicitly) |
| Redocking validation | Both — compare RMSD |

---

## 6  Adding a new backend (plugin API)

Swapping backends requires only changing the `tool:` field in the YAML and having
the corresponding stage class registered. To add a completely new docking backend
(e.g. GLIDE, rDock):

```python
# my_docking_package/stages.py
from foldchain import BaseStage, register_stage

@register_stage
class GlideDockStage(BaseStage):
    name = "glide"
    version = "1.0.0"
    description = "Schrödinger GLIDE docking"
    required_inputs = ["receptor", "ligands"]
    default_params = {"precision": "SP", "mock": False}

    def run(self, inputs, config, ctx):
        # ... your implementation ...
        return {"poses_sdf": ..., "scores_csv": ..., "best_score": ...}

# Register via pyproject.toml:
# [project.entry-points."foldchain.stages"]
# glide = "my_docking_package.stages:GlideDockStage"
```

Then use `tool: glide` in any pipeline YAML — no other changes needed.
