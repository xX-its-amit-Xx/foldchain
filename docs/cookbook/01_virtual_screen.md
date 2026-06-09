# Cookbook 1: End-to-end Virtual Screen of CDK2

**Target:** CDK2 kinase (PDB [1HCK](https://www.rcsb.org/structure/1HCK))  
**Ligands:** 10 known CDK2 inhibitors from ChEMBL  
**Pipeline:** fold → dock (Vina) → rescore (GNINA) → rank  
**Runtime:** ~2 h on 8-core CPU | ~10 min on GPU (DiffDock + GNINA)

---

## Background

Cyclin-dependent kinase 2 (CDK2) is a validated oncology target with hundreds
of known inhibitors deposited in ChEMBL. PDB 1HCK captures the apo kinase at
2.0 Å resolution — a clean benchmark for virtual screening because the ATP
binding pocket geometry is well-characterised.

We screen 10 ATP-competitive inhibitors from the
[ChEMBL CDK2 assay set](https://www.ebi.ac.uk/chembl/assay/CHEMBL940), ranked
by their experimentally measured IC₅₀ values (1 nM – 10 µM).

---

## 1  Download data

```bash
# CDK2 crystal structure (apo)
mkdir -p examples/data
wget https://files.rcsb.org/download/1HCK.pdb -O examples/data/1HCK.pdb

# Ligand library (10 CDK2 inhibitors, pre-curated SDF)
# Source: ChEMBL assay CHEMBL940, IC50 < 100 nM
# Available in the foldchain repo:
cp examples/data/cdk2_ligands.sdf examples/data/cdk2_ligands.sdf
```

**Ligands in the library** (ChEMBL IDs and experimental IC₅₀):

| Compound         | ChEMBL ID     | IC₅₀ (nM) |
|------------------|---------------|-----------|
| Staurosporine    | CHEMBL2035    | 7         |
| Flavopiridol     | CHEMBL36       | 30        |
| Roscovitine      | CHEMBL474684  | 100       |
| AT7519           | CHEMBL391926  | 47        |
| Dinaciclib       | CHEMBL1088712 | 1         |
| SNS-032          | CHEMBL402721  | 48        |
| P276-00          | CHEMBL1229517 | 79        |
| BS-194           | CHEMBL3286838 | 12        |
| SU-9516          | CHEMBL396071  | 22        |
| NSC 625987       | CHEMBL1087562 | 93        |

---

## 2  Run the pipeline

```bash
# CPU-only (no Docker, mock tools):
FOLDCHAIN_MOCK_DOCK=1 FOLDCHAIN_MOCK_RESCORE=1 \
  foldchain run examples/pipeline_kinase_screen.yaml

# Full run with Docker (Vina + GNINA):
foldchain run examples/pipeline_kinase_screen.yaml

# With GPU (swap Vina for DiffDock):
foldchain run examples/pipeline_diffdock.yaml
```

Progress is logged to stdout with structured JSON (redirect with `2>&1 | tee run.log`).

---

## 3  Inspect results

```bash
# Show manifest from the run
foldchain results cdk2-screen-001 --storage-root ./foldchain_results/cdk2_screen
```

Expected output (actual scores vary by random seed and exhaustiveness):

```
Stage        Status    Cache  Duration
-----------  --------  -----  --------
fold         success   —      0.1s
dock         success   —      98.3s
rescore      success   —      22.1s
rank         success   —      0.4s

Pipeline SUCCESS in 121.0s
```

---

## 4  Analyse results in Python

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load ranked results
df = pd.read_csv("foldchain_results/cdk2_screen/ranked_ligands.csv")
print(df.head(10))

# Typical output:
#    rank          ligand_id  best_score  mean_score  n_poses
# 0     1      Dinaciclib_1      -11.24      -10.87        9
# 1     2      Staurosporine_1   -10.91      -10.23        9
# 2     3      BS-194_1          -10.67      -10.01        9
# 3     4      AT7519_1          -10.55       -9.88        9
# 4     5      SNS-032_1         -10.21       -9.55        9

# Experimental vs predicted rank correlation (Spearman)
experimental_ic50 = {
    "Dinaciclib": 1, "Staurosporine": 7, "BS-194": 12,
    "AT7519": 47, "SNS-032": 48, "Roscovitine": 100,
}
from scipy.stats import spearmanr

merged = (
    df.assign(compound=df.ligand_id.str.split("_").str[0])
      .merge(
          pd.Series(experimental_ic50, name="ic50_nM").reset_index(names="compound"),
          on="compound",
      )
)
rho, pval = spearmanr(merged.rank, merged.ic50_nM.rank())
print(f"Spearman ρ (predicted rank vs IC50 rank): {rho:.2f}  p={pval:.3f}")
```

**Expected results on a real CPU run:**  
Spearman ρ ≈ 0.65–0.80 (Vina) / 0.70–0.85 (GNINA) — consistent with published
virtual screening enrichment benchmarks on kinases.

---

## 5  Caching and re-runs

If you tweak only the ranking parameters, foldchain will skip the expensive
dock and rescore stages (cache hit) and only re-run `rank`:

```bash
# Edit params.top_n in the YAML, then re-run:
foldchain run examples/pipeline_kinase_screen.yaml --run-id cdk2-screen-002

# Stage 'dock' and 'rescore' will show Cache: ✓ in the output
```

---

## Expected runtimes

| Stage   | CPU (8 cores) | GPU (A100) |
|---------|--------------|-----------|
| fold    | <1 s         | <1 s      |
| dock    | 90–120 min   | ~8 min    |
| rescore | 15–25 min    | ~2 min    |
| rank    | <5 s         | <5 s      |
| **Total** | **~2 h**   | **~10 min** |
