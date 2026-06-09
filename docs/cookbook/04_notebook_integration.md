# Cookbook 4: Driving foldchain from a Jupyter Notebook

**Goal:** Run a foldchain pipeline programmatically from a Jupyter notebook and
feed outputs directly into pandas/RDKit analysis — no CLI required.

---

## Setup

```python
# Install foldchain in the notebook kernel (if not already done)
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".[rdkit]"], check=True)
```

```python
import foldchain
print(f"foldchain version: {foldchain.__version__}")

# Check hardware before running anything
from foldchain.core.hw_detect import probe as probe_hw
hw = probe_hw()
print(f"CPUs: {hw.cpu_count}  RAM: {hw.total_ram_gb:.1f} GB  GPU: {hw.gpu_available}")
```

---

## 1  Load and validate a pipeline

```python
from foldchain.core.dag import load_pipeline, DAGExecutor

pipeline = load_pipeline("examples/pipeline_notebook_demo.yaml")
print(f"Pipeline: {pipeline.name}  ({len(pipeline.stages)} stages)")
for s in pipeline.stages:
    deps = " -> ".join(s.depends_on) if s.depends_on else "—"
    print(f"  {s.name:12s}  tool={s.tool:12s}  depends_on={deps}")
```

Expected output:
```
Pipeline: notebook-demo  (4 stages)
  fold          tool=esmfold      depends_on=—
  dock          tool=vina         depends_on=fold
  rescore       tool=gnina        depends_on=fold, dock
  rank          tool=ranker       depends_on=rescore
```

---

## 2  Run the pipeline

```python
import uuid

run_id = f"nb_{str(uuid.uuid4())[:6]}"
print(f"Starting run: {run_id}")

executor = DAGExecutor(pipeline)   # uses work_dir from pipeline YAML
manifest = executor.run(run_id)

print(f"\nStatus: {manifest.status}")
for r in manifest.stages:
    cache_tag = " [cache hit]" if r.cache_hit else ""
    print(f"  {r.stage_name:12s}: {r.status:8s}  {r.duration_seconds:.1f}s{cache_tag}")
```

Expected output:
```
Starting run: nb_a3f7c2
Status: success
  fold        : success    0.1s
  dock        : success    0.3s [mock]
  rescore     : success    0.2s [mock]
  rank        : success    0.1s
```

---

## 3  Access outputs programmatically

```python
# Get the rank stage result
rank_result = manifest.get_stage("rank")
print("Rank outputs:", list(rank_result.outputs.keys()))

# Load ranked ligands into pandas
import pandas as pd

df = pd.read_csv(rank_result.outputs["ranked_csv"])
print(df.to_string(index=False))
```

Example output:
```
 rank        ligand_id  best_score  mean_score  n_poses
    1  staurosporine_1      -10.91      -10.23        3
    2       Roscovitine      -9.88       -9.41        3
    3          AT7519_1      -9.55       -9.12        3
```

---

## 4  RDKit analysis of docked poses

```python
try:
    from rdkit import Chem
    from rdkit.Chem import Draw, AllChem, Descriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    from IPython.display import SVG, display
    RDKIT = True
except ImportError:
    RDKIT = False
    print("RDKit not installed (pip install 'foldchain[rdkit]'). Skipping mol analysis.")

if RDKIT:
    dock_result = manifest.get_stage("dock")
    poses_sdf = dock_result.outputs.get("poses_sdf", "")

    if poses_sdf:
        suppl = Chem.SDMolSupplier(poses_sdf, removeHs=True)
        mols = [m for m in suppl if m is not None]
        print(f"Loaded {len(mols)} pose(s) from SDF")

        if mols:
            # Compute molecular properties
            props = []
            for mol in mols:
                name = mol.GetProp("_Name") if mol.HasProp("_Name") else "unknown"
                score = float(mol.GetProp("Docking_Score")) if mol.HasProp("Docking_Score") else None
                props.append({
                    "name": name,
                    "docking_score": score,
                    "MW": Descriptors.MolWt(mol),
                    "HBA": Descriptors.NumHAcceptors(mol),
                    "HBD": Descriptors.NumHDonors(mol),
                    "LogP": Descriptors.MolLogP(mol),
                    "TPSA": Descriptors.TPSA(mol),
                    "Ro5": (
                        Descriptors.MolWt(mol) <= 500
                        and Descriptors.MolLogP(mol) <= 5
                        and Descriptors.NumHDonors(mol) <= 5
                        and Descriptors.NumHAcceptors(mol) <= 10
                    ),
                })
            props_df = pd.DataFrame(props)
            print(props_df.to_string(index=False))

            # Draw the best pose
            best_mol = mols[0]
            AllChem.Compute2DCoords(best_mol)
            drawer = rdMolDraw2D.MolDraw2DSVG(400, 300)
            drawer.DrawMolecule(best_mol)
            drawer.FinishDrawing()
            display(SVG(drawer.GetDrawingText()))
```

---

## 5  Re-run with updated parameters (cache demo)

```python
import yaml

# Modify ranking parameters programmatically
with open("examples/pipeline_notebook_demo.yaml") as f:
    pipeline_data = yaml.safe_load(f)

# Change top_n for the rank stage
pipeline_data["stages"][-1]["params"]["top_n"] = 3

# Write to a temporary modified pipeline
import tempfile, os
with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as tmp:
    yaml.dump(pipeline_data, tmp)
    tmp_path = tmp.name

try:
    pipeline2 = load_pipeline(tmp_path)
    executor2 = DAGExecutor(pipeline2)
    manifest2 = executor2.run(run_id + "_v2")  # same run_id base → cache hits

    for r in manifest2.stages:
        print(f"  {r.stage_name:12s}: {r.status:8s}  cache={'✓' if r.cache_hit else '✗'}")
finally:
    os.unlink(tmp_path)
```

Expected output — fold/dock/rescore are cache hits; only rank re-runs:
```
  fold        : cached     ✓
  dock        : cached     ✓
  rescore     : cached     ✓
  rank        : success    ✗
```

---

## 6  Matplotlib dashboard

```python
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

fig = plt.figure(figsize=(14, 5))
gs = gridspec.GridSpec(1, 3, figure=fig)

# Panel 1: Score distribution
ax1 = fig.add_subplot(gs[0])
df["best_score"].plot.bar(ax=ax1, color="steelblue", width=0.7)
ax1.set_xticklabels(df["ligand_id"].str.split("_").str[0], rotation=45, ha="right", fontsize=7)
ax1.set_ylabel("Best docking score (kcal/mol)")
ax1.set_title("Ranked docking scores")

# Panel 2: Stage timing
ax2 = fig.add_subplot(gs[1])
stage_names = [r.stage_name for r in manifest.stages]
stage_times = [r.duration_seconds or 0 for r in manifest.stages]
ax2.barh(stage_names, stage_times, color=["green" if t < 1 else "orange" for t in stage_times])
ax2.set_xlabel("Duration (s)")
ax2.set_title("Stage runtimes")

# Panel 3: Lipinski property radar (if RDKit)
if RDKIT and "props_df" in dir():
    ax3 = fig.add_subplot(gs[2])
    ax3.scatter(props_df["MW"], props_df["LogP"], c=props_df["docking_score"],
                cmap="coolwarm_r", s=60)
    ax3.axvline(500, color="red", lw=0.8, ls="--", label="MW=500")
    ax3.axhline(5, color="orange", lw=0.8, ls="--", label="LogP=5")
    ax3.set_xlabel("Molecular Weight (Da)")
    ax3.set_ylabel("LogP")
    ax3.set_title("Lipinski space (colour = score)")
    ax3.legend(fontsize=7)

plt.tight_layout()
plt.savefig("docs/cookbook/notebook_dashboard.png", dpi=150, bbox_inches="tight")
plt.show()
```

---

## 7  Export results to downstream tools

```python
# Save manifest as JSON for provenance tracking
import json
with open("run_manifest.json", "w") as f:
    json.dump(manifest.model_dump(mode="json"), f, indent=2, default=str)
print("Manifest saved to run_manifest.json")

# Load into a downstream ML pipeline
features = df[["rank", "best_score", "mean_score", "n_poses"]].values
print(f"Feature matrix shape: {features.shape}")

# Connect to a database (example: SQLite)
import sqlite3
conn = sqlite3.connect("screen_results.db")
df.to_sql("ranked_ligands", conn, if_exists="replace", index=False)
conn.close()
print("Results written to screen_results.db")
```
