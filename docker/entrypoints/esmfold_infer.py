"""
ESMFold inference entrypoint for the foldchain/esmfold Docker image.

Usage:
    python esmfold_infer.py --sequence MTEYKLVVVGAGGVGKSALTIQLIQNHFV \
                            --output /work/structure.pdb \
                            [--chunk-size 64] [--cpu]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="ESMFold structure prediction")
    parser.add_argument("--sequence", required=True, help="Amino-acid sequence (single letter)")
    parser.add_argument("--output", required=True, help="Output PDB file path")
    parser.add_argument("--chunk-size", type=int, default=64, help="ESMFold chunk size")
    parser.add_argument("--cpu", action="store_true", help="Force CPU inference")
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding
    except ImportError:
        print("ERROR: torch / transformers not installed in this environment.", file=sys.stderr)
        sys.exit(1)

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"[esmfold_infer] device={device}, chunk_size={args.chunk_size}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained("facebook/esmfold_v1")
    model = EsmForProteinFolding.from_pretrained("facebook/esmfold_v1", low_cpu_mem_usage=True)
    model = model.to(device)
    model.trunk.set_chunk_size(args.chunk_size)
    model.eval()

    with torch.no_grad():
        tok = tokenizer([args.sequence], return_tensors="pt", add_special_tokens=False)
        tok = {k: v.to(device) for k, v in tok.items()}
        output = model(**tok)

    pdb_str = model.output_to_pdb(output)[0]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(pdb_str)
    print(f"[esmfold_infer] wrote {out_path} ({len(pdb_str)} chars)", flush=True)


if __name__ == "__main__":
    main()
