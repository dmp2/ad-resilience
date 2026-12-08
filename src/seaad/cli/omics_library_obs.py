"""Library-level observation audit of the local Multiregion 2026 pseudobulk objects (notebook 09 verification).

Reads only the obs table and the per-row UMI sums of each local ``*_pseudobulked.2026-06-22.h5ad`` file; it
downloads nothing and changes no existing derivative. One output row per released pseudobulk row
(Donor ID x Brain Region x Supertype x library_prep) with the sorting stratum (``facs_population_plan``), the
library's NeuN-positive FANS fraction, the severely affected donor flag, tissue quality and the library
sequencing / chromatin-accessibility QC metrics.

    PYTHONPATH=src/seaad python -m cli.omics_library_obs        # from the project root (wsi-pipeline env)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from omics.pseudobulk_inspection import read_dataframe_column

RAW = Path("data/raw/sea-ad/multiregion_2026/pseudobulk_objects")
OUT = Path("data/derivatives/sea-ad/omics_inventory/library_obs_audit.csv.gz")
COLUMNS = [
    "Donor ID", "Brain Region", "Class", "Subclass", "Supertype", "library_prep", "sample_name", "Number of nuclei", "method",
    "facs_population_plan", "cell_prep_type", "NeuN positive fraction on FANS", "Severely Affected Donor", "Neurotypical reference",
    "RIN", "PMI", "Brain pH", "library_prep_pass_fail", "GEX_Mean_raw_reads_per_cell", "GEX_sequencing_saturation",
    "GEX_Median_UMI_counts_per_cell", "GEX_Median_genes_per_cell", "GEX_Fraction_of_transcriptomic_reads_in_cells",
    "GEX_Estimated_number_of_cells", "ATAC_TSS_enrichment_score", "ATAC_Median_high_quality_fragments_per_cell",
    "ATAC_Fraction_of_high_quality_fragments_overlapping_peaks",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _row_sums(node: h5py.Dataset | h5py.Group, n_obs: int) -> np.ndarray:
    if isinstance(node, h5py.Dataset):
        out = np.zeros(n_obs)
        for s in range(0, n_obs, 512):
            out[s:s + 512] = node[s:s + 512, :].sum(axis=1)
        return out
    indptr, data = node["indptr"][:], node["data"][:]      # CSR
    return np.add.reduceat(data, indptr[:-1]) * (np.diff(indptr) > 0)


SPATIAL = {"MERFISH MTG (2024-12-11)": Path("data/raw/sea-ad/merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad"),
           "Xenium CaH (2026-01-07)": Path("data/raw/sea-ad/xenium/CaH/CaH_Xenium.2026-01-07.h5ad")}
MARKERS = ("RBFOX3", "SNAP25", "SYT1", "MAP2", "NEFL", "NEFM", "NEFH", "ENO2", "TUBB3", "GAD1", "SLC17A7", "CUX2", "RORB")


def spatial_inventory(root: Path) -> dict:
    """Donors, cells, gene panel and obs fields of the local spatial objects (obs / var only)."""
    out = {}
    for name, rel in SPATIAL.items():
        path = root / rel
        if not path.exists():
            out[name] = {"local": False}
            continue
        with h5py.File(path, "r") as fh:
            obs, var = fh["obs"], fh["var"]
            donors = read_dataframe_column(obs, "Donor ID") if "Donor ID" in obs else np.array([])
            genes = read_dataframe_column(var, var.attrs.get("_index", "_index")).astype(str)
            vals, counts = np.unique(donors.astype(str), return_counts=True)
            out[name] = {"local": True, "file": str(rel), "bytes": path.stat().st_size, "n_cells": int(obs[list(obs.keys())[0]].shape[0])
                         if not isinstance(obs[list(obs.keys())[0]], h5py.Group) else int(obs[list(obs.keys())[0]]["codes"].shape[0]),
                         "n_genes": int(genes.shape[0]), "donors": {str(v): int(c) for v, c in zip(vals, counts)},
                         "neuronal_markers_in_panel": [g for g in MARKERS if g in set(genes)],
                         "obs_fields": sorted(k for k in obs.keys() if not k.startswith("Race")), "obsm": sorted(fh["obsm"].keys()) if "obsm" in fh else []}
    return out


def main() -> int:
    root = Path.cwd()
    inv = spatial_inventory(root)
    (root / OUT).with_name("local_spatial_inventory.json").write_text(json.dumps(inv, indent=2))
    print("spatial:", {k: (v.get("n_cells"), len(v.get("donors", {}))) for k, v in inv.items()}, flush=True)
    files = sorted((root / RAW).glob("SEAAD_*_pseudobulked.2026-06-22.h5ad"))
    if not files:
        raise SystemExit(f"no pseudobulk objects under {RAW}")
    frames, inputs = [], {}
    for path in files:
        lineage = path.name.split("_")[1]
        with h5py.File(path, "r") as fh:
            obs = fh["obs"]
            present = [c for c in COLUMNS if c in obs]
            df = pd.DataFrame({c: read_dataframe_column(obs, c) for c in present})
            df["total_umi"] = _row_sums(fh["X"], df.shape[0])
        df.insert(0, "lineage", lineage)
        frames.append(df)
        inputs[str(path.relative_to(root))] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
        print(f"{lineage}: {df.shape[0]} rows, {df['Donor ID'].nunique()} donors", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(root / OUT, index=False, compression="gzip")
    prov = {"script": "src/seaad/cli/omics_library_obs.py", "inputs": inputs, "rows": int(out.shape[0]),
            "note": "obs + per-row UMI sums only; no download; not an absolute transcriptional calibration"}
    (root / OUT).with_name("library_obs_audit_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"wrote {OUT} ({out.shape[0]} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
