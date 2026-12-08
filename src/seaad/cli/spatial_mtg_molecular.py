"""Molecular products of the MTG MERFISH release for the Notebook 11 extension (2026-12-08).

Reads the release h5ad (raw, never modified) and the spatial build products (cells_annotated.parquet,
layer_counts.csv.gz, depth_counts.csv.gz). Writes to data/derivatives/sea-ad/spatial_exploration/molecular/:

feature_panel_audit.csv      the 180 features: gene or blank barcode, column-cell detection, mean spots per cell,
                             subclass of highest mean, specificity (tau), class means, programme memberships and the
                             showcase category of the genes used in the notebook figures
programme_panel_coverage.csv every notebook 07-10 programme, glial signature and descriptive GO process: members,
                             members on the panel
cell_totals.parquet          every primary cell (transformed copies excluded): gene-assigned spots, blank spots,
                             distinct genes detected, and the spots of the showcase genes
column_cell_counts.parquet   provider-column cells inside the strip support: spots of all 140 genes + blank spots
layer_gene_sums.parquet      (section, provider layer, subclass): cells and summed spots of every feature, on exactly the
                             cell set of layer_counts.csv.gz (so its area column is the matching support)
depth_gene_sums.parquet      (section, anchored-depth bin, subclass): the same on the depth_counts.csv.gz cell set

    PYTHONPATH=src/seaad python -m cli.spatial_mtg_molecular     # seaad-spatial env, from the project root
"""
from __future__ import annotations

import json
import time

import h5py
import numpy as np
import pandas as pd

from spatial import manifest, measures as ms, molecular as mo
from spatial.mtg_merfish import MTG_H5AD, PROJECT

BUILD = PROJECT / "data/derivatives/sea-ad/spatial_exploration"
OUT = BUILD / "molecular"

#: genes shown in the notebook figures, by what they let us look at (chosen from the panel audit)
SHOWCASE = {
    "RBFOX3": "neuronal identity (NeuN gene; pan-neuronal)",
    "SATB2": "excitatory identity",
    "CUX2": "upper-layer IT identity",
    "RORB": "L4 IT identity",
    "FEZF2": "deep-layer (L5 ET / L6) identity",
    "GAD2": "inhibitory identity (GABA synthesis)",
    "SLC32A1": "inhibitory identity (vesicular GABA transporter)",
    "LHX6": "MGE-derived interneuron identity",
    "PVALB": "fast-spiking interneuron marker",
    "VIP": "CGE-derived interneuron marker",
    "NPY": "neuropeptide (Sst Chodl / Sst)",
    "ETNPPL": "astrocyte identity",
    "SLC14A1": "astrocyte identity (urea transporter)",
    "MOG": "oligodendrocyte / myelin identity",
    "TNR": "OPC identity (tenascin-R; perineuronal net component)",
    "CD74": "microglia: MHC-II invariant chain (immune activation)",
    "ID3": "endothelial / vascular",
    "DCN": "VLMC / perivascular fibroblast",
    "GRIN2A": "synaptic: NMDA receptor 2A subunit",
    "CLSTN2": "synaptic adhesion (calsyntenin-2)",
    "HCN1": "excitability: HCN channel (dendritic)",
    "DCLK1": "structural: microtubule-associated kinase",
    "SORCS1": "maintenance-related: VPS10P receptor (APP trafficking)",
    "PDE4B": "glial signalling (cAMP; inflammatory)",
}


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    fro = manifest.verify_frozen()
    if fro["failures"].sum():
        raise SystemExit("upstream frozen products do not verify")
    ft = mo.feature_table()
    gene_mask = (ft["kind"] == "gene").to_numpy()
    genes = ft.loc[gene_mask, "feature"].tolist()
    blanks = ft.loc[~gene_mask, "feature"].tolist()
    show_idx = ft.set_index("feature").loc[list(SHOWCASE), "column"].to_numpy()

    ann = pd.read_parquet(BUILD / "cells_annotated.parquet",
                          columns=["row", "section", "subclass", "cls", "layer", "selected", "in_strip",
                                   "depth_anchored"])
    ann = ann.sort_values("row").reset_index(drop=True)
    rows = ann["row"].to_numpy()
    col = (ann["selected"] & ann["in_strip"].fillna(False).astype(bool)).to_numpy()

    # ---- one pass over X (dense gzip, 200k-row chunks): totals for every primary cell, all genes for the column
    totals = np.zeros((len(rows), 3), np.float32)
    show = np.zeros((len(rows), len(show_idx)), np.float32)
    colX = np.zeros((int(col.sum()), len(ft)), np.float32)
    pos_col = 0
    with h5py.File(MTG_H5AD, "r") as f:
        X = f["X"]
        for lo in range(0, X.shape[0], 200_000):
            hi = min(lo + 200_000, X.shape[0])
            k = np.flatnonzero((rows >= lo) & (rows < hi))
            if not len(k):
                continue
            block = X[lo:hi][rows[k] - lo].astype(np.float32)
            totals[k, 0] = block[:, gene_mask].sum(1)
            totals[k, 1] = block[:, ~gene_mask].sum(1)
            totals[k, 2] = (block[:, gene_mask] > 0).sum(1)
            show[k] = block[:, show_idx]
            kc = col[k]
            colX[pos_col:pos_col + kc.sum()] = block[kc]
            pos_col += int(kc.sum())
            print(f"[{time.time() - t0:5.0f}s] rows {hi:,}", flush=True)

    ct = pd.DataFrame({"row": rows, "gene_spots": totals[:, 0], "blank_spots": totals[:, 1],
                       "genes_detected_n": totals[:, 2].astype(np.int16)})
    for j, g in enumerate(SHOWCASE):
        ct[g] = show[:, j]
    ct.to_parquet(OUT / "cell_totals.parquet", index=False)

    colrows = rows[col]
    cc = pd.DataFrame(colX[:, gene_mask], columns=genes)
    cc.insert(0, "row", colrows)
    cc["blank_spots"] = colX[:, ~gene_mask].sum(1)
    cc.to_parquet(OUT / "column_cell_counts.parquet", index=False)

    # ---- summed spots on the cell sets of layer_counts / depth_counts
    cells = ann[col].reset_index(drop=True)
    feat = pd.DataFrame(colX, columns=ft["feature"].tolist())
    feat["blank_total"] = colX[:, ~gene_mask].sum(1)
    feat["gene_total"] = colX[:, gene_mask].sum(1)
    base = pd.concat([cells[["section", "subclass", "cls", "layer", "depth_anchored"]], feat], axis=1)
    base["layer"] = base["layer"].astype(str)
    edges = ms.DEPTH_EDGES
    lab = [f"{lo:.2f}" for lo in edges[:-1]]
    base["depth_bin"] = pd.cut(base["depth_anchored"], edges, labels=lab, right=False).astype(str)
    sum_cols = ft["feature"].tolist() + ["blank_total", "gene_total"]
    for key, name in (("layer", "layer_gene_sums.parquet"), ("depth_bin", "depth_gene_sums.parquet")):
        b = base if key == "layer" else base[base["depth_bin"] != "nan"]
        g = b.groupby(["section", key, "subclass", "cls"], observed=True)
        out = g[sum_cols].sum()
        out.insert(0, "n_cells", g.size())
        out.reset_index().to_parquet(OUT / name, index=False)

    # ---- panel audit
    G = colX[:, gene_mask]
    means = mo.group_means(G, cells["subclass"].astype(str).to_numpy(), genes)
    cmeans = mo.group_means(G, cells["cls"].astype(str).to_numpy(), genes)
    sets = mo.programme_sets()
    member = sets[sets["gene"].isin(genes)].groupby("gene")["programme"].agg(lambda s: "; ".join(sorted(set(s))))
    audit = ft.copy()
    stats = pd.DataFrame({"detection_fraction": (colX > 0).mean(0), "mean_spots_per_cell": colX.mean(0),
                          "total_spots_column": colX.sum(0)}, index=ft["feature"])
    audit = audit.join(stats, on="feature")
    audit["top_subclass"] = audit["feature"].map(means.idxmax())
    audit["top_subclass_mean"] = audit["feature"].map(means.max())
    audit["tau_subclass"] = audit["feature"].map(mo.tau(means))
    for c_ in cmeans.index:
        audit[f"mean_{c_}"] = audit["feature"].map(cmeans.loc[c_])
    audit["programmes"] = audit["feature"].map(member).fillna("")
    audit["showcase"] = audit["feature"].map(SHOWCASE).fillna("")
    audit.to_csv(OUT / "feature_panel_audit.csv", index=False)
    mo.programme_coverage(genes, sets).to_csv(OUT / "programme_panel_coverage.csv", index=False)
    means.to_csv(OUT / "subclass_mean_spots.csv")

    prov = {"script": "src/seaad/cli/spatial_mtg_molecular.py", "seconds": round(time.time() - t0, 1),
            "n_primary_cells": int(len(rows)), "n_column_cells": int(col.sum()), "n_genes": len(genes),
            "n_blanks": len(blanks), "showcase": SHOWCASE,
            "column_cell_set": "selected & in_strip (the cell set of layer_counts / depth_counts)"} | manifest.environment()
    (OUT / "molecular_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[{time.time() - t0:5.0f}s] wrote {OUT}")


if __name__ == "__main__":
    main()
