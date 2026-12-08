"""Build the notebook 11 derived products from the local MTG MERFISH release.

Run from the project root in the ``seaad-spatial`` env::

    PYTHONPATH=src/seaad ~/miniconda3/envs/seaad-spatial/bin/python -m cli.spatial_mtg_build

Writes ``data/derivatives/sea-ad/spatial_exploration/``.  Reads only the inputs listed in
``spatial.manifest.INPUTS`` (checksummed into ``nb11_input_manifest.csv``) and never writes
outside that directory.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatial import manifest
from spatial import measures as ms
from spatial import mtg_merfish as mm

OUT = mm.PROJECT / "data/derivatives/sea-ad/spatial_exploration"

NEIGHBOUR_GROUPS = {
    "Exc": ["Exc"], "Inh": ["Inh"], "NonN": ["NonN"],
    "L23IT": ["L2/3 IT"], "Sst": ["Sst"], "Pvalb": ["Pvalb"], "Vip": ["Vip"], "Lamp5": ["Lamp5", "Lamp5 Lhx6"],
    "Astro": ["Astrocyte"], "Micro": ["Microglia-PVM"], "Oligo": ["Oligodendrocyte"], "OPC": ["OPC"],
}


def _geometry_json(g: mm.SectionGeometry, curves: dict | None, v0: float | None) -> dict:
    def arr(a):
        return None if a is None else np.round(np.asarray(a, float), 3).tolist()
    return {
        "section": g.section, "donor": g.donor, "key": g.key,
        "selection_ring": arr(g.selection_ring), "axis": arr(g.axis),
        "layer_rings": [{"label": l, "ring": arr(r)} for l, r in g.layer_rings],
        "layer_polygons_usable": g.layer_polygons_usable,
        "depth_sign": None if np.isnan(g.depth_sign) else g.depth_sign,
        "depth_offset": None if np.isnan(g.depth_offset) else g.depth_offset,
        "v0": v0, "curves": None if curves is None else {k: arr(c) for k, c in curves.items()},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sections", nargs="*", help="restrict to these sections (debugging)")
    args = ap.parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    man, fro = manifest.write(out)
    if not man["matches_freeze"].dropna().all() or fro["failures"].sum():
        raise SystemExit("upstream frozen products do not verify; see nb11_input_manifest.csv / nb11_frozen_verification.csv")
    print(f"[{time.time() - t0:5.0f}s] manifest: {len(man)} inputs, frozen verification ok")

    cells = mm.read_cells()
    if args.sections:
        cells = cells[cells["section"].isin(args.sections)].copy()
        cells["section"] = cells["section"].cat.remove_unused_categories()
    # the release lists every cell of seven sections twice (integer + rescaled copy; see
    # mtg_merfish.transformed_copies): keep the integer copy, which carries the provider annotation
    n_copies = cells.groupby("section", observed=True)["transformed_copy"].sum().astype(int)
    n_listed = int(len(cells))
    cells = cells[~cells["transformed_copy"]].drop(columns="transformed_copy").copy()
    donors = mm.donor_table()
    geo, geo_summary = mm.match_geometry(cells)
    print(f"[{time.time() - t0:5.0f}s] {len(cells)} cells, {len(geo)} sections, geometry matched")

    qc_rows, cell_parts, pix_parts, tc_parts, nb_parts, geo_json = [], [], [], [], [], []
    for section, sec in cells.groupby("section", observed=True):
        res = ms.process_section(sec, geo[str(section)])
        cc, tc = ms.neighbourhoods(sec, res, None, NEIGHBOUR_GROUPS)
        qc_rows.append(res["qc"])
        cell_parts.append(res["cells"])
        nb_parts.append(cc.astype("float32"))
        if res["pixels"] is not None:
            res["pixels"].insert(0, "section", str(section))
            pix_parts.append(res["pixels"])
            tc.insert(0, "section", str(section))
            tc_parts.append(tc)
        geo_json.append(_geometry_json(geo[str(section)], res["curves"], res["qc"].get("v0_um")))
    print(f"[{time.time() - t0:5.0f}s] sections processed")

    qc = pd.DataFrame(qc_rows).merge(geo_summary.drop(columns=["donor", "layer_polygons_usable"]), on="section", how="left")
    targets = ms.canonical_targets(qc)
    derived = pd.concat(cell_parts).reindex(cells.index)
    nb = pd.concat(nb_parts).reindex(cells.index)
    pix = pd.concat(pix_parts, ignore_index=True)
    tc = pd.concat(tc_parts, ignore_index=True)

    knots = [f"k_{n}" for n in ms.KNOTS]
    has = derived["u"].notna().to_numpy()
    a = np.full(len(derived), np.nan)
    a[has] = ms.anchored(derived["u"].to_numpy()[has], derived[knots].to_numpy()[has], targets)
    derived["depth_anchored"] = a
    pix["depth_anchored"] = ms.anchored(pix["u"].to_numpy(), pix[knots].to_numpy(), targets)
    pix["layer_fit"] = ms.layer_of(pix["depth_anchored"].to_numpy(), targets)
    tc["depth_anchored"] = ms.anchored(tc["u"].to_numpy(), tc[knots].to_numpy(), targets)
    tc["layer_fit"] = ms.layer_of(tc["depth_anchored"].to_numpy(), targets)
    usable = qc.set_index("section")["layer_polygons_usable"]
    pix["layer_area"] = np.where(pix["section"].map(usable).fillna(False).astype(bool),
                                 pix["layer_polygon"], pix["layer_fit"])
    tc["layer_area"] = np.where(tc["section"].map(usable).fillna(False).astype(bool),
                                tc["layer_polygon"], tc["layer_fit"])

    # ---- cell table
    keep = ["row", "donor", "section", "barcode", "class_full", "cls", "subclass", "supertype", "supertype_conf",
            "layer", "selected", "depth_provider", "ndepth_provider", "volume", "n_spots", "n_genes", "x", "y"]
    ann = pd.concat([cells[keep], derived.drop(columns=knots), nb], axis=1)
    ann["layer_fit"] = pd.Series(ms.layer_of(np.nan_to_num(ann["depth_anchored"].to_numpy(), nan=-9), targets),
                                 index=ann.index).where(ann["depth_anchored"].notna())
    ann.to_parquet(out / "cells_annotated.parquet", index=False)
    pix.drop(columns=knots).to_parquet(out / "strip_support_pixels.parquet", index=False)
    tc.drop(columns=knots).to_parquet(out / "tissue_points.parquet", index=False)

    # ---- tables: layer and depth-bin counts with support areas (selected cells, strip support)
    selc = ann[ann["selected"] & ann["in_strip"].fillna(False).astype(bool)].copy()
    selc["layer"] = selc["layer"].astype(str)
    layer_counts = ms.tabulate(selc, pix[pix["layer_area"].isin(mm.LAYER_ORDER)].rename(columns={"layer_area": "layer"}),
                               ["section", "layer"], ["section", "layer"], ["cls", "subclass", "supertype"])
    layer_counts.to_csv(out / "layer_counts.csv.gz", index=False)
    edges = ms.DEPTH_EDGES
    lab = [f"{lo:.2f}" for lo in edges[:-1]]
    selc["depth_bin"] = pd.cut(selc["depth_anchored"], edges, labels=lab, right=False).astype(str)
    pix["depth_bin"] = pd.cut(pix["depth_anchored"], edges, labels=lab, right=False).astype(str)
    depth_counts = ms.tabulate(selc[selc["depth_bin"] != "nan"], pix[pix["depth_bin"] != "nan"],
                               ["section", "depth_bin"], ["section", "depth_bin"], ["cls", "subclass"])
    depth_counts.to_csv(out / "depth_counts.csv.gz", index=False)

    # ---- section-level layer areas, cortical density, QC
    la = pix[pix["layer_area"].isin(mm.LAYER_ORDER)].groupby(["section", "layer_area"]).size().unstack() \
        * ms.PIXEL_UM ** 2 / 1e6
    la.columns = [f"area_{c}_mm2" for c in la.columns]
    qc = qc.merge(la.reset_index(), on="section", how="left")
    qc = qc.merge(pd.DataFrame([mm.parse_section(s) | {"section": s} for s in qc["section"]]), on="section")
    qc["n_transformed_copies_dropped"] = qc["section"].map(n_copies).fillna(0).astype(int)
    qc.to_csv(out / "section_qc.csv", index=False)
    donors.to_csv(out / "donor_provider_metadata.csv", index=False)
    (out / "section_geometry.json").write_text(json.dumps(geo_json))
    (out / "canonical_depth.json").write_text(json.dumps({
        "knots": ms.KNOTS, "targets": np.round(targets, 4).tolist(),
        "definition": "median relative boundary position (pia 0, L6|WM 1) over sections with usable layer polygons",
        "depth_bin_edges": edges.tolist()}))
    prov = {"script": "src/seaad/cli/spatial_mtg_build.py", "seconds": round(time.time() - t0, 1),
            "n_cells": int(len(cells)), "n_rows_listed": n_listed,
            "n_transformed_copies_dropped": int(n_copies.sum()), "n_sections": int(cells["section"].nunique()),
            "neighbour_groups": NEIGHBOUR_GROUPS, "radii_um": list(ms.RADII_UM), "pixel_um": ms.PIXEL_UM,
            "lattice_um": ms.GRID_STEP_UM} | manifest.environment()
    (out / "nb11_build_provenance.json").write_text(json.dumps(prov, indent=2))
    print(f"[{time.time() - t0:5.0f}s] wrote {out}")


if __name__ == "__main__":
    main()
