"""Bounded native-data pilot for two MTG MERFISH sections (Notebook 11 extension, 2026-12-08).

Sections (exact identifiers verified against the h5ad ``Specimen Barcode`` and the bucket listing):

    H21.33.031.CX24.MTG.02.007.1.01.02  barcode 1296510477  dense, well-laminated tissue
    H21.33.025.CX26.MTG.02.007.4.01.04  barcode 1218552020  widespread observed sparsity (flagged in NB11)
    H21.33.013.Cx24.MTG.02.007.1.06     barcode 1116997297  superficial density/yield anomaly (transcripts only;
                                                            0.19 GB; no image windows, by decision 2026-12-08)

Acquired (all recorded in data/raw/sea-ad/merfish/MTG_native/<donor>/<barcode>/acquisition_manifest.json):
  * the whole cellpose-detected_transcripts.csv of each (0.62 and 1.02 GB; stored gzip, sha256 of the original);
  * DAPI and PolyT image *windows* by HTTP byte range (each window row = one range; the 17-28 GB images are not
    downloaded): a coarse overview (every 512th px), one 1-mm window (every 4th px) and one 250-µm window (full
    resolution, 0.108 µm/px) per section, all inside the provider column.

Writes data/derivatives/sea-ad/spatial_exploration/native_pilot/:
  image_transform.json        pixel = s * µm + t per section (scale fixed by three native-resolution windows)
  section_summary.csv         transcripts, unassigned / blank shares, segmented cells, cells kept by the h5ad
  fov_summary.csv             per imaging field: transcripts, unassigned share, blank share, centre
  segmented_cells.parquet     every cellpose cell: centroid, transcripts, blanks, kept (>= the h5ad's cells), h5ad row
  windows/<donor>_<channel>_<name>.npz   native uint16 pixels + pixel and µm bounds
  window_transcripts.parquet  transcripts inside the windows (gene, µm position, cell id, assigned)
  asset_inventory.csv         every MTG object in the bucket (listing), with the h5ad section of its barcode
  transcript_gene_bins.parquet  the same 50-µm bins for a few reference genes and all blanks pooled ("Blank"),
                              assigned (to any segmented object) and unassigned counted separately
  transcript_bins.parquet     50-µm bins over the whole section: all / unassigned / blank transcripts and transcripts
                              in segmented cells the h5ad kept or dropped (bin origin = floor(min / 50) * 50)

    PYTHONPATH=src/seaad python -m cli.spatial_mtg_native_pilot [--skip-fetch] [--tables-only]

--tables-only recomputes the transcript-derived tables without reading any image bytes (image_transform.json and
windows/ are left as they are).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from spatial import mtg_merfish as mm, native as nv

OUT = mm.PROJECT / "data/derivatives/sea-ad/spatial_exploration/native_pilot"
BUILD = mm.PROJECT / "data/derivatives/sea-ad/spatial_exploration"
PILOT = [("H21.33.031", "1296510477", "H21.33.031.CX24.MTG.02.007.1.01.02"),
         ("H21.33.025", "1218552020", "H21.33.025.CX26.MTG.02.007.4.01.04"),
         ("H21.33.013", "1116997297", "H21.33.013.Cx24.MTG.02.007.1.06")]
IMAGES = {"H21.33.031", "H21.33.025"}          # sections whose DAPI/PolyT windows are read (byte ranges only)
REF_GENES = ["RBFOX3", "SATB2", "CUX2", "RORB", "FEZF2", "GAD2", "SLC32A1", "ETNPPL", "MOG", "CD74", "GRIN2A", "DCLK1"]
MAX_TRANSCRIPT_BYTES = 1_100_000_000
BIN_UM = 50.0
CHANNELS = ("DAPI_Max.tif", "PolyT_Max.tif")


def window_centres(cells: pd.DataFrame, section: str) -> dict[str, tuple[float, float, float, int]]:
    """(centre x, centre y, half-width µm, pixel step) of the 1-mm and 250-µm windows, inside the column."""
    d = cells[(cells["section"] == section) & cells["selected"]]
    mid = d[d["depth_anchored"].between(0.25, 0.65)][["x", "y"]].median()
    l23 = d[d["layer"].astype(str) == "L2/3"][["x", "y"]].median()
    return {"column_1mm": (float(mid["x"]), float(mid["y"]), 500.0, 4),
            "L23_250um": (float(l23["x"]), float(l23["y"]), 125.0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-fetch", action="store_true", help="use transcript tables already acquired")
    ap.add_argument("--tables-only", action="store_true", help="transcript-derived tables only; no image reads")
    args = ap.parse_args()
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(BUILD / "cells_annotated.parquet",
                            columns=["row", "section", "barcode", "x", "y", "selected", "layer", "depth_anchored", "n_spots"])
    inv = nv.list_keys("middle-temporal-gyrus/")
    parts = inv["key"].str.split("/", expand=True)
    inv["donor"], inv["specimen_barcode"], inv["file"] = parts[1], parts[2], parts[3]
    sec_of = cells.drop_duplicates("section").assign(specimen_barcode=lambda d: d["barcode"].astype(str))
    inv = inv.merge(sec_of[["specimen_barcode", "section"]], on="specimen_barcode", how="left")
    inv.to_csv(OUT / "asset_inventory.csv", index=False)
    transforms, summ, fovs, segs, wtx, bins, gbins = {}, [], [], [], [], [], []
    if args.tables_only and (OUT / "image_transform.json").exists():
        transforms = json.loads((OUT / "image_transform.json").read_text())
    for donor, bc, section in PILOT:
        local = nv.local_dir(donor, bc) / (nv.TRANSCRIPTS + ".gz")
        if not (args.skip_fetch and local.exists()):
            nv.fetch_transcripts(donor, bc, MAX_TRANSCRIPT_BYTES)
        tx = nv.read_transcripts(donor, bc)
        tx["blank"] = tx["gene"].astype(str).str.startswith("Blank")
        tx["assigned"] = tx["cell_id"] != -1

        # ---- segmented cells and their correspondence with the h5ad cells (position + count)
        a = tx[tx["assigned"]]
        seg = a.groupby("cell_id").agg(x=("global_x", "mean"), y=("global_y", "mean"), n_tx=("gene", "size"),
                                       n_blank=("blank", "sum")).reset_index()
        h = cells[cells["section"] == section]
        d, i = cKDTree(seg[["x", "y"]].to_numpy()).query(h[["x", "y"]].to_numpy())
        match = pd.DataFrame({"seg_index": i, "dist_um": d, "row": h["row"].to_numpy(), "n_spots": h["n_spots"].to_numpy()})
        match = match[(match["dist_um"] < 5) & np.isclose(match["n_spots"], seg["n_tx"].to_numpy()[match["seg_index"]])]
        match = match.sort_values("dist_um").drop_duplicates("seg_index")
        seg["h5ad_row"] = pd.Series(match["row"].to_numpy(), index=match["seg_index"].to_numpy()).reindex(seg.index)
        seg["kept"] = seg["h5ad_row"].notna()
        seg.insert(0, "section", section)
        segs.append(seg)

        fov = tx.groupby("fov").agg(n_tx=("gene", "size"), unassigned=("assigned", lambda s: 1 - s.mean()),
                                    blank_share=("blank", "mean"), x=("global_x", "median"), y=("global_y", "median"))
        fovs.append(fov.reset_index().assign(section=section))
        summ.append({
            "section": section, "donor": donor, "specimen_barcode": bc, "transcripts": len(tx),
            "unassigned_share": 1 - tx["assigned"].mean(), "blank_share": tx["blank"].mean(),
            "blank_share_assigned": tx.loc[tx["assigned"], "blank"].mean(),
            "blank_share_unassigned": tx.loc[~tx["assigned"], "blank"].mean(),
            "segmented_cells": len(seg), "segmented_cells_kept": int(seg["kept"].sum()),
            "h5ad_cells": len(h), "h5ad_cells_matched": int(match["row"].nunique()),
            "share_transcripts_in_kept_cells": seg.loc[seg["kept"], "n_tx"].sum() / len(tx),
            "share_transcripts_in_dropped_cells": seg.loc[~seg["kept"], "n_tx"].sum() / len(tx),
            "median_tx_kept": seg.loc[seg["kept"], "n_tx"].median(), "median_tx_dropped": seg.loc[~seg["kept"], "n_tx"].median(),
            "min_tx_kept": seg.loc[seg["kept"], "n_tx"].min(), "fovs": tx["fov"].nunique()})

        # ---- whole-section 50-µm bins (assigned and unassigned kept separate)
        kept_ids = set(seg.loc[seg["kept"], "cell_id"])
        ix = np.floor(tx["global_x"].to_numpy() / BIN_UM).astype(int)
        iy = np.floor(tx["global_y"].to_numpy() / BIN_UM).astype(int)
        in_kept = tx["cell_id"].isin(kept_ids).to_numpy()
        b = pd.DataFrame({"ix": ix, "iy": iy, "n_all": 1, "n_unassigned": (~tx["assigned"]).to_numpy().astype(int),
                          "n_blank": tx["blank"].to_numpy().astype(int), "n_in_kept": in_kept.astype(int),
                          "n_in_dropped": (tx["assigned"].to_numpy() & ~in_kept).astype(int)})
        b = b.groupby(["ix", "iy"], as_index=False).sum()
        b["x_um"], b["y_um"] = (b["ix"] + 0.5) * BIN_UM, (b["iy"] + 0.5) * BIN_UM
        bins.append(b.assign(section=section))
        gname = np.where(tx["blank"], "Blank", tx["gene"].astype(str))
        sel = np.isin(gname, REF_GENES + ["Blank"])
        gb = pd.DataFrame({"ix": ix[sel], "iy": iy[sel], "gene": gname[sel], "n": 1,
                           "n_unassigned": (~tx["assigned"]).to_numpy()[sel].astype(int)})
        gbins.append(gb.groupby(["ix", "iy", "gene"], as_index=False).sum().assign(section=section))
        if args.tables_only or donor not in IMAGES:
            for name, (cx, cy, half, step) in window_centres(cells, section).items():
                inw = tx[tx["global_x"].between(cx - half, cx + half) & tx["global_y"].between(cy - half, cy + half)]
                wtx.append(inw.assign(section=section, window=name, gene=inw["gene"].astype(str)))
            print(f"{section}: tables done", flush=True)
            continue

        # ---- image transform: coarse overview -> three native-resolution windows (DAPI)
        k = nv.key(donor, bc, "DAPI_Max.tif")
        lay = nv.tiff_layout(k)
        ov, nb_ov = nv.read_window(k, lay, 0, 0, lay["width"], lay["height"], step=512)
        coarse = nv.estimate_image_transform(ov, 512, tx)
        H, xe, ye = np.histogram2d(tx["global_x"], tx["global_y"], bins=40)
        order = np.argsort(H.ravel())[::-1]
        cand = [((xe[p] + xe[p + 1]) / 2, (ye[q] + ye[q + 1]) / 2) for p, q in zip(*np.unravel_index(order[:400], H.shape))]
        pick = [cand[0]]
        for c_ in cand:
            if len(pick) < 3 and all(np.hypot(c_[0] - p[0], c_[1] - p[1]) > 3000 for p in pick):
                pick.append(c_)
        g0 = {"scale_px_per_um": 9.259, "tx_px": coarse["tx_px"], "ty_px": coarse["ty_px"]}
        r1 = nv.refine_transform(k, lay, tx, g0, pick, half_um=150, step=8, search_um=250)
        r2 = nv.refine_transform(k, lay, tx, r1, pick, half_um=120, step=2, search_um=30)
        T = {"scale_px_per_um": r2["scale_px_per_um"], "tx_px": r2["tx_px"], "ty_px": r2["ty_px"],
             "coarse": coarse, "refine_windows": r2["windows"], "layout": lay}
        transforms[section] = T
        np.savez_compressed(OUT / "windows" / f"{donor}_DAPI_overview.npz", pixels=ov, step=512, x0_px=0, y0_px=0)
        nv.record(donor, bc, {"local": f"derivatives native_pilot/windows/{donor}_DAPI_overview.npz", "key": k,
                              "kind": "byte-range window (every 512th row/col)", "bytes_received": nb_ov})
        nv.record(donor, bc, {"local": f"transform refinement windows ({k})", "key": k, "kind": "byte-range windows",
                              "bytes_received": r1["bytes_read"] + r2["bytes_read"]})

        # ---- pilot windows (DAPI + PolyT)
        s, tpx, tpy = T["scale_px_per_um"], T["tx_px"], T["ty_px"]
        for name, (cx, cy, half, step) in window_centres(cells, section).items():
            x0, y0, w = int((cx - half) * s + tpx), int((cy - half) * s + tpy), int(2 * half * s)
            for ch in CHANNELS:
                kc = nv.key(donor, bc, ch)
                img, nb = nv.read_window(kc, nv.tiff_layout(kc), x0, y0, w, w, step=step)
                np.savez_compressed(OUT / "windows" / f"{donor}_{ch.split('_')[0]}_{name}.npz", pixels=img, step=step,
                                    x0_px=x0, y0_px=y0, um_bounds=[cx - half, cy - half, cx + half, cy + half])
                nv.record(donor, bc, {"local": f"derivatives native_pilot/windows/{donor}_{ch.split('_')[0]}_{name}.npz",
                                      "key": kc, "kind": f"byte-range window {w}x{w} px, step {step}",
                                      "pixel_bounds": [x0, y0, x0 + w, y0 + w], "bytes_received": nb})
            inw = tx[tx["global_x"].between(cx - half, cx + half) & tx["global_y"].between(cy - half, cy + half)]
            wtx.append(inw.assign(section=section, window=name, gene=inw["gene"].astype(str)))
        print(f"{section}: done", flush=True)

    pd.DataFrame(summ).to_csv(OUT / "section_summary.csv", index=False)
    pd.concat(fovs).to_csv(OUT / "fov_summary.csv", index=False)
    pd.concat(segs).to_parquet(OUT / "segmented_cells.parquet", index=False)
    pd.concat(wtx).to_parquet(OUT / "window_transcripts.parquet", index=False)
    pd.concat(bins).to_parquet(OUT / "transcript_bins.parquet", index=False)
    pd.concat(gbins).to_parquet(OUT / "transcript_gene_bins.parquet", index=False)
    if not args.tables_only:
        (OUT / "image_transform.json").write_text(json.dumps(transforms, indent=1, default=float))


if __name__ == "__main__":
    main()
