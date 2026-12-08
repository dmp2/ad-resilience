"""Gene-level resolution of two notebook 10 programme observations (Stage 10D, Observation 10a).

Scope
-----
Bounded follow-up of one Stage 10C observation: respiratory-chain complex assembly
(GOBP_MITOCHONDRIAL_RESPIRATORY_CHAIN_COMPLEX_ASSEMBLY, which contains five mitochondrially encoded MT-ND genes)
rose with pathology at fixed recovered yield in L2/3 IT and EC IT. Chaperone-mediated protein folding is the small
comparison programme (no MT-encoded genes). Reads only the LOCAL Multiregion 2026 pseudobulk objects of the three
populations Stage 10C modelled (L2/3 IT, EC IT, Sub-CA1); downloads nothing, reads no cognitive, pathological or
anatomical variable and changes no existing derivative. Writes to ``data/derivatives/sea-ad/cellular_specialization/final_10d``.

Products
--------
``focal_gene_library_umis.csv.gz``
    one row per released library row (all regions): nuclei, total UMIs, mitochondrially encoded UMIs (all ``MT-``
    genes) and the UMIs of every gene of the two focal sets present in the release. Summing reproduces the
    notebook 10 ``supertype_library_programs.csv.gz`` programme UMIs exactly (checked here).

``focal_relative_scores.csv.gz``
    donor x region x supertype relative scores with the notebook 07 / 10 pipeline unchanged (TMM within population
    across every row with >= 20 nuclei, log2-CPM prior 2, per-gene z, detectability >= 10% of rows, 25 abundance x
    detection matched background draws), for these variants:

    =====================  ==========================================  =========================================
    variant                normalization (TMM, CPM, z, background pool) programme genes
    =====================  ==========================================  =========================================
    released               all genes (as notebook 10)                   the released set
    without_mt             all genes                                    the set minus MT-encoded genes
    nuclear_norm           MT-encoded genes removed from the matrix     the set minus MT-encoded genes
    mt_only (diagnostic)   all genes                                    the MT-encoded members only
    =====================  ==========================================  =========================================

    The raw score of ``released`` must equal notebook 10's raw score (deterministic; checked). Background draws use
    a fixed per-(population, programme, variant) seed, so variants share one background construction but do not
    reproduce notebook 10's draws (those depended on the order of every earlier draw); the competitive scores are
    therefore compared with notebook 10's by correlation, recorded in the provenance.

``focal_gene_z.csv.gz``
    per-gene z (released and nuclear normalization) and log2-CPM of every focal gene, for the rows of the region
    Stage 10C modelled for each population (MTG, MEC, HIP).

``focal_gene_definitions.csv``
    gene membership, MT-encoded flag, release presence, detectability under both normalizations.

    PYTHONPATH=src/seaad python -m cli.omics_focal_programme_genes     # from the project root (wsi-pipeline env)
"""
from __future__ import annotations

import csv
import gzip
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from omics import molecular_features as mf
from omics.pseudobulk_inspection import read_dataframe_column

OUTPUT_RELATIVE = Path("data/derivatives/sea-ad/cellular_specialization/final_10d")
SEED = 20261210
FOCAL = {"resp_chain_assembly": "GOBP_MITOCHONDRIAL_RESPIRATORY_CHAIN_COMPLEX_ASSEMBLY",
         "chaperone_folding": "GOBP_CHAPERONE_MEDIATED_PROTEIN_FOLDING"}
#: population -> (raw object stem, region Stage 10C modelled)
POPULATIONS = {"L2/3 IT": ("L23-IT", "MTG"), "EC IT": ("EC-IT", "MEC"), "Sub-CA1": ("Sub-CA1", "HIP")}
OBS = ("Donor ID", "Brain Region", "Supertype", "library_prep", "method")


def _norm(counts: np.ndarray) -> dict[str, np.ndarray]:
    """The notebook 07 normalization exactly as in molecular_features.score_population."""
    f, lib, ref = mf.tmm_normalize(counts)
    eff = lib * f
    lcpm = mf.log_cpm(counts, eff)
    cpm = counts / eff[:, None] * 1e6
    detection = (counts > 0).mean(axis=0)
    eligible = np.flatnonzero(detection >= mf.DETECTION_FRACTION)
    mu = lcpm[:, eligible].mean(axis=0)
    sd = lcpm[:, eligible].std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    z = np.full(lcpm.shape, np.nan)
    z[:, eligible] = (lcpm[:, eligible] - mu) / sd
    return {"lcpm": lcpm, "z": z, "detection": detection, "eligible": eligible, "mean_cpm": cpm.mean(axis=0), "sd": sd,
            "reference_row": np.array([ref])}


def _usable(cols: list[int], nz: dict[str, np.ndarray]) -> list[int]:
    """score_population's gene filter: detectable and finite SD."""
    el = nz["eligible"]
    return [c for c in cols if nz["detection"][c] >= mf.DETECTION_FRACTION and np.isfinite(nz["sd"][np.searchsorted(el, c)])]


def _score(cols: list[int], nz: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    draws, summary = mf.draw_matched_background(cols, nz["eligible"], nz["mean_cpm"], nz["detection"], n_draws=mf.BACKGROUND_DRAWS,
                                                rng=rng, n_abundance_bins=mf.BACKGROUND_ABUNDANCE_BINS,
                                                n_detection_bins=mf.BACKGROUND_DETECTION_BINS)
    raw = np.nanmean(nz["z"][:, cols], axis=1)
    bg = np.mean([np.nanmean(nz["z"][:, d], axis=1) for d in draws], axis=0)
    return raw, bg, summary


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _released(root: Path, name: str) -> dict[tuple, dict[str, str]]:
    with gzip.open(root / "data/derivatives/sea-ad/cellular_specialization" / name, "rt") as fh:
        return {(r["population"], r["donor_id"], r["brain_region"], r["supertype"], r.get("pathway", r.get("library_prep"))): r
                for r in csv.DictReader(fh) if r["population"] in POPULATIONS}


def build(root: Path) -> dict[str, Any]:
    out_dir = root / OUTPUT_RELATIVE
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = mf.read_gmt([root / mf.MSIGDB_RELATIVE / g for g in mf.GMT_FILES])
    rel_released = _released(root, "supertype_relative_scores.csv.gz")
    lib_released = _released(root, "supertype_library_programs.csv.gz")
    inputs: dict[str, str] = {}
    lib_rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    gene_z: list[dict[str, Any]] = []
    defs: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}
    for pi, (pop, (stem, region)) in enumerate(POPULATIONS.items()):
        path = next((root / mf.RAW_PSEUDOBULK).glob(f"SEAAD_{stem}_*_pseudobulked.2026-06-22.h5ad"))
        inputs[str(path.relative_to(root))] = mf.sha256_file(path)
        print(f"[{pop}] {path.name}", flush=True)
        with h5py.File(path, "r") as fh:
            o = {k: np.asarray(read_dataframe_column(fh["obs"], k)).astype(str) for k in OBS}
            o["nuclei"] = np.asarray(read_dataframe_column(fh["obs"], "Number of nuclei")).astype(float)
            genes = np.asarray(read_dataframe_column(fh["var"], fh["var"].attrs.get("_index", "_index"))).astype(str)
            X = np.asarray(fh["X"][:, :], dtype=np.float64)
        col = {g: i for i, g in enumerate(genes)}
        mt = np.flatnonzero(np.char.startswith(genes, "MT-"))
        focal_cols = {p: sorted({col[g] for g in sets[m] if g in col}) for p, m in FOCAL.items()}
        union = sorted(set().union(*focal_cols.values()))
        # 1. library rows: totals, MT-encoded UMIs and every focal gene
        n = X.shape[0]
        tot = X.sum(axis=1); mtu = X[:, mt].sum(axis=1)
        dev = 0.0
        for j in range(n):
            row = {"population": pop, "donor_id": o["Donor ID"][j], "brain_region": o["Brain Region"][j], "supertype": o["Supertype"][j],
                   "library_prep": o["library_prep"][j], "method": o["method"][j], "n_nuclei": int(o["nuclei"][j]),
                   "total_umi": float(tot[j]), "mt_umi": float(mtu[j])}
            for p, cs in focal_cols.items():
                row[f"umi_{p}"] = float(X[j, cs].sum())
            for c in union:
                row[f"g_{genes[c]}"] = float(X[j, c])
            ref = lib_released[(pop, row["donor_id"], row["brain_region"], row["supertype"], row["library_prep"])]
            for p in FOCAL:
                dev = max(dev, abs(row[f"umi_{p}"] - float(ref[f"umi_{p}"])))
            dev = max(dev, abs(row["mt_umi"] - float(ref["mt_umi"])), abs(row["total_umi"] - float(ref["total_umi"])))
            lib_rows.append(row)
        checks[f"{pop}: max |library UMI - notebook 10|"] = dev
        # 2. donor x region x supertype grain (libraries summed), rows with >= 20 nuclei, as notebook 10
        keys = sorted(set(zip(o["Donor ID"], o["Brain Region"], o["Supertype"])))
        pos = {k: i for i, k in enumerate(keys)}
        C = np.zeros((len(keys), genes.shape[0])); nn = np.zeros(len(keys))
        for j in range(n):
            i = pos[(o["Donor ID"][j], o["Brain Region"][j], o["Supertype"][j])]
            C[i] += X[j]; nn[i] += o["nuclei"][j]
        del X
        ok = nn >= mf.MIN_NUCLEI
        C = C[ok]; keys = [k for k, b in zip(keys, ok) if b]
        nz_all = _norm(C)
        keep_nuc = np.setdiff1d(np.arange(genes.shape[0]), mt)
        nz_nuc = _norm(C[:, keep_nuc])
        nuc_index = {c: i for i, c in enumerate(keep_nuc)}            # all-gene column -> nuclear-matrix column
        for p, m in FOCAL.items():
            cs = focal_cols[p]
            mt_members = [c for c in cs if genes[c].startswith("MT-")]
            variants = {"released": (nz_all, _usable(cs, nz_all), None),
                        "without_mt": (nz_all, _usable([c for c in cs if c not in mt_members], nz_all), None),
                        "nuclear_norm": (nz_nuc, _usable([nuc_index[c] for c in cs if c not in mt_members], nz_nuc), None),
                        "mt_only": (nz_all, _usable(mt_members, nz_all), "diagnostic: fewer than 10 genes")}
            for vi, (v, (nz, cols, note)) in enumerate(variants.items()):
                if not cols:
                    continue
                rng = np.random.default_rng([SEED, pi, list(FOCAL).index(p), vi])
                raw, bg, summary = _score(cols, nz, rng)
                for k, a, b in zip(keys, raw, bg):
                    scores.append({"population": pop, "donor_id": k[0], "brain_region": k[1], "supertype": k[2], "pathway": p, "variant": v,
                                   "raw_score": a, "background_score": b, "competitive_score": a - b, "n_genes_used": len(cols),
                                   "note": note or ""})
            # reproduction of notebook 10's deterministic raw score, and agreement of the redrawn competitive score
            ra = [(float(rel_released[(pop, *k, p)]["raw_score"]), s["raw_score"], float(rel_released[(pop, *k, p)]["competitive_score"]), s["competitive_score"])
                  for k, s in zip(keys, [s for s in scores if s["population"] == pop and s["pathway"] == p and s["variant"] == "released"])
                  if (pop, *k, p) in rel_released]
            ra = np.array(ra)
            checks[f"{pop} {p}: rows compared"] = int(ra.shape[0])
            checks[f"{pop} {p}: max |raw - notebook 10 raw|"] = float(np.nanmax(np.abs(ra[:, 0] - ra[:, 1])))
            checks[f"{pop} {p}: r(competitive, notebook 10 competitive)"] = float(np.corrcoef(ra[:, 2], ra[:, 3])[0, 1])
            for c in cs:
                g = genes[c]
                defs.append({"population": pop, "pathway": p, "gene_symbol": g, "mt_encoded": g.startswith("MT-"),
                             "detectable_released": bool(nz_all["detection"][c] >= mf.DETECTION_FRACTION),
                             "detectable_nuclear_norm": bool(c in nuc_index and nz_nuc["detection"][nuc_index[c]] >= mf.DETECTION_FRACTION),
                             "mean_cpm_released": float(nz_all["mean_cpm"][c])})
            for g in sets[m]:
                if g not in col:
                    defs.append({"population": pop, "pathway": p, "gene_symbol": g, "mt_encoded": g.startswith("MT-"),
                                 "detectable_released": False, "detectable_nuclear_norm": False, "mean_cpm_released": float("nan")})
        # 3. per-gene z and log-CPM in the modelled region
        for i, k in enumerate(keys):
            if k[1] != region:
                continue
            for c in union:
                ci = nuc_index.get(c)
                gene_z.append({"population": pop, "donor_id": k[0], "brain_region": k[1], "supertype": k[2], "gene_symbol": genes[c],
                               "z_released": nz_all["z"][i, c], "lcpm_released": nz_all["lcpm"][i, c],
                               "z_nuclear_norm": nz_nuc["z"][i, ci] if ci is not None else float("nan")})
        print(f"  {len(keys)} scored rows; checks: " + "; ".join(f"{k.split(': ', 1)[1]}={v:.3g}" for k, v in checks.items() if k.startswith(pop)), flush=True)
    _write(out_dir / "focal_gene_library_umis.csv.gz", lib_rows)
    _write(out_dir / "focal_relative_scores.csv.gz", scores)
    _write(out_dir / "focal_gene_z.csv.gz", gene_z)
    _write(out_dir / "focal_gene_definitions.csv", defs)
    prov = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "module": "src/seaad/omics/focal_programme_genes.py::build", "release": "Multiregion 2026 (2026-06-22)",
            "inputs_sha256": inputs, "download": "none (local objects only)", "outcome_free": True, "seed": SEED,
            "focal_sets": FOCAL, "populations": {k: v[1] for k, v in POPULATIONS.items()},
            "pipeline": "notebook 07 normalization and matched background unchanged (molecular_features.tmm_normalize, log_cpm, "
                        "state_scoring.draw_matched_background; detection >= 0.10, prior 2, 25 draws, 10 x 5 strata)",
            "checks": checks,
            "rows": {"library": len(lib_rows), "scores": len(scores), "gene_z": len(gene_z)}}
    (out_dir / "focal_programme_genes_provenance.json").write_text(json.dumps(prov, indent=2))
    return prov
