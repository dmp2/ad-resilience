"""Supertype-resolved programme counts for notebook 10 (cellular specialization).

Scope
-----
Reads only the LOCAL Multiregion 2026 pseudobulk objects (``data/raw/sea-ad/multiregion_2026/pseudobulk_objects``;
seven neuronal populations acquired 2026-12-03 and four glial lineages acquired 2026-09-16). It downloads nothing,
reads no cognitive, pathological or anatomical variable (outcome-free) and changes no existing derivative.

Every released pseudobulk row is one ``Donor ID x Brain Region x Supertype x library_prep`` aggregate of raw UMI
counts with its ``Number of nuclei``. Two products are written to ``data/derivatives/sea-ad/cellular_specialization``:

``supertype_library_programs.csv.gz``
    one row per released row (all 11 lineages, all regions): nuclei, total UMIs, mitochondrially encoded UMIs and
    the UMIs of each programme's genes. Summing these rows reproduces any coarser grain exactly (subclass,
    donor x region), so the subclass-versus-supertype decomposition in notebook 10 is exact for UMI-based
    quantities. Not an absolute transcriptional calibration: capture, chemistry and saturation enter every count.

``supertype_relative_scores.csv.gz`` (and ``subclass_relative_scores.csv.gz``)
    relative normalized programme expression at donor x region x supertype grain for the seven neuronal
    populations (libraries summed; every supertype, the disease-associated "-SEAAD" supertypes flagged), with the
    notebook 07 pipeline unchanged: TMM within population across all scored rows, log2-CPM (prior 2), per-gene z,
    and ``competitive = mean z(programme) - mean z(abundance x detection matched background)``. Rows with fewer than
    20 nuclei are not scored (missing is never zero). The same panel is also scored at the notebook 07 canonical
    subclass grain (the same counts summed over the canonical supertypes), so the two representations share one
    pipeline.

The programme panel is the notebook 07 neuronal panel (16 verified MSigDB 2025.1.Hs sets) plus one notebook 10
addition chosen before any notebook 10 association was computed: GOBP_AXO_DENDRITIC_TRANSPORT (86 genes) as the
cytoskeletal / structural maintenance programme.

    PYTHONPATH=src/seaad python -m cli.omics_supertype_programs     # from the project root (wsi-pipeline env)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from omics import molecular_features as mf
from omics.pseudobulk_inspection import read_dataframe_column

OUTPUT_RELATIVE = Path("data/derivatives/sea-ad/cellular_specialization")
SEED = 20261207
#: notebook 10 addition to the notebook 07 neuronal panel (structural maintenance), fixed before any association
STRUCTURAL = ("axodendritic_transport", "GOBP_AXO_DENDRITIC_TRANSPORT", "cytoskeletal and structural maintenance", True)
PANEL = [*mf.NEURONAL_PATHWAYS, STRUCTURAL]
GLIAL = {"Astrocyte": "Astrocyte", "Oligodendrocyte": "Oligodendrocyte", "OPC": "OPC", "Immune": "Immune"}
OBS = ("Donor ID", "Brain Region", "Subclass", "Supertype", "library_prep", "method")


def _obs(fh: h5py.File) -> dict[str, np.ndarray]:
    o = {k: np.asarray(read_dataframe_column(fh["obs"], k)).astype(str) for k in OBS}
    o["nuclei"] = np.asarray(read_dataframe_column(fh["obs"], "Number of nuclei")).astype(float)
    return o


def _lineages(root: Path) -> dict[str, tuple[Path, str | None, tuple[str, ...]]]:
    """lineage label -> (object path, neuronal population name or None, canonical excludes)."""
    raw = root / mf.RAW_PSEUDOBULK
    out: dict[str, tuple[Path, str | None, tuple[str, ...]]] = {}
    for pop, (stem, excl, _regions) in mf.NEURONAL_POPULATIONS.items():
        out[stem] = (next(raw.glob(f"SEAAD_{stem}_*_pseudobulked.2026-06-22.h5ad")), pop, excl)
    for stem in GLIAL:
        out[stem] = (next(raw.glob(f"SEAAD_{stem}_*_pseudobulked.2026-06-22.h5ad")), None, ())
    return out


def build(root: Path) -> dict[str, Any]:
    out_dir = root / OUTPUT_RELATIVE
    out_dir.mkdir(parents=True, exist_ok=True)
    sets = mf.read_gmt([root / mf.MSIGDB_RELATIVE / g for g in mf.GMT_FILES])
    missing = [m for _, m, _, _ in PANEL if m not in sets]
    if missing:
        raise RuntimeError(f"programme sets not found: {missing}")
    rng = np.random.default_rng(SEED)
    lib_rows: list[dict[str, Any]] = []
    scores: list[dict[str, Any]] = []
    backgrounds: list[dict[str, Any]] = []
    definitions: list[dict[str, Any]] = []
    subclass_scores: list[dict[str, Any]] = []
    inputs: dict[str, str] = {}
    saved = mf.PATHWAYS
    mf.PATHWAYS = [(p, m, s, None) for p, m, s, _ in PANEL]          # score_population reads the module panel
    try:
        for stem, (path, pop, excl) in _lineages(root).items():
            inputs[str(path.relative_to(root))] = mf.sha256_file(path)
            print(f"[{stem}] {path.name}", flush=True)
            with h5py.File(path, "r") as fh:
                o = _obs(fh)
                genes = np.asarray(read_dataframe_column(fh["var"], fh["var"].attrs.get("_index", "_index"))).astype(str)
                col = {g: i for i, g in enumerate(genes)}
                prog = {p: np.array(sorted({col[g] for g in sets[m] if g in col}), dtype=int) for p, m, _, _ in PANEL}
                mt = np.flatnonzero(np.char.startswith(genes.astype(str), "MT-"))
                n = o["nuclei"].shape[0]
                tot = np.zeros(n); mtu = np.zeros(n); pu = {p: np.zeros(n) for p in prog}
                keep_counts = pop is not None
                X = np.zeros((n, genes.shape[0])) if keep_counts else None
                for s in range(0, n, 512):
                    blk = fh["X"][s:s + 512, :].astype(np.float64)
                    tot[s:s + blk.shape[0]] = blk.sum(axis=1)
                    mtu[s:s + blk.shape[0]] = blk[:, mt].sum(axis=1)
                    for p, c in prog.items():
                        pu[p][s:s + blk.shape[0]] = blk[:, c].sum(axis=1)
                    if keep_counts:
                        X[s:s + blk.shape[0]] = blk
            for j in range(n):
                row = {"lineage": stem, "population": pop if pop is not None else stem, "donor_id": o["Donor ID"][j],
                       "brain_region": o["Brain Region"][j], "subclass": o["Subclass"][j], "supertype": o["Supertype"][j],
                       "library_prep": o["library_prep"][j], "method": o["method"][j], "n_nuclei": int(o["nuclei"][j]),
                       "canonical": bool(o["Supertype"][j] not in excl and not o["Supertype"][j].endswith("-SEAAD")),
                       "total_umi": float(tot[j]), "mt_umi": float(mtu[j])}
                for p in prog:
                    row[f"umi_{p}"] = float(pu[p][j])
                lib_rows.append(row)
            if pop is None:
                continue
            # relative normalized expression at donor x region x supertype grain (libraries summed)
            keys = sorted(set(zip(o["Donor ID"], [f"{r}|{st}" for r, st in zip(o["Brain Region"], o["Supertype"])])))
            pos = {k: i for i, k in enumerate(keys)}
            C = np.zeros((len(keys), genes.shape[0])); nn = np.zeros(len(keys)); wm = np.zeros(len(keys))
            for j in range(n):
                i = pos[(o["Donor ID"][j], f"{o['Brain Region'][j]}|{o['Supertype'][j]}")]
                C[i] += X[j]; nn[i] += o["nuclei"][j]; wm[i] += o["nuclei"][j] * (o["method"][j] == "10xMulti")
            del X
            mat = mf.GrainMatrix(keys, C, nn, np.ones(len(keys)), wm / np.maximum(nn, 1), "supertype")
            res = mf.score_population(mat, genes, sets, pop, rng)
            for s_ in res["scores"]:
                region, st = s_.pop("brain_region").split("|", 1)
                s_.update({"brain_region": region, "supertype": st, "n_nuclei": int(nn[pos[(s_["donor_id"], f"{region}|{st}")]]),
                           "canonical": bool(st not in excl and not st.endswith("-SEAAD"))})
            scores.extend(res["scores"])
            for b in res["backgrounds"]:
                b.update({"grain": "supertype", "n_detectable_genes": res["n_eligible"]})
            backgrounds.extend(res["backgrounds"])
            definitions.extend(d for d in res["definitions"] if d["pathway"] == STRUCTURAL[0])
            print(f"  {len(keys)} donor x region x supertype rows, {(nn >= mf.MIN_NUCLEI).sum()} scored", flush=True)
            # the same panel at the notebook 07 canonical subclass grain (same counts summed over canonical supertypes),
            # so subclass and supertype representations come from one pipeline and one programme panel
            canon = np.array([not (st in excl or st.endswith("-SEAAD")) for st in o["Supertype"]])
            ckeys = sorted(set(zip(o["Donor ID"][canon], o["Brain Region"][canon])))
            cpos = {k: i for i, k in enumerate(ckeys)}
            Cc = np.zeros((len(ckeys), genes.shape[0])); cn = np.zeros(len(ckeys)); cw = np.zeros(len(ckeys))
            for (d_, rs), i in pos.items():
                r_, st_ = rs.split("|", 1)
                if st_ in excl or st_.endswith("-SEAAD"):
                    continue
                k = cpos[(d_, r_)]; Cc[k] += C[i]; cn[k] += nn[i]; cw[k] += wm[i]
            cres = mf.score_population(mf.GrainMatrix(ckeys, Cc, cn, np.ones(len(ckeys)), cw / np.maximum(cn, 1), "canonical"), genes, sets, pop, rng)
            for s_ in cres["scores"]:
                s_.update({"supertype": "(canonical subclass)", "n_nuclei": int(cn[cpos[(s_["donor_id"], s_["brain_region"])]]), "canonical": True})
            subclass_scores.extend(cres["scores"])
    finally:
        mf.PATHWAYS = saved
    mf._write_csv(out_dir / "supertype_library_programs.csv.gz", lib_rows, gz=True)
    mf._write_csv(out_dir / "supertype_relative_scores.csv.gz", scores, gz=True)
    mf._write_csv(out_dir / "subclass_relative_scores.csv.gz", subclass_scores, gz=True)
    mf._write_csv(out_dir / "supertype_background_summary.csv", backgrounds)
    mf._write_csv(out_dir / "structural_programme_definition.csv", definitions)
    mf._write_csv(out_dir / "supertype_programme_panel.csv",
                  [{"pathway": p, "msigdb_set": m, "system": s, "primary": pr, "origin": "notebook 10 addition" if p == STRUCTURAL[0] else "notebook 07 neuronal panel"}
                   for p, m, s, pr in PANEL])
    prov = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "module": "src/seaad/omics/supertype_programs.py::build", "release": "Multiregion 2026 (2026-06-22)",
            "inputs_sha256": inputs, "download": "none (local objects only)", "outcome_free": True,
            "rows": {"library": len(lib_rows), "supertype_scores": len(scores), "subclass_scores": len(subclass_scores)},
            "programme_genes": "union of the MSigDB set's symbols present in the release var (no detectability filter) for UMI sums; "
                               "the notebook 07 detectability filter (>= 10% of rows) for relative scores",
            "relative_scores": "notebook 07 score_population unchanged: TMM within population across all donor x region x supertype rows "
                               "(>= 20 nuclei), log2 CPM prior 2, per-gene z, 25 matched background draws",
            "seed": SEED, "min_nuclei": mf.MIN_NUCLEI, "structural_addition": list(STRUCTURAL[:3])}
    (out_dir / "supertype_programs_provenance.json").write_text(json.dumps(prov, indent=2))
    return prov
