"""Within-cell-type molecular features for Notebook 07 (donor x region x population).

Scope
-----
Builds the molecular-state block ``T[donor, region, population, feature]`` from the
prepared glial pseudobulks (``data/derivatives/sea-ad/omics_prepared``). Nothing here
reads a cognitive or pathological variable, so every quantity is outcome-free.

Two grains are produced for each population (released subclass / scoring domain):

``reference_supertype``
    counts summed over the libraries of the population's dominant, homeostatic
    supertype only (Micro-PVM_2, Astro_2, Oligo_2, OPC_2). Changes in the mix of
    supertypes inside the population cannot move this grain, so it is the
    *within-cell-type* state. Supertype mix is measured separately as composition.
``pooled``
    counts summed over every supertype of the population: the abundance-weighted
    population average, which mixes within-supertype state with supertype composition.

For each grain and population: TMM factors (edgeR defaults, reusing
``omics.state_scoring.tmm_factor``), log2-CPM with prior count 2, a detectable-gene
universe (non-zero in >= 10% of rows, the repository's definition), per-gene z-scores
across all rows of the population (all regions), and pathway scores:

``competitive_score = mean z(pathway genes) - mean over 25 draws of mean z(matched background)``

with the background matched on abundance x detection
(``omics.state_scoring.draw_matched_background``). The matched-background correction
is the repository's established rule (notebook 03): raw module scores are dominated by
a generic abundance/detection axis.

Rows with fewer than ``MIN_NUCLEI`` nuclei are not scored; their absence is explicit in
the coverage table (missing is never zero).

Gene-level log-CPM is exported for an outcome-free abundance-filtered gene universe so
that notebook 07 can fit PCA, random projections and gene-level ridge models inside
training folds.

Outputs (``data/derivatives/sea-ad/molecular/``) are listed in ``write_outputs``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from omics.pseudobulk_inspection import read_dataframe_column
from omics.state_scoring import (
    BACKGROUND_ABUNDANCE_BINS,
    BACKGROUND_DETECTION_BINS,
    BACKGROUND_DRAWS,
    CPM_PRIOR_COUNT,
    DETECTION_FRACTION,
    draw_matched_background,
    tmm_factor,
)

OUTPUT_RELATIVE = Path("data/derivatives/sea-ad/molecular")
PREPARED_RELATIVE = Path("data/derivatives/sea-ad/omics_prepared/multiregion_2026")
MSIGDB_RELATIVE = Path("data/derivatives/sea-ad/omics_state/msigdb")

#: population -> (prepared lineage file, supertype prefix filter or None, reference supertype)
POPULATIONS: dict[str, tuple[str, str | None, str]] = {
    "Micro-PVM": ("Immune", "Micro-PVM", "Micro-PVM_2"),
    "Astrocyte": ("Astrocyte", None, "Astro_2"),
    "Oligodendrocyte": ("Oligodendrocyte", None, "Oligo_2"),
    "OPC": ("OPC", None, "OPC_2"),
}
GRAINS = ("reference_supertype", "pooled")

#: A donor x region x population pseudobulk is scored only with at least this many nuclei.
MIN_NUCLEI = 20
#: Genes exported for fold-internal gene-level models: detectable genes ranked by mean log-CPM.
N_EXPORT_GENES = 3000
#: Seed for the matched-background draws of this module (distinct from notebook 03's seeds).
SEED = 20261202

#: Prespecified pathway panel: (pathway id, MSigDB set, biological system, populations or None = all).
#: Chosen before any association with pathology or cognition was examined, from the biological
#: systems named in the governing strategy; only verified MSigDB 2025.1.Hs sets are used.
PATHWAYS: list[tuple[str, str, str, tuple[str, ...] | None]] = [
    ("oxphos", "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "energetic and mitochondrial maintenance", None),
    ("glycolysis", "HALLMARK_GLYCOLYSIS", "energetic and mitochondrial maintenance", None),
    ("resp_chain_assembly", "GOBP_MITOCHONDRIAL_RESPIRATORY_CHAIN_COMPLEX_ASSEMBLY", "energetic and mitochondrial maintenance", None),
    ("upr", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "proteostasis and biosynthesis", None),
    ("mtorc1", "HALLMARK_MTORC1_SIGNALING", "proteostasis and biosynthesis", None),
    ("cyto_translation", "GOBP_CYTOPLASMIC_TRANSLATION", "proteostasis and biosynthesis", None),
    ("proteasome", "GOBP_PROTEASOME_MEDIATED_UBIQUITIN_DEPENDENT_PROTEIN_CATABOLIC_PROCESS", "proteostasis and biosynthesis", None),
    ("macroautophagy", "GOBP_MACROAUTOPHAGY", "proteostasis and biosynthesis", None),
    ("chaperone_folding", "GOBP_CHAPERONE_MEDIATED_PROTEIN_FOLDING", "proteostasis and biosynthesis", None),
    ("hypoxia", "HALLMARK_HYPOXIA", "cellular stress response", None),
    ("ros", "HALLMARK_REACTIVE_OXYGEN_SPECIES_PATHWAY", "cellular stress response", None),
    ("p53", "HALLMARK_P53_PATHWAY", "cellular stress response", None),
    ("isr", "GOBP_INTEGRATED_STRESS_RESPONSE_SIGNALING", "cellular stress response", None),
    ("cholesterol", "HALLMARK_CHOLESTEROL_HOMEOSTASIS", "lipid processing", None),
    ("fatty_acid", "HALLMARK_FATTY_ACID_METABOLISM", "lipid processing", None),
    ("tnfa_nfkb", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "glial inflammatory signalling", None),
    ("ifn_alpha", "HALLMARK_INTERFERON_ALPHA_RESPONSE", "glial inflammatory signalling", None),
    ("complement", "HALLMARK_COMPLEMENT", "glial inflammatory signalling", None),
    ("synapse_pruning", "GOBP_SYNAPSE_PRUNING", "glia-synapse interaction", ("Micro-PVM",)),
    ("phagocytosis", "GOBP_PHAGOCYTOSIS", "glia-synapse interaction", ("Micro-PVM",)),
    ("nt_reuptake", "GOBP_NEUROTRANSMITTER_REUPTAKE", "glia-synapse interaction", ("Astrocyte",)),
    ("ensheathment", "GOBP_ENSHEATHMENT_OF_NEURONS", "oligodendroglial and myelin", ("Oligodendrocyte", "OPC")),
]
GMT_FILES = ("h.all.v2025.1.Hs.symbols.gmt", "c5.go.bp.v2025.1.Hs.symbols.gmt")
MIN_PATHWAY_GENES = 10


@dataclass
class GrainMatrix:
    keys: list[tuple[str, str]]          # (donor_id, brain_region)
    counts: np.ndarray                   # rows x genes, float64
    n_nuclei: np.ndarray
    n_rows: np.ndarray
    frac_multiome: np.ndarray
    supertype_label: str


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_gmt(paths: list[Path]) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    for p in paths:
        with p.open() as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                sets[parts[0]] = [g for g in parts[2:] if g]
    return sets


def _method_weight(methods: str) -> float:
    """Share of a row attributed to the multiome assay (mixed rows count one half)."""
    parts = [m for m in methods.split("|") if m]
    if not parts:
        return float("nan")
    return float(np.mean([1.0 if m == "10xMulti" else 0.0 for m in parts]))


def aggregate_population(path: Path, prefix: str | None, reference: str) -> tuple[dict[str, GrainMatrix], np.ndarray]:
    """Sum counts per (donor, region) for both grains. Returns grains and gene symbols."""
    with h5py.File(path, "r") as fh:
        obs = fh["obs"]
        donor = np.asarray(read_dataframe_column(obs, "donor_id")).astype(str)
        region = np.asarray(read_dataframe_column(obs, "brain_region")).astype(str)
        supertype = np.asarray(read_dataframe_column(obs, "released_supertype")).astype(str)
        nuclei = np.asarray(read_dataframe_column(obs, "Number of nuclei")).astype(float)
        methods = np.asarray(read_dataframe_column(obs, "source_methods")).astype(str)
        genes = np.asarray(read_dataframe_column(fh["var"], "_index" if "_index" in fh["var"] else "index")).astype(str)
        X = fh["X"]
        keep = np.ones(donor.shape[0], dtype=bool) if prefix is None else np.char.startswith(supertype.astype(str), prefix)
        out: dict[str, GrainMatrix] = {}
        for grain in GRAINS:
            rows = keep & ((supertype == reference) if grain == "reference_supertype" else True)
            idx = np.flatnonzero(rows)
            keys = sorted(set(zip(donor[idx], region[idx])))
            pos = {k: i for i, k in enumerate(keys)}
            counts = np.zeros((len(keys), X.shape[1]), dtype=np.float64)
            n_nuc = np.zeros(len(keys)); n_rows = np.zeros(len(keys)); w_multi = np.zeros(len(keys))
            # read in sorted blocks (h5py fancy indexing requires increasing indices)
            for start in range(0, idx.shape[0], 512):
                block = idx[start:start + 512]
                vals = X[block, :].astype(np.float64)
                for j, r in enumerate(block):
                    i = pos[(donor[r], region[r])]
                    counts[i] += vals[j]
                    n_nuc[i] += nuclei[r]; n_rows[i] += 1
                    w_multi[i] += nuclei[r] * _method_weight(methods[r])
            out[grain] = GrainMatrix(keys, counts, n_nuc, n_rows, w_multi / np.maximum(n_nuc, 1),
                                     reference if grain == "reference_supertype" else "all supertypes")
    return out, genes


def tmm_normalize(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """TMM factors (edgeR defaults: reference = row with upper quartile nearest the mean)."""
    lib = counts.sum(axis=1)
    safe = np.where(lib > 0, lib, 1.0)
    uq = np.quantile(counts / safe[:, None], 0.75, axis=1)
    uq = np.where(uq > 0, uq, (counts / safe[:, None]).mean(axis=1))
    ref = int(np.argmin(np.abs(uq - uq.mean())))
    f = np.array([tmm_factor(counts[i], counts[ref], float(lib[i]), float(lib[ref])) for i in range(counts.shape[0])])
    f = f / np.exp(np.mean(np.log(f)))          # geometric-mean rescaling, as edgeR
    return f, lib, ref


def log_cpm(counts: np.ndarray, eff_lib: np.ndarray, prior: float = CPM_PRIOR_COUNT) -> np.ndarray:
    """edgeR cpm(log = TRUE): prior scaled by library size, library augmented by 2 x prior."""
    pr = prior * eff_lib / eff_lib.mean()
    return np.log2((counts + pr[:, None]) / (eff_lib + 2 * pr)[:, None] * 1e6)


def score_population(mat: GrainMatrix, genes: np.ndarray, sets: dict[str, list[str]], population: str,
                     rng: np.random.Generator) -> dict[str, Any]:
    ok = mat.n_nuclei >= MIN_NUCLEI
    counts = mat.counts[ok]
    keys = [k for k, o in zip(mat.keys, ok) if o]
    f, lib, ref = tmm_normalize(counts)
    eff = lib * f
    lcpm = log_cpm(counts, eff)
    cpm = counts / eff[:, None] * 1e6
    detection = (counts > 0).mean(axis=0)
    eligible = np.flatnonzero(detection >= DETECTION_FRACTION)
    mean_cpm = cpm.mean(axis=0)
    mu = lcpm[:, eligible].mean(axis=0)
    sd = lcpm[:, eligible].std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, np.nan)
    z = np.full(lcpm.shape, np.nan)
    z[:, eligible] = (lcpm[:, eligible] - mu) / sd
    symbol_col = {g: i for i, g in enumerate(genes)}
    scores, definitions, backgrounds = [], [], []
    for pid, mset, system, pops in PATHWAYS:
        if pops is not None and population not in pops:
            continue
        members = [g for g in sets[mset] if g in symbol_col]
        cols = [symbol_col[g] for g in members if detection[symbol_col[g]] >= DETECTION_FRACTION
                and np.isfinite(sd[np.searchsorted(eligible, symbol_col[g])])]
        for g in sets[mset]:
            c = symbol_col.get(g)
            definitions.append({"population": population, "pathway": pid, "msigdb_set": mset, "system": system,
                                "gene_symbol": g, "in_release": c is not None,
                                "detectable": bool(c is not None and detection[c] >= DETECTION_FRACTION)})
        if len(cols) < MIN_PATHWAY_GENES:
            backgrounds.append({"population": population, "pathway": pid, "n_genes_used": len(cols), "status": "too few detectable genes"})
            continue
        draws, summary = draw_matched_background(cols, eligible, mean_cpm, detection, n_draws=BACKGROUND_DRAWS, rng=rng,
                                                 n_abundance_bins=BACKGROUND_ABUNDANCE_BINS,
                                                 n_detection_bins=BACKGROUND_DETECTION_BINS)
        raw = np.nanmean(z[:, cols], axis=1)
        bg = np.mean([np.nanmean(z[:, d], axis=1) for d in draws], axis=0)
        comp = raw - bg
        backgrounds.append({"population": population, "pathway": pid, "n_genes_used": len(cols), "status": "scored", **summary})
        for (d, r), a, b, c in zip(keys, raw, bg, comp):
            scores.append({"donor_id": d, "brain_region": r, "population": population, "pathway": pid,
                           "raw_score": a, "background_score": b, "competitive_score": c, "n_genes_used": len(cols)})
    # outcome-free gene universe for fold-internal gene-level models
    order = eligible[np.argsort(-mu)][:N_EXPORT_GENES]
    order = np.sort(order)
    return {"keys": keys, "scores": scores, "definitions": definitions, "backgrounds": backgrounds,
            "tmm": {"factors": f, "lib": lib, "reference_row": keys[ref]}, "export_cols": order,
            "export": lcpm[:, order], "n_eligible": int(eligible.shape[0])}


def _write_csv(path: Path, rows: list[dict[str, Any]], gz: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    opener = gzip.open if gz else open
    with opener(path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def build(project_root: Path) -> dict[str, Any]:
    out_dir = project_root / OUTPUT_RELATIVE
    out_dir.mkdir(parents=True, exist_ok=True)
    gmt_paths = [project_root / MSIGDB_RELATIVE / g for g in GMT_FILES]
    sets = read_gmt(gmt_paths)
    missing = [m for _, m, _, _ in PATHWAYS if m not in sets]
    if missing:
        raise RuntimeError(f"pathway sets not found in the pinned GMTs: {missing}")
    rng = np.random.default_rng(SEED)
    coverage, scores, definitions, backgrounds, tmm_rows, inputs = [], [], [], [], [], {}
    for population, (lineage, prefix, reference) in POPULATIONS.items():
        path = project_root / PREPARED_RELATIVE / f"{lineage}_donor_region_supertype_counts.h5ad"
        inputs[str(path.relative_to(project_root))] = sha256_file(path)
        print(f"[{population}] aggregating {path.name}", flush=True)
        grains, genes = aggregate_population(path, prefix, reference)
        for grain, mat in grains.items():
            for (d, r), n, k, fm, s in zip(mat.keys, mat.n_nuclei, mat.n_rows, mat.frac_multiome, mat.counts.sum(axis=1)):
                coverage.append({"donor_id": d, "brain_region": r, "population": population, "grain": grain,
                                 "supertypes": mat.supertype_label, "n_nuclei": int(n), "n_source_rows": int(k),
                                 "total_umi": int(s), "umi_per_nucleus": s / max(n, 1), "frac_multiome": fm,
                                 "scored": bool(n >= MIN_NUCLEI)})
            print(f"  {grain}: {len(mat.keys)} donor x region rows, {(mat.n_nuclei >= MIN_NUCLEI).sum()} scored", flush=True)
            res = score_population(mat, genes, sets, population, rng)
            for s in res["scores"]:
                s["grain"] = grain
            scores.extend(res["scores"])
            if grain == "reference_supertype":
                definitions.extend(res["definitions"])
            for b in res["backgrounds"]:
                b.update({"grain": grain, "n_detectable_genes": res["n_eligible"]})
            backgrounds.extend(res["backgrounds"])
            for (d, r), f, l in zip(res["keys"], res["tmm"]["factors"], res["tmm"]["lib"]):
                tmm_rows.append({"donor_id": d, "brain_region": r, "population": population, "grain": grain,
                                 "library_size": l, "tmm_factor": f,
                                 "tmm_reference": "|".join(res["tmm"]["reference_row"])})
            # gene-level log-CPM, wide: one row per donor x region
            gsyms = genes[res["export_cols"]]
            fn = out_dir / "gene_logcpm" / f"logcpm_{population}_{grain}.csv.gz"
            fn.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(fn, "wt", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["donor_id", "brain_region", *gsyms.tolist()])
                for (d, r), row in zip(res["keys"], res["export"]):
                    w.writerow([d, r, *np.round(row, 5).tolist()])
    _write_csv(out_dir / "molecular_coverage.csv", coverage)
    _write_csv(out_dir / "pathway_scores.csv.gz", scores, gz=True)
    _write_csv(out_dir / "pathway_definitions.csv", definitions)
    _write_csv(out_dir / "pathway_background_summary.csv", backgrounds)
    _write_csv(out_dir / "normalization_factors.csv", tmm_rows)
    _write_csv(out_dir / "pathway_panel.csv", [{"pathway": p, "msigdb_set": m, "system": s,
                                                "populations": "all" if pops is None else "|".join(pops)}
                                               for p, m, s, pops in PATHWAYS])
    prov = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "module": "src/seaad/omics/molecular_features.py",
        "inputs_sha256": inputs,
        "gmt_sha256": {g.name: sha256_file(g) for g in gmt_paths},
        "populations": {k: {"prepared_lineage": v[0], "supertype_prefix": v[1], "reference_supertype": v[2]}
                        for k, v in POPULATIONS.items()},
        "grains": {"reference_supertype": "counts of the population's dominant homeostatic supertype only: within-cell-type state",
                   "pooled": "counts of every supertype of the population: abundance-weighted population average"},
        "aggregation": "exact sum of prepared library-level counts per donor x region (x grain)",
        "min_nuclei": MIN_NUCLEI, "detection_fraction": DETECTION_FRACTION,
        "normalization": "TMM (edgeR defaults; omics.state_scoring.tmm_factor) within population x grain; log2 CPM prior 2",
        "gene_z": "per gene across all scored rows of the population x grain (all regions)",
        "competitive_score": "mean z(pathway genes, detectable) - mean over draws of mean z(matched background)",
        "background": {"draws": BACKGROUND_DRAWS, "abundance_bins": BACKGROUND_ABUNDANCE_BINS,
                       "detection_bins": BACKGROUND_DETECTION_BINS, "seed": SEED},
        "min_pathway_genes": MIN_PATHWAY_GENES,
        "gene_export": f"top {N_EXPORT_GENES} detectable genes by mean log-CPM (outcome-free abundance filter)",
        "outcome_free": True,
        "python": platform.python_version(), "numpy": np.__version__, "h5py": h5py.__version__,
    }
    (out_dir / "molecular_features_provenance.json").write_text(json.dumps(prov, indent=2))
    return prov


#: Local spatial-transcriptomics objects whose gene panels define future spatial evaluability.
SPATIAL_PANELS = {
    "MERFISH_MTG": "data/raw/sea-ad/merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad",
    "MERFISH_MEC": "data/raw/sea-ad/merfish/MEC/1444201261_MEC_mapped.h5ad",
    "MERFISH_HPF": "data/raw/sea-ad/merfish/HPF/1444211893_HPF_mapped.h5ad",
    "Xenium_CaH": "data/raw/sea-ad/xenium/CaH/CaH_Xenium.2026-01-07.h5ad",
}


def export_spatial_panels(project_root: Path) -> list[dict[str, Any]]:
    """Gene panels of the local spatial objects (var index only; no expression is read)."""
    rows: list[dict[str, Any]] = []
    for name, rel in SPATIAL_PANELS.items():
        path = project_root / rel
        if not path.exists():
            continue
        with h5py.File(path, "r") as fh:
            var = fh["var"]
            key = var.attrs.get("_index", "_index")
            genes = np.asarray(read_dataframe_column(var, key)).astype(str)
        rows.extend({"panel": name, "gene_symbol": g, "source": rel} for g in sorted(set(genes)))
    _write_csv(project_root / OUTPUT_RELATIVE / "spatial_gene_panels.csv", rows)
    return rows


# --- Notebook 07 refinement: measurement reliability and spatial neuronal fractions -------------

def export_library_scores(project_root: Path) -> int:
    """Pathway competitive scores of each prepared library row of the reference supertype.

    Each prepared row is one library's pseudobulk of the population's reference supertype in one
    donor x region. Rows with >= MIN_NUCLEI nuclei are scored with the same pipeline as the
    aggregated features (TMM, log-CPM, gene z within population, matched background). Repeated
    libraries of the same donor x region are replicate measurements, so notebook 07 can estimate
    an ICC and the reliability of the aggregated feature (Spearman-Brown), before and after removing
    progression. Output: molecular/library_pathway_scores.csv.gz (brain_region carries
    "<region>#<row>").
    """
    out_dir = project_root / OUTPUT_RELATIVE
    sets = read_gmt([project_root / MSIGDB_RELATIVE / g for g in GMT_FILES])
    rng = np.random.default_rng(SEED + 1)
    rows: list[dict[str, Any]] = []
    for population, (lineage, prefix, reference) in POPULATIONS.items():
        path = project_root / PREPARED_RELATIVE / f"{lineage}_donor_region_supertype_counts.h5ad"
        with h5py.File(path, "r") as fh:
            obs = fh["obs"]
            donor = np.asarray(read_dataframe_column(obs, "donor_id")).astype(str)
            region = np.asarray(read_dataframe_column(obs, "brain_region")).astype(str)
            supertype = np.asarray(read_dataframe_column(obs, "released_supertype")).astype(str)
            nuclei = np.asarray(read_dataframe_column(obs, "Number of nuclei")).astype(float)
            genes = np.asarray(read_dataframe_column(fh["var"], "index")).astype(str)
            idx = np.flatnonzero((supertype == reference) & (nuclei >= MIN_NUCLEI))
            counts = np.zeros((idx.shape[0], fh["X"].shape[1]))
            for start in range(0, idx.shape[0], 512):
                block = idx[start:start + 512]
                counts[start:start + block.shape[0]] = fh["X"][block, :].astype(np.float64)
        keys = [(donor[i], f"{region[i]}#{i}") for i in idx]
        mat = GrainMatrix(keys, counts, nuclei[idx], np.ones(idx.shape[0]), np.zeros(idx.shape[0]), reference)
        res = score_population(mat, genes, sets, population, rng)
        rows.extend(res["scores"])
        print(f"[{population}] {idx.shape[0]} library rows scored", flush=True)
    _write_csv(out_dir / "library_pathway_scores.csv.gz", rows, gz=True)
    return len(rows)


def export_merfish_neuronal(project_root: Path) -> int:
    """Donor-level neuronal fractions from the MTG MERFISH object (cell-level, unsorted tissue).

    For each donor: segmented cells, and per subclass the count, the fraction of all cells and the
    fraction of neuronal cells. Unlike snRNA-seq nuclei (FACS-sorted to ~70% NeuN+), these fractions
    are not set by a sorting design. Expression is not summarized: the 140-gene panel is a
    cell-typing panel and covers at most three genes of any prespecified programme.
    """
    path = project_root / SPATIAL_PANELS["MERFISH_MTG"]
    with h5py.File(path, "r") as fh:
        obs = fh["obs"]
        donor = np.asarray(read_dataframe_column(obs, "Donor ID")).astype(str)
        sub = np.asarray(read_dataframe_column(obs, "Subclass")).astype(str)
        cls = np.asarray(read_dataframe_column(obs, "Class")).astype(str)
        section = np.asarray(read_dataframe_column(obs, "Section")).astype(str)
    rows: list[dict[str, Any]] = []
    for d in sorted(set(donor)):
        m = donor == d
        n_all = int(m.sum()); neu = m & np.char.startswith(cls.astype(str), "Neuronal")
        n_neu = int(neu.sum()); n_sec = len(set(section[m]))
        for s in sorted(set(sub[m])):
            k = int((m & (sub == s)).sum())
            rows.append({"donor_id": d, "subclass": s, "n_cells": k, "n_all_cells": n_all, "n_neuronal_cells": n_neu,
                         "n_sections": n_sec, "frac_all_cells": k / n_all,
                         "frac_neuronal": (k / n_neu) if n_neu and str(s) in set(sub[neu]) else float("nan"),
                         "source": SPATIAL_PANELS["MERFISH_MTG"]})
    _write_csv(project_root / OUTPUT_RELATIVE / "merfish_mtg_donor_subclass_fractions.csv", rows)
    return len(rows)


# --- Notebook 07 neuronal extension (authorized acquisition 2026-12-03) -------------------------------

RAW_PSEUDOBULK = Path("data/raw/sea-ad/multiregion_2026/pseudobulk_objects")
#: neuronal population -> (raw object stem, supertypes excluded from the canonical grain, regions scored)
NEURONAL_POPULATIONS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    # ParaS_1/2 are parasubicular, not entorhinal: excluded from the canonical EC IT grain.
    "EC IT": ("EC-IT", ("ParaS_1", "ParaS_2"), ("MEC", "LEC")),
    "L2/3 IT": ("L23-IT", ("L2/3 IT_14-SEAAD",), ("MTG", "DFC", "MEC", "STG", "V1C", "LEC", "ITG", "FI", "AnG")),
    "Sub-CA1": ("Sub-CA1", (), ("HIP", "MEC", "LEC")),
    "CA2-4": ("CA2-4", (), ("HIP",)),
    "DG": ("DG", (), ("HIP",)),
    "Sst": ("Sst", ("Sst_26-SEAAD", "Sst_27-SEAAD", "Sst_28-SEAAD"), ("MTG", "DFC", "MEC", "HIP", "STG", "V1C", "LEC", "ITG", "FI", "AnG")),
    "Pvalb": ("Pvalb", ("Pvalb_16-SEAAD", "Pvalb_17-SEAAD"), ("MTG", "DFC", "MEC", "HIP", "STG", "V1C", "LEC", "ITG", "FI", "AnG")),
}
NEURONAL_GRAINS = ("canonical", "pooled")

#: Neuronal pathway panel: the prespecified systems (mitochondrial, synaptic, proteostasis, translation) and
#: cellular stress, from verified MSigDB 2025.1.Hs sets. The first entry of each system is its primary feature.
NEURONAL_PATHWAYS: list[tuple[str, str, str, bool]] = [
    ("oxphos", "HALLMARK_OXIDATIVE_PHOSPHORYLATION", "mitochondrial function and biogenesis", True),
    ("mito_translation", "GOBP_MITOCHONDRIAL_TRANSLATION", "mitochondrial function and biogenesis", False),
    ("resp_chain_assembly", "GOBP_MITOCHONDRIAL_RESPIRATORY_CHAIN_COMPLEX_ASSEMBLY", "mitochondrial function and biogenesis", False),
    ("synapse_maintenance", "GOBP_MAINTENANCE_OF_SYNAPSE_STRUCTURE", "synaptic and neuritic maintenance", True),
    ("nt_secretion", "GOBP_NEUROTRANSMITTER_SECRETION", "synaptic and neuritic maintenance", False),
    ("synaptic_plasticity", "GOBP_REGULATION_OF_SYNAPTIC_PLASTICITY", "synaptic and neuritic maintenance", False),
    ("proteasome", "GOBP_PROTEASOME_MEDIATED_UBIQUITIN_DEPENDENT_PROTEIN_CATABOLIC_PROCESS", "proteostasis and protein clearance", True),
    ("macroautophagy", "GOBP_MACROAUTOPHAGY", "proteostasis and protein clearance", False),
    ("chaperone_folding", "GOBP_CHAPERONE_MEDIATED_PROTEIN_FOLDING", "proteostasis and protein clearance", False),
    ("upr", "HALLMARK_UNFOLDED_PROTEIN_RESPONSE", "proteostasis and protein clearance", False),
    ("cyto_translation", "GOBP_CYTOPLASMIC_TRANSLATION", "translational and biosynthetic machinery", True),
    ("ribosome_biogenesis", "GOBP_RIBOSOME_BIOGENESIS", "translational and biosynthetic machinery", False),
    ("mtorc1", "HALLMARK_MTORC1_SIGNALING", "translational and biosynthetic machinery", False),
    ("isr", "GOBP_INTEGRATED_STRESS_RESPONSE_SIGNALING", "cellular stress response", True),
    ("p53", "HALLMARK_P53_PATHWAY", "cellular stress response", False),
    ("hypoxia", "HALLMARK_HYPOXIA", "cellular stress response", False),
]
LIBRARY_QC = ("GEX_Mean_raw_reads_per_cell", "GEX_sequencing_saturation", "GEX_Median_UMI_counts_per_cell")


def _read_raw_obs(fh: h5py.File) -> dict[str, np.ndarray]:
    obs = fh["obs"]
    out = {k: np.asarray(read_dataframe_column(obs, k)).astype(str) for k in ("Donor ID", "Brain Region", "Supertype", "method", "library_prep")}
    out["nuclei"] = np.asarray(read_dataframe_column(obs, "Number of nuclei")).astype(float)
    for k in LIBRARY_QC:
        v = np.asarray(read_dataframe_column(obs, k))
        out[k] = np.array([float(x) if str(x) not in {"", "nan", "None"} else np.nan for x in v])
    return out


def build_neuronal(project_root: Path) -> dict[str, Any]:
    """Neuronal molecular features from the raw Multiregion 2026 neuronal pseudobulks.

    Same pipeline as the glial features (TMM within population x grain, log-CPM, per-gene z, matched-
    background competitive scores), plus: per-library scores (reliability), per-nucleus program expression
    (normalization sensitivity: UMIs of the program genes per captured nucleus, with library sequencing
    metrics carried as technical covariates; not an absolute transcriptional calibration), the supertype mix
    of each population pseudobulk, and an outcome-free gene export.
    """
    out_dir = project_root / OUTPUT_RELATIVE
    sets = read_gmt([project_root / MSIGDB_RELATIVE / g for g in GMT_FILES])
    missing = [m for _, m, _, _ in NEURONAL_PATHWAYS if m not in sets]
    if missing:
        raise RuntimeError(f"neuronal pathway sets not found: {missing}")
    rng = np.random.default_rng(SEED + 7)
    scores, defs, bgs, cov, lib_rows, pern, stmix, inputs = [], [], [], [], [], [], [], {}
    global PATHWAYS
    saved = PATHWAYS
    PATHWAYS = [(p, m, s, None) for p, m, s, _ in NEURONAL_PATHWAYS]   # score_population reads the module panel
    try:
        for pop, (stem, excluded, regions) in NEURONAL_POPULATIONS.items():
            path = next((project_root / RAW_PSEUDOBULK).glob(f"SEAAD_{stem}_*_pseudobulked.2026-06-22.h5ad"))
            inputs[str(path.relative_to(project_root))] = sha256_file(path)
            print(f"[{pop}] {path.name}", flush=True)
            with h5py.File(path, "r") as fh:
                o = _read_raw_obs(fh)
                genes = np.asarray(read_dataframe_column(fh["var"], fh["var"].attrs.get("_index", "_index"))).astype(str)
                inreg = np.isin(o["Brain Region"], regions)
                idx_all = np.flatnonzero(inreg)
                X = np.zeros((idx_all.shape[0], fh["X"].shape[1]))
                for s in range(0, idx_all.shape[0], 512):
                    b = idx_all[s:s + 512]; X[s:s + b.shape[0]] = fh["X"][b, :]
            sub = {k: v[idx_all] for k, v in o.items()}
            # supertype mix per donor x region (all supertypes)
            for (d, r, st), n in collections_counter(zip(sub["Donor ID"], sub["Brain Region"], sub["Supertype"]), sub["nuclei"]).items():
                stmix.append({"population": pop, "donor_id": d, "brain_region": r, "supertype": st, "n_nuclei": int(n)})
            symbol_col = {g: i for i, g in enumerate(genes)}
            prim = {p: [symbol_col[g] for g in sets[m] if g in symbol_col] for p, m, _, _ in NEURONAL_PATHWAYS}
            for grain in NEURONAL_GRAINS:
                keep = np.ones(X.shape[0], bool) if grain == "pooled" else ~np.isin(sub["Supertype"], excluded)
                keys = sorted(set(zip(sub["Donor ID"][keep], sub["Brain Region"][keep])))
                pos = {k: i for i, k in enumerate(keys)}
                C = np.zeros((len(keys), X.shape[1])); n_nuc = np.zeros(len(keys)); w_multi = np.zeros(len(keys))
                qc = {k: np.zeros(len(keys)) for k in LIBRARY_QC}; qw = {k: np.zeros(len(keys)) for k in LIBRARY_QC}
                for j in np.flatnonzero(keep):
                    i = pos[(sub["Donor ID"][j], sub["Brain Region"][j])]
                    C[i] += X[j]; n_nuc[i] += sub["nuclei"][j]; w_multi[i] += sub["nuclei"][j] * (sub["method"][j] == "10xMulti")
                    for k in LIBRARY_QC:
                        if np.isfinite(sub[k][j]):
                            qc[k][i] += sub["nuclei"][j] * sub[k][j]; qw[k][i] += sub["nuclei"][j]
                mat = GrainMatrix(keys, C, n_nuc, np.ones(len(keys)), w_multi / np.maximum(n_nuc, 1), grain)
                for (d, r), n, fm, tot in zip(keys, n_nuc, mat.frac_multiome, C.sum(axis=1)):
                    row = {"donor_id": d, "brain_region": r, "population": pop, "grain": grain, "n_nuclei": int(n),
                           "total_umi": int(tot), "umi_per_nucleus": tot / max(n, 1), "frac_multiome": fm, "scored": bool(n >= MIN_NUCLEI)}
                    for k in LIBRARY_QC:
                        i = pos[(d, r)]; row[k] = qc[k][i] / qw[k][i] if qw[k][i] > 0 else float("nan")
                    cov.append(row)
                    if grain == "canonical":
                        i = pos[(d, r)]
                        prow = {"donor_id": d, "brain_region": r, "population": pop, "n_nuclei": int(n),
                                "log2_umi_per_nucleus": float(np.log2(tot / max(n, 1) + 1))}
                        for p, cols in prim.items():
                            pu = C[i, cols].sum()
                            prow[f"log2_{p}_umi_per_nucleus"] = float(np.log2(pu / max(n, 1) + 1))
                            prow[f"{p}_share_of_library"] = pu / max(tot, 1)
                        prow.update({k: row[k] for k in LIBRARY_QC}); prow["frac_multiome"] = fm
                        pern.append(prow)
                res = score_population(mat, genes, sets, pop, rng)
                for s_ in res["scores"]:
                    s_["grain"] = grain
                scores.extend(res["scores"])
                for b in res["backgrounds"]:
                    b.update({"grain": grain, "n_detectable_genes": res["n_eligible"]})
                bgs.extend(res["backgrounds"])
                if grain == "canonical":
                    defs.extend(res["definitions"])
                    gsyms = genes[res["export_cols"]]
                    fn = out_dir / "gene_logcpm" / f"logcpm_{pop.replace('/', '').replace(' ', '-')}_canonical.csv.gz"
                    with gzip.open(fn, "wt", newline="") as fh2:
                        w = csv.writer(fh2); w.writerow(["donor_id", "brain_region", *gsyms.tolist()])
                        for (d, r), row_ in zip(res["keys"], res["export"]):
                            w.writerow([d, r, *np.round(row_, 5).tolist()])
                    # library-level rows (canonical supertypes, >= MIN_NUCLEI) for reliability
                    lib_idx = np.flatnonzero(keep & (sub["nuclei"] >= MIN_NUCLEI))
                    if lib_idx.shape[0] >= 10:
                        lk = [(sub["Donor ID"][j], f"{sub['Brain Region'][j]}#{j}") for j in lib_idx]
                        lm = GrainMatrix(lk, X[lib_idx], sub["nuclei"][lib_idx], np.ones(lib_idx.shape[0]), np.zeros(lib_idx.shape[0]), grain)
                        lib_rows.extend(score_population(lm, genes, sets, pop, rng)["scores"])
                print(f"  {grain}: {len(keys)} donor x region rows, {(n_nuc >= MIN_NUCLEI).sum()} scored", flush=True)
    finally:
        PATHWAYS = saved
    _write_csv(out_dir / "neuronal_pathway_scores.csv.gz", scores, gz=True)
    _write_csv(out_dir / "neuronal_pathway_definitions.csv", defs)
    _write_csv(out_dir / "neuronal_pathway_background_summary.csv", bgs)
    _write_csv(out_dir / "neuronal_coverage.csv", cov)
    _write_csv(out_dir / "neuronal_library_pathway_scores.csv.gz", lib_rows, gz=True)
    _write_csv(out_dir / "neuronal_per_nucleus_expression.csv.gz", pern, gz=True)
    _write_csv(out_dir / "neuronal_supertype_mix.csv", stmix)
    _write_csv(out_dir / "neuronal_pathway_panel.csv", [{"pathway": p, "msigdb_set": m, "system": s, "primary": prim_}
                                                        for p, m, s, prim_ in NEURONAL_PATHWAYS])
    prov = {"created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "module": "src/seaad/omics/molecular_features.py::build_neuronal",
            "release": "Multiregion 2026 (2026-06-22)", "inputs_sha256": inputs,
            "acquisition": "src/seaad/acquisition/selections/neuronal_pseudobulk_nb07_multiregion_2026.json (authorized 2026-12-03)",
            "populations": {k: {"object": v[0], "canonical_excludes": list(v[1]), "regions": list(v[2])} for k, v in NEURONAL_POPULATIONS.items()},
            "grains": {"canonical": "supertypes of the population excluding SEA-AD disease-associated (-SEAAD) supertypes and, for EC IT, the parasubicular ParaS supertypes",
                       "pooled": "every supertype of the population"},
            "min_nuclei": MIN_NUCLEI, "normalization": "as glial: TMM within population x grain, log2 CPM prior 2, gene z across all scored rows",
            "per_nucleus_sensitivity": "log2(program UMIs / captured nuclei + 1) and program share of library UMIs; library sequencing metrics (nucleus-weighted) carried for adjustment; not an absolute calibration",
            "outcome_free": True}
    (out_dir / "neuronal_features_provenance.json").write_text(json.dumps(prov, indent=2))
    return prov


def collections_counter(keys, weights) -> dict:
    out: dict = {}
    for k, w in zip(keys, weights):
        out[k] = out.get(k, 0.0) + float(w)
    return out
