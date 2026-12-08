"""Donor-level linkage of the MERFISH donors to frozen notebook 06–10 phenotypes.

Every column keeps its upstream meaning; nothing is re-estimated here.

* cognition: NB06 reference M2 (Global pTau PS + PS²), in-sample z, oriented so that
  higher = more preserved than expected; ``*_cat`` is NB06's category.  ACT donors only.
* progression: released Global / Local PS (``Global_and_Local_CPS.20260105.csv``),
  plus the original MTG CPS carried in the MERFISH file (Gabitto et al. 2024; its model
  includes cellular measurements, so it is not proteinopathy-only).
* anatomy: NB08 interface (QNP MTG grey-matter measures on 5-µm sections; MRI cortical
  MTG volume, one hemisphere, cm³; brain weight).
* NB09: informative-donor registry group and follow-up tier.
* NB10 (snapshot copy): MTG donor-level shared and L2/3 IT selective transcript yield.
"""

from __future__ import annotations

import pandas as pd

from .manifest import NB10_SNAPSHOT
from .mtg_merfish import PROJECT

PHENOTYPES = {
    "global_casi_terminal": "casi", "mem_level_lmm": "mem", "exf_level_lmm": "exf", "lan_level_lmm": "lan",
    "vsp_level_lmm": "vsp", "common3_level_mv": "common3", "contrast_mem_level_mv": "c_mem",
    "contrast_exf_level_mv": "c_exf", "contrast_lan_level_mv": "c_lan",
}

QNP_MTG = {
    "micro|MTG|Grey matter|neun_density": "qnp_neun_density",
    "micro|MTG|Grey matter|nuclei_density": "qnp_nuclei_density",
    "micro|MTG|Grey matter|neun_cell_area": "qnp_neun_cell_area",
    "micro|MTG|Grey matter|nucleus_area": "qnp_nucleus_area",
}
QNP_LAYER = {f"micro|MTG|{l}|{m}": f"qnp_{m}_{l.replace('Layer', 'L')}"
             for l in ("Layer1", "Layer2", "Layer3", "Layer4", "Layer5-6") for m in ("neun_density", "nuclei_density")}


def donor_linkage(provider: pd.DataFrame, section_qc: pd.DataFrame) -> pd.DataFrame:
    d = provider.rename(columns={"donor": "donor_id"}).copy()
    # progression
    cps = pd.read_csv(PROJECT / "data/raw/sea-ad/multiregion_2026/Global_and_Local_CPS.20260105.csv")
    g = cps.groupby("Donor ID")[["CPS_Global", "CPS_Global_pTau", "CPS_Global_ABeta"]].first()
    g.columns = ["global_ps", "global_ptau_ps", "global_abeta_ps"]
    mtg = cps[cps["Brain Region"] == "MTG"].set_index("Donor ID")[["CPS_Local_pTau", "CPS_Local_ABeta"]]
    mtg.columns = ["mtg_local_ptau_ps", "mtg_local_abeta_ps"]
    d = d.merge(g, left_on="donor_id", right_index=True, how="left").merge(mtg, left_on="donor_id",
                                                                           right_index=True, how="left")
    # cognition (NB06, M2, in-sample)
    ph = pd.read_csv(PROJECT / "data/derivatives/sea-ad/resilience/donor_resilience_phenotypes.csv", low_memory=False)
    ph = ph[(ph["model"] == "M2") & (ph["estimate_type"] == "in_sample") & ph["phenotype"].isin(PHENOTYPES)]
    z = ph.pivot_table(index="donor_id", columns="phenotype", values="z").rename(columns=PHENOTYPES)
    cat = ph.pivot_table(index="donor_id", columns="phenotype", values="category", aggfunc="first")
    cat = cat.rename(columns={k: f"{v}_cat" for k, v in PHENOTYPES.items()})
    elig = ph[ph["phenotype"] == "global_casi_terminal"].set_index("donor_id")["eligible_primary"].rename(
        "nb06_eligible_primary")
    d = d.merge(z, left_on="donor_id", right_index=True, how="left") \
         .merge(cat[[c for c in cat.columns]], left_on="donor_id", right_index=True, how="left") \
         .merge(elig, left_on="donor_id", right_index=True, how="left")
    # anatomy (NB08 interface)
    an = pd.read_csv(PROJECT / "data/derivatives/sea-ad/anatomical_resilience/anatomical_measurement_interface.csv.gz")
    want = QNP_MTG | QNP_LAYER | {"mri|ctx_middle_temporal": "mri_ctx_mtg_cm3", "global|brain_weight_g": "brain_weight_g"}
    a = an[an["measure_id"].isin(want)].pivot_table(index="donor_id", columns="measure_id", values="raw_value")
    d = d.merge(a.rename(columns=want), left_on="donor_id", right_index=True, how="left")
    # NB09
    inf = pd.read_csv(PROJECT / "data/derivatives/sea-ad/biological_anatomical_resilience/informative_donor_biology.csv")
    d = d.merge(inf[["donor_id", "registry_group", "followup_tier", "selective_spared", "selective_vulnerable"]],
                on="donor_id", how="left")
    # NB10 snapshot: MTG yield components
    y = pd.read_csv(PROJECT / NB10_SNAPSHOT / "exports/donor_region_yield_components.csv")
    y = y[y["brain_region"] == "MTG"]
    shared = y.groupby("donor_id")["shared"].first().rename("nb10_mtg_shared_yield")
    l23 = y[y["population"] == "L2/3 IT"].set_index("donor_id")["selective"].rename("nb10_mtg_l23it_selective_yield")
    d = d.merge(shared, left_on="donor_id", right_index=True, how="left") \
         .merge(l23, left_on="donor_id", right_index=True, how="left")
    # MERFISH sampling
    s = section_qc.groupby("donor").agg(
        n_sections=("section", "size"), n_blocks=("block", "nunique"),
        n_sections_with_column=("has_strip", "sum"), n_sections_layer_polygons=("layer_polygons_usable", "sum"),
        merfish_cells=("n_cells", "sum"))
    d = d.merge(s, left_on="donor_id", right_index=True, how="left")
    d["has_cognition"] = d["casi"].notna()
    d["eligible_spatial"] = d["n_sections_with_column"] > 0
    d["eligible_cognitive_spatial"] = d["eligible_spatial"] & d["has_cognition"]
    return d.sort_values("donor_id").reset_index(drop=True)
