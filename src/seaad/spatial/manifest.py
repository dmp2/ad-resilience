"""Checksummed upstream-input manifest and verification of the frozen products notebook 11 reads.

Notebook 11 reads only:

* the local MERFISH release(s) (raw, never modified),
* frozen notebook 06–09 products (verified against their MD5SUMS.txt),
* the read-only notebook 10 *registered* snapshot ``results/frozen/nb10_registered_20261207``
  (copies under ``exports/``) and, for the 2026-12-08 extension, the NB10 final freeze's stored copy
  of the Notebook 11 handoff (``nb10_final_20261208/live/.../handoff_nb11``). Live notebook 10
  files are never read.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .mtg_merfish import PROJECT

NB10_SNAPSHOT = "results/frozen/nb10_registered_20261207"

#: (role, path relative to the project root, upstream freeze whose MD5SUMS.txt must list it or None)
INPUTS = [
    ("MERFISH MTG release (all donors)", "data/raw/sea-ad/merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad", None),
    ("MERFISH MEC specimen (H24.30.005; inventory only)", "data/raw/sea-ad/merfish/MEC/1444201261_MEC_mapped.h5ad", None),
    ("MERFISH HPF specimen (H24.30.005; inventory only)", "data/raw/sea-ad/merfish/HPF/1444211893_HPF_mapped.h5ad", None),
    ("progression scores (Global / Local PS)", "data/raw/sea-ad/multiregion_2026/Global_and_Local_CPS.20260105.csv",
     "nb06_foundation_20261202"),
    ("NB06 cognitive resilience phenotypes", "data/derivatives/sea-ad/resilience/donor_resilience_phenotypes.csv",
     "nb06_foundation_20261202"),
    ("NB06 phenotype specification", "data/derivatives/sea-ad/resilience/resilience_phenotype_spec.json",
     "nb06_foundation_20261202"),
    ("NB08 anatomical measurement interface (QNP, MRI)",
     "data/derivatives/sea-ad/anatomical_resilience/anatomical_measurement_interface.csv.gz", "nb08_final_20261203"),
    ("NB09 informative donors", "data/derivatives/sea-ad/biological_anatomical_resilience/informative_donor_biology.csv",
     "nb09_final_20261204"),
    ("NB09 discordant donors", "data/derivatives/sea-ad/biological_anatomical_resilience/discordant_donors.csv",
     "nb09_final_20261204"),
    ("NB10 hypothesis handoff (snapshot copy)", f"{NB10_SNAPSHOT}/exports/cellular_hypothesis_registry.csv",
     "nb10_registered_20261207"),
    ("NB10 readiness mapping (snapshot copy)", f"{NB10_SNAPSHOT}/exports/cellular_readiness_mapping.csv",
     "nb10_registered_20261207"),
    ("NB10 donor x region yield components (snapshot copy)",
     f"{NB10_SNAPSHOT}/exports/donor_region_yield_components.csv", "nb10_registered_20261207"),
]

#: final upstream freezes whose every listed file must still verify
FROZEN = ["nb06_foundation_20261202", "nb07_final_20261203", "nb08_final_20261203", "nb09_final_20261204",
          "nb10_registered_20261207", "nb10_final_20261208"]

#: entries of a snapshot that list a *living* document, verified against the snapshot's stored copy instead
#: (NB10 extended docs/cellular_specialization.md after its registered snapshot; see nb10_final README)
LIVING = {"nb10_registered_20261207": {"docs/cellular_specialization.md":
                                       "results/frozen/nb10_registered_20261207/docs/cellular_specialization.md"}}

#: NB10 final freeze: the Notebook 11 handoff (read from the freeze's stored copies, never the live tree)
NB10_FINAL = "results/frozen/nb10_final_20261208"
NB10_HANDOFF = f"{NB10_FINAL}/live/data/derivatives/sea-ad/cellular_specialization/handoff_nb11"


def _digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _md5sums(freeze: str) -> dict[str, str]:
    path = PROJECT / "results/frozen" / freeze / "MD5SUMS.txt"
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            md5, rel = line.split(maxsplit=1)
            out[rel.strip()] = md5
    return out


def snapshot_copy_md5(rel: str) -> str | None:
    """MD5 of the live file that a NB10 snapshot copy was taken from (MD5SUMS lists live paths)."""
    name = Path(rel).name
    for live, md5 in _md5sums("nb10_registered_20261207").items():
        if Path(live).name == name:
            return md5
    return None


def build_manifest() -> pd.DataFrame:
    rows = []
    for role, rel, freeze in INPUTS:
        p = PROJECT / rel
        md5 = _digest(p, "md5")
        listed = None
        if freeze == "nb10_registered_20261207":
            listed = snapshot_copy_md5(rel)
        elif freeze:
            listed = _md5sums(freeze).get(rel)
        rows.append({
            "role": role, "path": rel, "bytes": p.stat().st_size,
            "sha256": _digest(p, "sha256"), "md5": md5,
            "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "upstream_freeze": freeze or "", "freeze_md5": listed or "",
            "matches_freeze": (md5 == listed) if freeze else None,
        })
    return pd.DataFrame(rows)


def verify_frozen() -> pd.DataFrame:
    """``md5sum -c`` of every final upstream freeze (paths are relative to the project root)."""
    rows = []
    for freeze in FROZEN:
        listed = _md5sums(freeze)
        living = LIVING.get(freeze, {})
        bad = []
        for rel, md5 in listed.items():
            path = PROJECT / living.get(rel, rel)
            if not path.exists() or _digest(path, "md5") != md5:
                bad.append(rel)
        rows.append({"freeze": freeze, "files": len(listed), "failures": len(bad), "failed_paths": ";".join(bad),
                     "verified_from_stored_copy": ";".join(living)})
    return pd.DataFrame(rows)


def environment() -> dict:
    import importlib.metadata as md
    import platform
    pkgs = {}
    for name in ("numpy", "scipy", "pandas", "h5py", "matplotlib", "anndata", "scanpy", "squidpy", "shapely",
                 "scikit-learn", "pyarrow"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT, capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = None
    return {"python": platform.python_version(), "packages": pkgs, "git_head": commit,
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}


def write(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir.mkdir(parents=True, exist_ok=True)
    man = build_manifest()
    fro = verify_frozen()
    man.to_csv(out_dir / "nb11_input_manifest.csv", index=False)
    fro.to_csv(out_dir / "nb11_frozen_verification.csv", index=False)
    (out_dir / "nb11_environment.json").write_text(json.dumps(environment(), indent=2))
    return man, fro
