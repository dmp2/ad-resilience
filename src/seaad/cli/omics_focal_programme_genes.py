"""Stage 10D (notebook 10): gene-level resolution of the respiratory-chain assembly and chaperone-folding observations."""

from __future__ import annotations

from pathlib import Path

from acquisition.fetch_seaad_omics_inventory import find_project_root
from omics.focal_programme_genes import build


def main() -> int:
    prov = build(find_project_root(Path.cwd()))
    print("wrote data/derivatives/sea-ad/cellular_specialization/final_10d/", prov["rows"])
    for k, v in prov["checks"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
