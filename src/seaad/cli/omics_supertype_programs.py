"""Build notebook 10's supertype-resolved programme counts and relative scores from the local pseudobulk objects."""

from __future__ import annotations

from pathlib import Path

from acquisition.fetch_seaad_omics_inventory import find_project_root
from omics.supertype_programs import build


def main() -> int:
    prov = build(find_project_root(Path.cwd()))
    print("wrote data/derivatives/sea-ad/cellular_specialization/", prov["rows"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
