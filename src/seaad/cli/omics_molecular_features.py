"""Build notebook 07's within-cell-type molecular features (pathway scores, gene log-CPM)."""

from __future__ import annotations

import argparse
from pathlib import Path

from acquisition.fetch_seaad_omics_inventory import find_project_root
from omics.molecular_features import build, build_neuronal, export_library_scores, export_merfish_neuronal, export_spatial_panels


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-neuronal", action="store_true", help="only the neuronal features (authorized 2026-12-03 acquisition)")
    ap.add_argument("--only-refinement", action="store_true",
                    help="only the notebook 07 refinement outputs (library-level scores, MERFISH fractions)")
    args = ap.parse_args(argv)
    root = find_project_root(Path.cwd())
    if args.only_neuronal:
        build_neuronal(root)
        return 0
    if args.only_refinement:
        print(export_library_scores(root), "library score rows;", export_merfish_neuronal(root), "MERFISH rows")
        return 0
    prov = build(root)
    export_spatial_panels(root)
    export_library_scores(root)
    export_merfish_neuronal(root)
    build_neuronal(root)
    print("wrote data/derivatives/sea-ad/molecular/ (", len(prov["inputs_sha256"]), "inputs )")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
