#!/usr/bin/env python3
"""Map a regional QNP specimen into an anatomical reference, in a dedicated writable run directory.

One entry point for every region and reference (``configs/qnp_regions.yaml``):

* ``--reference ahrav2`` (default): the population atlas.  Stages prepare, particles, align,
  locate, fit, compose, qc and graph run the MTG or hippocampal adapter.  Cortical ``locate
  --plane-scan`` adds the oblique-plane scan; cortical ``qc`` evaluates every fit anatomically.
* ``--reference donor_flair``: the donor's postmortem MRI.  ``--stage reference`` prepares the
  scan once (inspect, support, register, qc, landmarks; writes only the reference directory);
  locate, graph and compose then map the saved specimen measures into it.

Figures for every reference: ``python -m visualization.cli anatomy``.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import yaml

from config_setup.project_config import load_config, project_root, resolve_path
from config_setup.qnp_jobs import deep_merge, resolve_qnp_job
from section_mapping.ants_registration import MissingOptionalDependency
from section_mapping.regional_records import file_sha256, open_run, regional_run_graph, resolve_specimen, write_json

PROJECT = Path(__file__).resolve().parents[2]
ROUTINE_STAGES = ("prepare", "particles", "align", "locate")
REFERENCE_STEPS = ("inspect", "support", "register", "qc", "landmarks")
# Keys that only describe other references; kept out of the AHRAv2 run identity so that runs
# initialized before references were configured still reopen.
REFERENCE_ONLY = ("reference", "roi", "reference_labels", "reference_fit", "section_order_hypothesis",
                  "assumed_section_spacing_um")


def mtg_job(config, specimen, run):
    """Keep the legacy MTG input policy and replace its artifact destinations."""
    job_id = specimen["legacy_job"]
    legacy = config.get("qnp_section_inputs", {}).get(job_id, {})
    inputs = specimen.get("input", {})
    block = deep_merge(legacy, inputs)
    if "stains" in inputs:
        block["stains"] = inputs["stains"]
    block["donor"] = specimen["donor"]
    block["region"] = specimen["acquisition_region"]
    destinations = {
        "particle_dir": str(run / "particles"),
        "qc_dir": str(run / "qc"),
        "alignment": {"output_dir": str(run / "alignment")},
        "atlas_scan": {
            "output_dir": str(run / "atlas_scan"),
            "export": {"stacking_dir": str(run / "registration_inputs"),
                       **{key: str(run / "registration_inputs" / "planes" / "{plane_id}" / name) for key, name in (
                           ("source_npz", "ahrav2_tissue_plane.npz"), ("target_npz", "qnp_consensus_in_plane.npz"),
                           ("qc_points_npz", "qnp_ribbon_points_in_plane.npz"))}},
            "stacking": {
                "output_dir": str(run / "localization"),
                "compressed_dir": str(run / "compressed"),
            },
        },
    }
    configured = {**config, "qnp_section_inputs": {job_id: deep_merge(block, destinations)}}
    # A frontal atlas must replace the inherited temporal region table and its origin.
    fine_regions = inputs.get("atlas_scan", {}).get("fine_regions")
    if fine_regions is not None:
        defaults = dict(config["qnp_section_defaults"])
        defaults["atlas_scan"] = dict(defaults["atlas_scan"], fine_regions={})
        configured["qnp_section_defaults"] = defaults
        configured["qnp_section_inputs"][job_id]["atlas_scan"]["fine_regions"] = fine_regions
    return resolve_qnp_job(configured, job_id)


def run_mtg(config, specimen, run, stage, review, plane_scan=None):
    from qnp_mapping.particles import run_inventory, run_particles

    job = mtg_job(config, specimen, run)
    if stage == "prepare":
        qc = Path(job["qc_dir"])
        qc.mkdir(parents=True, exist_ok=True)
        run_inventory(config, job, qc)
    elif stage == "particles":
        run_particles(config, job)
    elif stage == "align":
        from qnp_mapping.multistain import run_alignment

        run_alignment(config, job)
    else:
        from qnp_mapping.regional_cortex import run_mapping

        run_mapping(config, specimen, run, job, stage, review, plane_scan=plane_scan)


def run_hippocampus(config, specimen, run, stage, review):
    if stage not in {"prepare", "particles"}:
        from qnp_mapping.regional_hippocampus import alignment, run_mapping

        if stage == "align":
            alignment(specimen, run)
        else:
            run_mapping(config, specimen, run, stage, review)
        return

    from qnp_mapping.hippocampus_preparation import inventory, process_slide
    from qnp_mapping.hippocampus_measures import sections

    crops = run / "crops"
    if stage == "particles":
        manifests = json.loads((crops / "section_manifest.json").read_text())
        identifiers = {crop["id"] for slide in manifests for crop in slide["crops"]
                       if crop["hemisphere"] == specimen["hemisphere"]}
        if not identifiers:
            raise ValueError(f"No verified {specimen['hemisphere']} crops are ready for particle construction")
        sections(specimen["device"], identifiers, derivatives=crops, output=run / "particles")
        return

    region = specimen["acquisition_region"]
    objects = inventory(donors=(specimen["donor"],), region=region, project=project_root(config))
    write_json(run / "qc" / "inventory.json", objects)
    stems = set(specimen["slides"].values())
    slides = {Path(row["local_path"]).stem: Path(row["local_path"]) for row in objects
              if row["key"].endswith(".svs") and Path(row["local_path"]).stem in stems}
    missing = stems - slides.keys()
    if missing:
        raise ValueError(f"Slides missing from the acquisition manifest: {sorted(missing)}")
    prep = yaml.safe_load(resolve_path(config, specimen["preparation_config"]).read_text())
    settings = deep_merge(config["qnp_section_defaults"], prep)
    settings = deep_merge(settings, specimen.get("input", {}))
    records = []
    for stem, path in slides.items():
        vectors = [Path(row["local_path"]) for row in objects if row["key"].split("/")[2] == stem
                   and row["key"].endswith(".annotations")]
        missing_files = [str(p) for p in [path, *vectors] if not p.is_file()]
        if missing_files:
            raise FileNotFoundError(f"Acquire the following raw files before preparation: {missing_files}")
        records.append(process_slide(path, vectors, settings, derivatives=crops,
                                     qc=run / "qc", region=region))
    write_json(crops / "section_manifest.json", records)
    from qnp_mapping.hippocampus_atlas import prepare_atlas

    prepare_atlas(config, specimen, run)


def retain_reference(specimen, run, review):
    if specimen["adapter"] == "mtg":
        mapping = run / "reference_based" / "consolidation.json"
    else:
        case = f"{specimen['donor']}_{specimen['hemisphere']}"
        mapping = run / "localization" / case / "consolidation.json"
    if review.get("mapping_sha256") != file_sha256(mapping):
        raise ValueError("Retaining a reference requires the current consolidation SHA-256")
    if json.loads(mapping.read_text())["status"] != "reference_based":
        raise ValueError("Only an existing reference mapping can be retained")
    write_json(run / "retained_reference.json", {"mapping": str(mapping), "review": review})


def write_graph(run):
    """Realized transformation graph of the run's saved records; nothing is recomputed."""
    from section_mapping.transform_graph import check, normalize

    graph = check(normalize(regional_run_graph(run)))
    write_json(run / "transform_graph.json", graph)
    print(f"{len(graph['nodes'])} spaces, {len(graph['edges'])} transforms -> {run / 'transform_graph.json'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/qnp_regions.yaml")
    parser.add_argument("--job", required=True)
    parser.add_argument("--reference", help="Anatomical reference under references: (default: the job's, else ahrav2)")
    parser.add_argument("--stage", choices=("reference", "prepare", "particles", "align", "locate", "fit", "compose",
                                            "qc", "graph", "run"),
                        required=True, help="reference: prepare a donor-MRI reference for the job's donor; "
                                            "graph: write the run's realized transformation graph from its saved records")
    parser.add_argument("--steps", nargs="+", choices=REFERENCE_STEPS, default=list(REFERENCE_STEPS),
                        help="Reference preparation steps for --stage reference (default: all, in order)")
    parser.add_argument("--start-at", choices=ROUTINE_STAGES, default="prepare",
                        help="First compatible stage for --stage run")
    parser.add_argument("--review", type=Path, help="Anatomical review JSON, separate from configuration")
    parser.add_argument("--run-dir", type=Path, help="Run directory (all stages except reference)")
    parser.add_argument("--plane-scan", nargs="?", const="grid", choices=("grid", "dense"),
                        help="Cortical locate: also scan oblique atlas planes (atlas_scan pitch x yaw x y grid; "
                             "dense: the configured basin re-search) into <run>/atlas_scan")
    args = parser.parse_args(argv)
    if args.review and args.stage not in {"locate", "fit", "compose"}:
        parser.error("--review applies to locate, fit or compose")
    if args.plane_scan and args.stage not in {"locate", "run"}:
        parser.error("--plane-scan applies to locate")
    if args.stage != "reference" and args.run_dir is None:
        parser.error(f"--stage {args.stage} requires --run-dir")
    try:
        mapping = yaml.safe_load(args.config.read_text())
        specimen = resolve_specimen(mapping, args.job)
        reference_name = args.reference or specimen.get("reference", "ahrav2")
        atlas = reference_name == "ahrav2"
        if args.stage in {"fit", "compose"} and atlas and args.review is None:
            raise ValueError(f"--stage {args.stage} requires --review")
        if not atlas and args.review:
            raise ValueError("Donor-MRI placements are exploratory; no review JSON applies to them")
        review = json.loads(args.review.read_text()) if args.review else None
        if args.review and (not isinstance(review, dict) or not review.get("decision")):
            raise ValueError("Review JSON requires a decision")
        if review and args.stage == "locate" and specimen["adapter"] != "hippocampus":
            raise ValueError("MTG reviews are used during fit or compose")
        if review and review["decision"] == "withhold" and not str(review.get("reason") or "").strip():
            raise ValueError("Withholding a placement requires an anatomical reason")
        project_config = Path(specimen["project_config"])
        if not project_config.is_absolute():
            project_config = args.config.resolve().parent / project_config
        config = load_config(project_config)
        if not atlas:
            from qnp_mapping.regional_native import prepare_reference, reference_record, run_reference_mapping

            reference = reference_record(mapping, reference_name, specimen["donor"])
            if args.stage == "reference":
                prepare_reference(config, mapping, reference, specimen["donor"], args.steps)
                return
            side, hemisphere = reference.get("side"), specimen.get("hemisphere")
            if side and hemisphere and hemisphere != side:
                raise ValueError(f"{reference_name} covers only the {side} hemisphere; {args.job} is {hemisphere}")
            identity = {**specimen, "reference": reference,
                        "config_sha256": {str(project_config.resolve()): file_sha256(project_config)}}
            run = open_run(args.run_dir, identity)
            run_reference_mapping(config, mapping, reference, specimen, run, args.stage)
            return
        if args.stage == "reference":
            raise ValueError("AHRAv2 needs no reference preparation; its caches are built by the adapter's prepare stage")
        if specimen["adapter"] not in {"mtg", "hippocampus"}:
            raise ValueError(f"{args.job} has no AHRAv2 adapter ({specimen['adapter']}); use a donor reference")
        specimen = {k: v for k, v in specimen.items() if k not in REFERENCE_ONLY}
        inputs = [project_config.resolve()]
        inputs.extend(resolve_path(config, specimen[key]) for key in ("preparation_config", "fitting_config")
                      if key in specimen)
        signatures = {str(path): file_sha256(path) for path in inputs}
        identity = {**specimen, "config_sha256": signatures}
        fine_regions = specimen.get("input", {}).get("atlas_scan", {}).get("fine_regions")
        if fine_regions:
            identity["ordered_atlas_regions"] = list(fine_regions)
        run = open_run(args.run_dir, identity)
        runners = {"mtg": run_mtg, "hippocampus": run_hippocampus}
        runner = runners[specimen["adapter"]]
        if args.plane_scan:
            if specimen["adapter"] != "mtg":
                raise ValueError("--plane-scan applies to cortical (mtg-adapter) jobs")
            runner = partial(run_mtg, plane_scan=args.plane_scan)
        stages = (ROUTINE_STAGES[ROUTINE_STAGES.index(args.start_at):]
                  if args.stage == "run" else (args.stage,))
        for stage in stages:
            if stage == "graph":
                write_graph(run)
            elif stage == "compose" and review["decision"] == "retain":
                retain_reference(specimen, run, review)
            else:
                runner(config, specimen, run, stage, review)
        if args.stage in {"run", "locate"}:
            print("Review localization QC before selecting a candidate or setting calibration.")
    except (KeyError, ValueError, FileNotFoundError, MissingOptionalDependency) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
