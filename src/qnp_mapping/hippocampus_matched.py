"""Matched-support hippocampal localization: physically calibrated independent, fixed and narrow
depth searches (``MatchedJob``, ``scan``; formerly ``map_qnp_hippocampus_stage3.py``).
"""

import json

import numpy as np

from qnp_mapping.hippocampus_job import HALO_FORMATION, MappingJob, QC, ROOT as STAGE2
from qnp_mapping.hippocampus_preparation import write_json
from qnp_mapping.hippocampus_sections import loaded, section_inputs
from qnp_mapping.hippocampus_measures import REFERENCE_MM, indexed_reference, joint
from section_mapping.alignment import Similarity2D
from section_mapping.regional_records import relative_affine
from section_mapping.stacking import distinct_minima, make_scorer, search_depths

ROOT = STAGE2.with_name("stage3")
OUTPUT = QC.with_name("stage3")
ANCHORS = {
    ("H20.33.034", "L"): ("GFAP", -36.5, ("GFAP", "AT", "ASYN")),
    ("H20.33.034", "R"): ("AT", -40.5, ("AT", "GFAP", "I6")),
    ("H20.33.043", "L"): ("AT", -16., ("AT", "I6", "ASYN")),
    ("H20.33.043", "R"): ("GFAP", -14.5, ("GFAP", "I6", "ASYN")),
}


def read(path):
    return json.loads(path.read_text())


def delta_angle(angle, center):
    return (angle - center + 180) % 360 - 180


class MatchedJob(MappingJob):
    anatomical_censoring = "annotation"

    def __init__(self, donor, side, *, routine=None, **inputs):
        if routine is not None:
            super().__init__(donor, side, **inputs)
            self.previous = None
            self.selected = self.hip + (self.ec if self.context else [])
            self.supervision_context = self.context
            self.stains = routine["stains"]
            self.all_stains = routine["all_stains"]
            self.outlines = routine["outlines"]
            self.anchor = self.anchor_y = self.calibration = self.common_scale = None
            self.atlas_cache = self.output / "planes"
            self.device = routine["device"]
            return
        super().__init__(donor, side, reuse_restricted=True)
        self.device = "cuda"
        self.previous = self.output
        self.output = ROOT / self.name
        self.qc = OUTPUT / self.name
        self.output.mkdir(parents=True, exist_ok=True)
        self.qc.mkdir(parents=True, exist_ok=True)
        self.selected = self.hip + (self.ec if self.context else [])
        self.supervision_context = self.context
        self.anchor, self.anchor_y, self.stains = ANCHORS[donor, side]
        baseline = read(self.previous / self.anchor / f"supervised_full_y{self.anchor_y:+06.1f}" / "fit.json")
        self.calibration = Similarity2D.from_dict(baseline["affine_summary_qnp_to_mni_plane"])
        self.common_scale = min(self.calibration.scale, 1.5)
        # Keep the archived outline frame chain. The exact historical poses are copied on demand.
        outline = self.previous / "outline_poses.json"
        self.outlines = read(outline) if outline.exists() else None
        if not self.context:
            # This is the same selected atlas measure as Stage 2.
            self.atlas_cache = self.previous / "planes"
        else:
            self.atlas_cache = self.output / "planes"
        write_json(self.output / "calibration.json", {
            "source": str(self.previous / self.anchor / f"supervised_full_y{self.anchor_y:+06.1f}" / "fit.json"),
            "stain": self.anchor, "stage2_scale": self.calibration.scale, "fixed_scale": self.common_scale,
            "narrow_bounds": list(self.narrow_bounds), "atlas_label_ids": self.selected,
            "orientation": ("candidate branch only; unresolved" if (donor, side) == ("H20.33.043", "R")
                            else "Stage 2 anatomically reviewed branch, propagated via archived outline poses"),
        })

    @property
    def narrow_bounds(self):
        # Historical empirically inspected upper bound, ±5% sensitivity to the reviewed block calibration.
        return max(.8, self.common_scale * .95), min(1.5, self.common_scale * 1.05)

    def plane(self, y, compressed=False):
        if compressed:
            archive = self.atlas_cache / f"y{y:+06.1f}" / "joint_1mm.npz"
            if archive.exists():
                a = loaded(archive)
                return a["X"][:, :2], a["nu"], np.asarray(json.loads(str(a["metadata_json"]))["atlas_label_ids"])
        X, nu, codes = super().plane(y)
        active = np.isin(codes, self.selected)
        keep = nu[:, active].sum(1) > 0
        X, nu, codes = X[keep], nu[keep][:, active], codes[active]
        if compressed and len(X):
            directory = self.output / "planes" / f"y{y:+06.1f}"
            joint(np.column_stack((X, np.zeros(len(X)))), nu, directory, {
                "feature_names": [self.codes[int(c)] for c in codes], "atlas_label_ids": codes.tolist(),
                "native_particles": len(X), "MNI_y_mm": y, "coordinate_space": "MNI x,z mm"}, self.device, scales=(1.,))
            a = loaded(directory / "joint_1mm.npz")
            return a["X"][:, :2], a["nu"], codes
        return X, nu, codes

    def section(self, stain, family="appearance", h=.5):
        if family != "appearance":
            return super().section(stain, family, h)
        output = self.output / stain / "matched_od"
        archive = output / f"joint_{h:g}mm.npz"
        if not archive.exists():
            native, crop, _rgb, historical = section_inputs(self.crop_id(stain), particles=self.particles)
            masks = dict(zip(historical["annotation_names"], historical["annotation_masks"]))
            formation = np.logical_or.reduce([m for n, m in masks.items() if n.rsplit("-", 1)[0] in HALO_FORMATION])
            ec_masks = [m for n, m in masks.items() if n.rsplit("-", 1)[0] == "EC"]
            ec = np.logical_or.reduce(ec_masks) & native["tissue"] if self.context and ec_masks else np.zeros_like(formation)
            formation &= native["tissue"]
            matched = formation | ec
            px = crop["pixel_size_mm_rc"]
            labels = np.where(matched, native["appearance_labels"], 0)
            X, nu, reference_px = indexed_reference(labels, px, 4, REFERENCE_MM)
            joint(X, nu, output, {"feature_names": super().section(stain)["feature_names"].tolist(),
                  "native_particles": int(np.count_nonzero(labels)), "reference_mm_rc": reference_px,
                  "coordinate_space": "native crop x,y mm",
                  "support_area_mm2": {name: float(mask.sum() * np.prod(px)) for name, mask in
                                       (("acquired", native["tissue"]), ("HALO_formation", formation),
                                        ("HALO_EC", ec), ("matched_OD", matched))},
                  "appearance": "archived four section-local RGB OD cluster assignments"}, self.device, scales=(1., .5))
        return loaded(archive)

    def orient(self, stain):
        if self.calibration is None:
            return None, None
        if stain == self.anchor:
            return self.calibration.theta_deg, self.calibration.flip
        if self.outlines:
            poses = self.outlines["stain_to_neun_crop_mm"]
            matrix = self.calibration.matrix @ relative_affine(poses[stain], poses[self.anchor])[:2, :2]
            return np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])), bool(np.linalg.det(matrix) < 0)
        # Unresolved side: saved starts are separate candidate branches.
        record = read(self.previous / stain / "scan.json")
        pose = min(record["fine"], key=lambda row: row["score"])["pose"]
        return pose["theta_deg"], pose["flip"]


def rank(job, stain, depths, compressed, mode):
    X, nu, _ = job.target_scan(stain, 1. if compressed else .5)
    scorer = make_scorer(X, nu, (2., 1., .5))
    measures = [job.source_scan(job.plane(y, compressed), stain) for y in depths]
    settings = dict(job.search)
    center, flip = job.orient(stain)
    options = {}
    if mode != "independent":
        if center is None:
            raise ValueError("Locked localization requires a reviewed orientation and scale")
        if mode in ("fixed", "narrow"):
            settings["scale_bounds"] = ((job.common_scale,) * 2 if mode == "fixed" else job.narrow_bounds)
            settings["scale_grid"] = sorted(set([*settings["scale_bounds"], job.common_scale]))
        options = {"flips": [flip], "thetas": center + np.arange(-45., 46., 15.)}
    rows = []
    for y, fits in zip(depths, search_depths(scorer, measures, settings, **options)):
        valid = [r for r in fits if mode == "independent" or
                 (r[1].flip == flip and abs(delta_angle(r[1].theta_deg, center)) <= 60.)]
        if valid:
            score, pose = valid[0]
            rows.append({"y_mm": y, "score": score, "pose": pose.as_dict(),
                         "orientation_delta_deg": None if center is None else float(delta_angle(pose.theta_deg, center))})
    return rows


def scan(job, stains, *, modes=("independent", "fixed", "narrow"), filename="profiles.json", prepare_matched=True):
    valid = [float(y) for y in job.ys if np.isin(job.labels[:, job.plane_index(y), :], job.hip).any()
             and len(job.plane(y)[0]) >= 10 and (not job.context or np.isin(job.plane(y)[2], job.ec).any())]
    if not valid:
        raise ValueError("No coronal planes contain the configured fitting anatomy")
    coarse = sorted(set([*valid[::6], valid[-1]]))
    for stain in stains:
        if prepare_matched:
            job.section(stain)
        dest = job.output / stain / filename
        if dest.exists():
            continue
        profiles = {}
        for mode in modes:
            first = rank(job, stain, coarse, True, mode)
            if not first:
                raise ValueError(f"No valid coarse {mode} candidates for {stain}")
            seeds = distinct_minima([r["y_mm"] for r in first], [r["score"] for r in first], 2, 6.)
            centers = seeds if job.anchor_y is None else [*seeds, job.anchor_y]
            fine = [y for y in valid if any(abs(y - s) <= 3. for s in centers)]
            final = rank(job, stain, fine, False, mode)
            if not final:
                raise ValueError(f"No valid fine {mode} candidates for {stain}")
            best = min(final, key=lambda r: r["score"])
            profiles[mode] = {"coarse": first, "fine": final, "best": best}
            print(job.name, stain, mode, best["y_mm"], round(best["score"], 4),
                  round(best["pose"]["scale"], 3), best["pose"]["flip"], flush=True)
        center, flip = job.orient(stain)
        write_json(dest, {"orientation_center_deg": None if center is None else float(center), "locked_flip": flip, "valid_depth_range_mm": [valid[0], valid[-1]],
                          "modes": profiles})


