#!/usr/bin/env python3
"""Restricted Brodmann hippocampus mapping with the MTG scan and native xIV driver."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import yaml

from config_setup.project_config import load_config
from prepare_qnp_hippocampus import DERIVATIVES, QC_ROOT, write_json
from qnp_hippocampus_stage1_qc import loaded
from reconcile_qnp_hippocampus import OUTPUT as STAGE1, joint
from section_mapping.stacking import distinct_minima, make_scorer, noise_delta, search_depths, window

ROOT = DERIVATIVES / "stage2"
QC = QC_ROOT / "stage2"
STAINS = ("NEUN", "LFB", "GFAP", "AT", "I6", "ASYN")
HALO_FORMATION = ("CA1", "CA2", "CA3", "CA4", "DG", "SB")


class MappingJob:
    def __init__(self, donor, side, *, reuse_restricted=False, block="A12",
                 derivatives=DERIVATIVES, particles=STAGE1, output_root=ROOT, qc_root=QC,
                 config=None, settings=None, atlas_cfg=None, context=None, atlas_root=None,
                 slide_stems=None):
        self.donor, self.side = donor, side
        self.block, self.derivatives, self.particles = block, derivatives, particles
        self.slide_stems = slide_stems or {}
        self.name = f"{donor}_{side}"
        self.output = output_root / self.name
        self.qc = qc_root / self.name
        if not reuse_restricted:
            self.output.mkdir(parents=True, exist_ok=True)
            self.qc.mkdir(parents=True, exist_ok=True)
        self.config = config if config is not None else load_config("configs/project_config.yaml")
        self.settings = settings if settings is not None else yaml.safe_load(Path("configs/qnp_hippocampus_stage2.yaml").read_text())
        self.model = self.config["registrations"][self.settings["model_from_registration"]]["model"]
        self.search = self.config["qnp_section_defaults"]["atlas_scan"]["stacking"]["search"]
        self.atlas_cfg = (atlas_cfg if atlas_cfg is not None else
                          yaml.safe_load(Path("configs/qnp_hippocampus.yaml").read_text())["atlas"])
        atlas = (atlas_root if atlas_root is not None else derivatives / "atlas") / "brodmann"
        image = nib.load(atlas / "canonical_labels.nii.gz")
        self.labels = np.asanyarray(image.dataobj)
        self.affine = image.affine
        if not np.allclose(self.affine[:3, :3], np.eye(3) * .5):
            raise ValueError("Expected the native 500 µm Brodmann coronal lattice")
        self.spacing = float(self.affine[1, 1])
        self.axes = [np.arange(n) * self.spacing + self.affine[i, 3] for i, n in enumerate(self.labels.shape)]
        info = json.loads((atlas / "manifest.json").read_text())
        self.codes = {int(i): meta["name"] or f"code {i}" for i, meta in info["canonical_codes"].items()}
        self.hip = self.atlas_cfg["hippocampus_codes"]
        self.ec = self.atlas_cfg["entorhinal_codes"]
        self.context = donor in self.settings["context_donors"] if context is None else context
        if reuse_restricted:
            regional = nib.load(self.output / "restricted_brodmann.nii.gz")
            if regional.shape != self.labels.shape or not np.allclose(regional.affine, self.affine):
                raise ValueError("Saved regional source does not share the native atlas frame")
            self.restricted = np.asanyarray(regional.dataobj)
            manifest = json.loads((self.output / "regional_source.json").read_text())
            self.ys = np.asarray(manifest["y_native_planes_mm"])
        else:
            self.restricted = self.restrict()

    def restrict(self):
        ipsilateral = (self.axes[0] < 0) if self.side == "L" else (self.axes[0] > 0)
        hip = np.isin(self.labels, self.hip) & ipsilateral[:, None, None]
        keep = hip.copy()
        if self.context:
            distance = ndi.distance_transform_edt(~hip, sampling=self.spacing)
            neighboring = self.ec + self.settings["adjacent_codes"]
            keep |= np.isin(self.labels, neighboring) & (distance <= self.settings["medial_temporal_radius_mm"])
            adjacent_distance = ndi.distance_transform_edt(~keep, sampling=self.spacing)
            keep |= ((self.labels == self.settings["local_white_matter_code"])
                     & (adjacent_distance <= self.settings["white_matter_radius_mm"]))
        keep &= ipsilateral[:, None, None]
        idx = np.flatnonzero(hip.any(axis=(0, 2)))
        pad = float(self.settings["anterior_posterior_padding_mm"])
        ymin, ymax = self.axes[1][idx[[0, -1]]] + [-pad, pad]
        self.ys = self.axes[1][(self.axes[1] >= ymin) & (self.axes[1] <= ymax) & keep.any(axis=(0, 2))]
        keep[:, (self.axes[1] < ymin) | (self.axes[1] > ymax), :] = False
        values = np.where(keep, self.labels, 0)
        present = np.unique(values[keep])
        path = self.output / "restricted_brodmann.nii.gz"
        if not path.exists():
            nib.save(nib.Nifti1Image(values, self.affine), path)
        write_json(self.output / "regional_source.json", {"hemisphere": self.side, "context": self.context,
                   "y_native_planes_mm": self.ys.tolist(), "settings": self.settings,
                   "canonical_codes": {int(code): self.codes[int(code)] for code in present}})
        return values

    def slide_stem(self, stain):
        return self.slide_stems.get(stain, f"{self.donor}-{self.block}-{stain}")

    def crop_id(self, stain):
        return f"{self.slide_stem(stain)}_{self.side}"

    def crop_path(self, stain):
        return self.derivatives / self.donor / self.slide_stem(stain) / self.crop_id(stain)

    def section(self, stain, family="appearance", h=.5):
        return loaded(self.particles / "sections" / self.crop_id(stain) / family / f"joint_{h:g}mm.npz")

    def plane(self, y, compressed=False):
        y_index = self.plane_index(y)
        grid = self.restricted[:, y_index, :]
        i, k = np.nonzero(grid)
        labels, inv = np.unique(grid[i, k], return_inverse=True)
        code = np.zeros((len(i), len(labels)))
        code[np.arange(len(i)), inv] = self.spacing**2
        X = np.column_stack([self.axes[0][i], self.axes[2][k], np.zeros(len(i))])
        if compressed and len(i):
            directory = self.output / "planes" / f"y{y:+06.1f}"
            joint(X, code, directory, {"feature_names": [self.codes[int(c)] for c in labels],
                  "atlas_label_ids": labels.tolist(), "native_particles": len(X), "MNI_y_mm": float(y),
                  "reference": "native restricted Brodmann plane", "coordinate_space": "MNI x,z mm"}, "cuda", scales=(1.,))
            a = loaded(directory / "joint_1mm.npz")
            return a["X"][:, :2], a["nu"], labels
        return X[:, :2], code, labels

    def plane_index(self, y):
        return int(round((y - self.affine[1, 3]) / self.spacing))

    def target_scan(self, stain, h, include_context=True):
        if stain == "LFB":
            od = self.section(stain, h=h)
            return od["X"][:, :2], od["w"][:, None], "outline"
        a = self.section(stain, family="halo", h=h)
        # CA1–4, DG and SB share an approximate formation projection. For the
        # context donor, the supported EC union provides a second scan channel.
        indices = {name.rsplit("-", 1)[0]: i for i, name in enumerate(a["feature_names"])}
        nu = a["nu"][:, [indices[name] for name in HALO_FORMATION]].sum(1, keepdims=True)
        feature = "positive HALO hippocampal formation union"
        if include_context and self.context:
            nu = np.column_stack([nu, a["nu"][:, indices["EC"]]])
            feature += " and EC union"
        keep = nu.sum(1) > 0
        return a["X"][keep, :2], nu[keep], feature

    def source_scan(self, plane, stain):
        x, nu, codes = plane
        if stain == "LFB":
            mass = nu.sum(1, keepdims=True)
        else:
            mass = self.project_scan(nu, codes)
        keep = mass.sum(1) > 0
        return x[keep], mass[keep]

    def project_scan(self, nu, codes):
        formation = nu[:, np.isin(codes, self.hip)].sum(1, keepdims=True)
        if self.context:
            return np.column_stack([formation, nu[:, np.isin(codes, self.ec)].sum(1)])
        return formation


def scan(job):
    summaries = {}
    valid_y = [float(y) for y in job.ys if np.isin(job.restricted[:, job.plane_index(y), :], job.hip).any()]
    stride = int(job.settings["coarse_step_mm"] / job.spacing)
    coarse = sorted(set(valid_y[::stride] + valid_y[-1:]))
    planes = {y: job.plane(y, compressed=True) for y in coarse}
    for stain in STAINS:
        path = job.output / stain / "scan.json"
        if path.exists():
            summaries[stain] = json.loads(path.read_text())
            continue
        px, mu, feature = job.target_scan(stain, 1.)
        coarse_scores = search_depths(make_scorer(px, mu, (2., 1., .5)),
                                      [job.source_scan(planes[y], stain) for y in coarse], job.search)
        seeds = distinct_minima(coarse, [r[0][0] for r in coarse_scores], int(job.settings["depth_basins"]),
                                float(job.settings["distinct_depth_mm"]))
        fine = sorted({y for y in valid_y if any(abs(y - v) <= job.settings["fine_half_window_mm"] for v in seeds)})
        px, mu, _ = job.target_scan(stain, .5)
        measures = [job.source_scan(job.plane(y), stain) for y in fine]
        fine_scores = search_depths(make_scorer(px, mu, (2., 1., .5)), measures, job.search)

        def rows(depths, scores):
            return [{"y_mm": y, "score": float(r[0][0]), "pose": r[0][1].as_dict(),
                     "alternate_poses": [{"score": float(v), "pose": t.as_dict()} for v, t in r[1:]]}
                    for y, r in zip(depths, scores)]

        result = {"feature": feature, "domain_y_mm": [valid_y[0], valid_y[-1]],
                  "coarse": rows(coarse, coarse_scores), "fine": rows(fine, fine_scores)}
        write_json(path, result)
        summaries[stain] = result
        print(f"{job.name} {stain} scan: {len(coarse)} coarse / {len(fine)} fine; "
              f"best y={min(result['fine'], key=lambda r:r['score'])['y_mm']}", flush=True)
    # Use the shared coarse y grid for the MTG replicate-noise rule, keeping the
    # independently acquired LFB outline score out of HALO-based calibration.
    delta = noise_delta({s: {r["y_mm"]: r["score"] for r in v["coarse"]} for s, v in summaries.items() if s != "LFB"})
    if delta["delta"] is not None:
        windows = {s: window({r["y_mm"]: r["score"] for r in v["fine"]}, delta["delta"], job.spacing)
                   for s, v in summaries.items() if s != "LFB"}
        write_json(job.output / "windows.json", {"coarse_stain_repeatability": delta, "fine_halo_windows": windows,
                   "scope": "relative within-job search tolerance; HALO may share upstream correspondence"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("scan", "similarity", "supervised", "nonlinear", "qc", "consolidate"), required=True)
    parser.add_argument("--donor", choices=("H20.33.034", "H20.33.043"), required=True)
    parser.add_argument("--side", choices=("L", "R"), required=True)
    parser.add_argument("--stain", action="append", choices=STAINS)
    parser.add_argument("--review", type=Path, help="Reviewed nonlinear candidates or reference mapping decision JSON")
    args = parser.parse_args()
    job = MappingJob(args.donor, args.side)
    if args.stage == "scan":
        scan(job)
    elif args.stage in ("similarity", "supervised", "nonlinear"):
        from qnp_hippocampus_xiv_stage2 import run

        run(job, args.stain or STAINS, args.stage, args.review)
    else:
        from qnp_hippocampus_stage2_qc import render, consolidate

        if args.stage == "qc":
            render(job)
        else:
            consolidate(job, args.review)


if __name__ == "__main__":
    main()
