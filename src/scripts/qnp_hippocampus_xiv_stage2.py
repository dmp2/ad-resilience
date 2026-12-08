"""Native MTG xIV driver applied to independent hippocampal candidates."""

from __future__ import annotations

import contextlib
import json

import numpy as np
import torch

from prepare_qnp_hippocampus import DERIVATIVES, write_json
from preprocess.xmodmap_compat import load_xmodmap
from qnp_hippocampus_stage1_qc import loaded
from reconcile_qnp_hippocampus import OUTPUT as STAGE1
from scripts import framework_script_AtlasToSectionCrossModalBoundary as driver
from section_mapping.alignment import FootprintScorer, Similarity2D, compose, similarity_lsq
from section_mapping.atlas import plane_metadata, voxel_labels
from section_mapping.stacking import distinct_minima


def world(xz, y):
    return np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])


class NativeFit:
    def __init__(self, job):
        self.job = job
        self.api = load_xmodmap(job.config)
        self.device = torch.device(job.model["device"])
        self.dtype = driver._torch_dtype(job.model["torch_dtype"])
        # Same kernel family, normalization, regularization and optimizer. The
        # approximately 10–17 mm crops are smaller than the ~25 mm MTG sections.
        self.model = {**job.model, "sigma_rkhs_mm": [4., 2., 1.], "sigma_var_mm": [4., 2., 1., .5]}

    def fit(self, stain, y, pose, transform, destination, supervised=False):
        report_path = destination / "fit.json"
        if report_path.exists():
            return json.loads(report_path.read_text())
        job = self.job
        # Match at the historical 500 µm target level and native atlas level for
        # every finalist. The restricted joint 1 mm atlas was used for the scan.
        X, nu, codes = job.plane(y)
        target = job.section(stain, h=.5)
        target_xy = target["X"][:, :2]
        placed = pose.section_to_moving(target_xy)
        centre = placed.mean(0)
        plane = plane_metadata(np.array([centre[0], y, centre[1]]), np.array([1., 0., 0.]), np.array([0., 0., 1.]),
                               np.array([0., -1., 0.]), 0., 0., y)
        inputs = {"S": X - centre, "nu_S": nu, "T": placed - centre, "nu_T": target["nu"] * pose.scale ** 2,
                  "mode": "classes", "structural_feature_map": "learned", "source_names": [job.codes[int(c)] for c in codes],
                  "target_names": target["feature_names"].tolist(), "source_meta": {"plane": plane}}
        seed = int(self.model.get("seed", 0))
        torch.manual_seed(seed)
        np.random.seed(seed)
        destination.mkdir(parents=True, exist_ok=True)
        step_key = "nonlinear_steps" if "diffeo" in transform else "similarity_steps"
        plan = [{"transform": transform, "steps": job.settings[step_key]}]
        write_json(destination / "resolved.json", {"model": self.model, "plan": plan, "y_mm": y,
                   "source_label_ids": codes.tolist(), "start_pose": pose.as_dict(), "section": stain, "plane": plane,
                   "halo_formation_supervision": supervised})
        with (destination / "optimizer.log").open("w", buffering=1) as stream, contextlib.redirect_stdout(stream):
            built = driver.build_model(self.api, inputs, self.model, "r000_f0", self.device, self.dtype)
            if supervised:
                include_context = getattr(job, "supervision_context", False)
                halo_x, halo_mass, _ = job.target_scan(stain, .5, include_context=include_context)
                source_anatomy = (job.project_scan(nu, codes) if include_context
                                  else nu[:, np.isin(codes, job.hip)].sum(1, keepdims=True))
                settings = driver.anatomical_settings({"model": self.model, "anatomical_supervision": {
                    "weight": 1., "censoring": getattr(job, "anatomical_censoring", "none"), "normalization": "target"}})
                tensor = lambda a: torch.as_tensor(a, device=self.device, dtype=self.dtype)
                halo_placed = self.to_unit(pose.section_to_moving(halo_x), built, centre)
                channels = source_anatomy.shape[1]
                for i in range(channels):
                    anatomical = {"nu_S": source_anatomy[:, i:i+1], "nu_T": halo_mass[:, i:i+1] * pose.scale**2}
                    term = driver.build_anatomical_term(
                        self.api.xmodmap, anatomical, settings, settings["weight"] / channels, built["S_tilde"],
                        halo_placed, built["w_S"], float(built["s"]), tensor)
                    if i == 1:
                        term.name = "anatomical_entorhinal"
                    built["terms"].append(term)
            checks = driver.support_check(built, destination)
            if checks["failures"]:
                raise RuntimeError(f"{destination}: MTG support check failed: {checks['failures']}")
            stages = driver.run_stages(self.api, built, plan, destination)
            stage = stages[-1]
            optimized = stage["optimized"]
            pi = optimized["pi_ST"].detach().square()
            driver.save_trajectory(self.api, built, stages, pi, destination / "trajectory.pt", inputs)
            torch.save({k: v.detach().cpu() for k, v in optimized.items()}, destination / "optimized_variables.pt")
            q, w = stage["shot"][2].detach(), stage["shot"][3].detach()
            ratio = (w / built["w_S"]).cpu().numpy().ravel()
            forward_plane = self.to_plane(q, built, centre)
            support = built["data_loss"].supportWeight(q, optimized["lamb"].detach().square()).detach().cpu().numpy().ravel()
            initial_support = built["data_loss"].supportWeight(built["S_tilde"], optimized["lamb"].detach().square()).detach().cpu().numpy().ravel()
            sectional = pose.moving_to_section(forward_plane)
            final_mass = nu * ratio[:, None] / pose.scale**2
            geometric = similarity_lsq(X, forward_plane, nu.sum(1))
            final_pose = compose(pose, geometric)
            inverse = lambda xy: self.inverse_points(xy, built, centre, pose, stages)
            back = inverse(target_xy)
            halo = self.transport_halo(stain, inverse, y, destination)
            xs = np.arange(np.floor(X[:, 0].min()) - 1, np.ceil(X[:, 0].max()) + 1.1, .5)
            zs = np.arange(np.floor(X[:, 1].min()) - 1, np.ceil(X[:, 1].max()) + 1.1, .5)
            grid = np.stack(np.meshgrid(xs, zs), axis=-1)
            g = self.forward_points(grid.reshape(-1, 2), built, centre, stages).reshape(grid.shape)
            dx, dz = np.gradient(g, .5, axis=1), np.gradient(g, .5, axis=0)
            jac = dx[..., 0] * dz[..., 1] - dx[..., 1] * dz[..., 0]
            round_trip = inverse(pose.moving_to_section(g.reshape(-1, 2)))
            inverse_error = np.linalg.norm(round_trip - grid.reshape(-1, 2), axis=1)
            final_components = stage["loss"].loss(**optimized)

        matrix = pi.cpu().numpy()
        initial_xy = pose.moving_to_section(X)
        scores = self.scores(stain, target, X, nu, initial_xy, sectional, final_mass, codes, pose, matrix)
        terms = getattr(stage["loss"], "term_names", ["hamiltonian", "data", "pi", "support_regularizer"])
        result = {"stain": stain, "y_mm": y, "transform": transform, "start_pose": pose.as_dict(),
                  "halo_formation_supervision": supervised,
                  "affine_summary_qnp_to_mni_plane": final_pose.as_dict(), "global_fit_residual_mm": geometric["residual_mm"],
                  "native_start": dict(zip(terms, map(float, stage["loss"].log[0]))),
                  "native_final": dict(zip(terms, [float(v.detach()) for v in final_components])),
                  "stop": stage["stop_reason"], "closure_count": len(stage["loss"].log),
                  "scores": scores, "halo_landing": halo,
                  "support": {"fraction_above_half": float(np.mean(support > .5)),
                              "weighted_area_mm2_in_crop": float((final_mass.sum(1) * support).sum()),
                              "section_area_mm2": float(target["w"].sum())},
                  "jacobian_plane_flow_quantiles": np.percentile(jac, [0, 5, 50, 95, 100]).tolist(),
                  "jacobian_nonpositive_count": int((jac <= 0).sum()),
                  "inverse_roundtrip_max_mm": float(inverse_error.max()),
                  "mass_ratio_proxy_quantiles": np.percentile(ratio, [5, 50, 95]).tolist(),
                  "source_label_ids": codes.tolist(), "source_names": inputs["source_names"],
                  "feature_pi": matrix.tolist(), "center_mm": centre.tolist(),
                  "unit_box": {"m": built["m"].detach().cpu().numpy().tolist(), "s_mm": float(built["s"])}}
        np.savez_compressed(destination / "mappings.npz", atlas_X_mni=world(X, y), atlas_X_plane=X,
                            atlas_native_nu=nu, atlas_initial_qnp=initial_xy, atlas_forward_qnp=sectional,
                            atlas_forward_nu=final_mass, atlas_mapped_appearance=final_mass @ matrix, support=support,
                            initial_support=initial_support, target_X_qnp=target_xy, target_nu=target["nu"],
                            target_inverse_MNI=world(back, y), target_inverse_initial_MNI=world(pose.section_to_moving(target_xy), y),
                            grid_source_plane=grid, grid_forward_plane=g, grid_jacobian=jac, feature_pi=matrix,
                            atlas_label_ids=codes)
        write_json(report_path, result)
        print(f"{job.name} {stain} y={y:g} {transform}: geometry {scores['primary_start']:.3g} -> "
              f"{scores['primary_end']:.3g}; scale {final_pose.scale:.3g}", flush=True)
        return result

    def to_plane(self, q, built, centre):
        return self.api.resize_data(q, built["s"], built["m"]).detach().cpu().numpy() + centre

    def to_unit(self, points, built, centre):
        return (torch.as_tensor(points - centre, device=self.device, dtype=self.dtype) - built["m"]) / built["s"]

    def inverse_points(self, xy, built, centre, pose, stages):
        p = self.to_unit(pose.section_to_moving(xy), built, centre)
        pts, _w = driver.pull_back(stages, p, torch.ones_like(p[:, :1]))
        return self.to_plane(pts, built, centre)

    def forward_points(self, xy, built, centre, stages):
        p = self.to_unit(xy, built, centre)
        for stage in stages:
            shoot = self.api.xmodmap.deformation.ShootingGrid(stage["loss"].hamiltonian, nt=built["nt"])
            o = stage["optimized"]
            *_, p, _w = shoot(o["px"], o["pw"], o["qx"], o["qw"], p, torch.ones_like(p[:, :1]))[-1]
            p = p.detach()
        return self.to_plane(p, built, centre)

    def load_inverse(self, directory):
        """Rebuild the saved native Hamiltonian and its inverse sampling operator."""
        report = json.loads((directory / "fit.json").read_text())
        resolved = json.loads((directory / "resolved.json").read_text())
        model = resolved["model"]
        pose = Similarity2D.from_dict(report["start_pose"])
        centre = np.asarray(report["center_mm"])
        unit = report["unit_box"]
        built = {"s": unit["s_mm"], "m": torch.tensor(unit["m"], device=self.device, dtype=self.dtype)}
        optimized = torch.load(directory / "optimized_variables.pt", map_location=self.device, weights_only=False)
        tensors = [optimized[k].detach().requires_grad_(True) for k in ("px", "pw", "qx", "qw")]
        deformation = self.api.xmodmap.deformation
        hamiltonian = deformation.Hamiltonian([v / unit["s_mm"] for v in model["sigma_rkhs_mm"]], tensors[2],
                                               cA=model["c_rotation"], cS=model["c_nonrigid"], cT=model["c_translation"],
                                               dimEff=2, single=False, transform=report["transform"])
        hamiltonian.weight = float(model["gamma"])
        nt = int(model["shooting_time_steps"])
        with torch.enable_grad():
            shot = deformation.Shooting(hamiltonian, nt=nt)(*tensors)[-1]
        stage = {"shot": shot, "shooting_back": deformation.ShootingBackwards(hamiltonian, nt=nt)}

        def inverse(points):
            with torch.enable_grad():
                return self.inverse_points(points, built, centre, pose, [stage])

        return inverse

    def transport_halo(self, stain, inverse, y, destination):
        return self.transport_halo_for(self.job, stain, inverse, y, destination)

    @staticmethod
    def transport_halo_for(job, stain, inverse, y, destination):
        slide = f"{job.donor}-A12-{stain}"
        stem = DERIVATIVES / job.donor / slide / f"{slide}_{job.side}"
        path = stem.with_name(stem.name + "_annotations.json")
        if not path.exists():
            return {}
        data = json.loads(path.read_text())
        native = loaded(STAGE1 / "sections" / stem.name / "native_features.npz")
        px_y, px_x = native["pixel_to_mm"][:2, :2].sum(0)
        entries = [(name, ring, np.asarray(ring["xy"]) * [px_x, px_y])
                   for name, rings in data["annotations"].items() for ring in rings]
        indices = np.cumsum([len(xy) for _, _, xy in entries])[:-1]
        transformed = np.split(world(inverse(np.concatenate([xy for _, _, xy in entries])), y), indices)
        payload = {}
        for (name, ring, xy), mni in zip(entries, transformed):
            payload.setdefault(name, []).append({"negative_roa": ring["negative_roa"], "xy_crop_mm": xy.tolist(),
                                                "xyz_mni": mni.tolist()})
        write_json(destination / "mapped_halo.json", payload)
        halo = job.section(stain, "halo", .5)
        mapped_codes = voxel_labels({"labels": job.labels, "affine": job.affine}, world(inverse(halo["X"][:, :2]), y))
        histogram = {}
        for i, name in enumerate(halo["feature_names"]):
            w = halo["nu"][:, i]
            if w.sum() > 0:
                histogram[str(name)] = {str(int(code)): float(w[mapped_codes == code].sum() / w.sum())
                                        for code in np.unique(mapped_codes[w > 0])}
        return histogram

    def scores(self, stain, target, X, nu, initial, final, final_mass, codes, pose, pi):
        sigmas = self.job.model["score_sigmas_mm"]
        geometry = FootprintScorer(target["X"], target["w"][:, None], sigmas)
        appearance = FootprintScorer(target["X"], target["nu"], sigmas)
        out = {"outline_start": geometry.score(initial, nu.sum(1, keepdims=True) / pose.scale**2),
               "outline_end": geometry.score(final, final_mass.sum(1, keepdims=True)),
               "appearance_end": appearance.score(final, final_mass @ pi)}
        if stain != "LFB":
            Y, observed, _ = self.job.target_scan(stain, .5)
            geom = FootprintScorer(Y, observed, sigmas)
            out["primary_start"] = geom.score(initial, self.job.project_scan(nu, codes) / pose.scale**2)
            out["primary_end"] = geom.score(final, self.job.project_scan(final_mass, codes))
        else:
            out["primary_start"], out["primary_end"] = out["outline_start"], out["outline_end"]
        return out


def run(job, stains, stage, review):
    native = NativeFit(job)
    reviewed = json.loads(review.read_text()) if review else {}
    for stain in stains:
        folder = job.output / stain
        if stage in ("similarity", "supervised"):
            if stage == "supervised" and stain == "LFB":
                continue
            scan = json.loads((folder / "scan.json").read_text())
            rows = {r["y_mm"]: r for r in scan["fine"]}
            depths = distinct_minima(list(rows), [r["score"] for r in rows.values()], job.settings["depth_basins"],
                                     job.settings["distinct_depth_mm"])
            for y in depths if stage == "similarity" else depths[:1]:
                row = rows[y]
                prefix = "supervised_full" if stage == "supervised" else stage
                native.fit(stain, y, Similarity2D.from_dict(row["pose"]), "affine", folder / f"{prefix}_y{y:+06.1f}",
                           supervised=stage == "supervised")
        else:
            candidate = reviewed.get(stain)
            if not candidate:
                continue
            anchor = folder / candidate["similarity_directory"] / "fit.json"
            result = json.loads(anchor.read_text())
            pose = Similarity2D.from_dict(result["affine_summary_qnp_to_mni_plane"])
            native.fit(stain, result["y_mm"], pose, "affine+diffeo", folder / f"nonlinear_y{result['y_mm']:+06.1f}",
                       supervised=result.get("halo_formation_supervision", False))
