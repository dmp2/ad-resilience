"""Verify compression endpoints and record supported Stage 1 coordinate edges."""

from __future__ import annotations

import json

import numpy as np
import torch

from prepare_qnp_hippocampus import DERIVATIVES, write_json
from qnp_hippocampus_stage1_qc import loaded
from reconcile_qnp_hippocampus import OUTPUT, REFERENCE_MM, SCALES, indexed_reference


def endpoints(x, nu, archives, device):
    """Re-evaluate the same Gaussian IV norm at fixed endpoints in float64."""
    active = nu.sum(axis=0) > 0
    as_double = lambda values: torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float64, device=device)
    origin = x.mean(axis=0)
    x, nu = as_double(x - origin), as_double(nu[:, active])

    def inner(a, u, b, v, sigma):
        return sum(float(((torch.exp(-torch.cdist(rows, b, compute_mode="use_mm_for_euclid_dist").square()
                                     / sigma**2) @ v) * weights).sum())
                   for rows, weights in zip(a.split(768), u.split(768)))

    self_terms = {}
    rows = {}
    for tag, archive in archives.items():
        meta = json.loads(str(archive["metadata_json"]))
        sigma = meta["approximation_gaussian_exp_minus_d2_over_sigma2_mm"]
        if meta["status"] == "exact_native_solution":
            rows[tag] = {"start_iv_squared": 0., "end_iv_squared": 0., "verified": True, "exact_native": True}
            continue
        if sigma not in self_terms:
            self_terms[sigma] = inner(x, nu, x, nu, sigma)
        reference = self_terms[sigma]
        scores = []
        for coords, masses in (("X_initial", "nu_initial"), ("X", "nu")):
            z, w = as_double(archive[coords] - origin), as_double(archive[masses][:, active])
            scores.append(inner(z, w, z, w, sigma) - 2 * inner(z, w, x, nu, sigma) + reference)
        rows[tag] = {"start_iv_squared": scores[0], "end_iv_squared": scores[1], "reference_self": reference,
                     "verified": bool(-1e-10 <= scores[1] <= scores[0] + 1e-10)}
    return rows


def audit(device):
    result = {}
    for product in sorted((OUTPUT / "sections").iterdir()):
        native = loaded(product / "native_features.npz")
        px = native["pixel_to_mm"][:2, :2].sum(axis=0)
        result[product.name] = {}
        for family, label_key, channels in (("appearance", "appearance_labels", 4), ("halo", "halo_labels", 8)):
            labels = native[label_key]
            if not labels.any():
                continue
            x, nu, _ = indexed_reference(labels, px, channels, REFERENCE_MM)
            archives = {f"{h:g}": loaded(product / family / f"joint_{h:g}mm.npz") for h in SCALES}
            assert np.isclose(nu.sum(), (labels > 0).sum() * float(native["pixel_area_mm2"]))
            if family == "appearance":
                np.testing.assert_array_equal(labels > 0, native["tissue"])
            for a in archives.values():
                np.testing.assert_allclose(a["w"][:, None] * a["p"], a["nu"], atol=1e-12)
                np.testing.assert_allclose(a["p"][a["w"] > 0].sum(axis=1), 1., atol=1e-12)
                assert np.all(a["nu"] >= 0) and np.isfinite(a["X"]).all()
            result[product.name][family] = endpoints(x, nu, archives, device)
            if product.name == "H20.33.034-A12-NEUN_L" and family == "appearance":
                fine_x, fine_nu, fine_px = indexed_reference(labels, px, channels, .0625)
                result[product.name]["appearance_finer_reference"] = {
                    "reference_mm_rc": fine_px, "particles": len(fine_x), "endpoints": endpoints(fine_x, fine_nu, archives, device)}
        write_json(OUTPUT / "compression_audit.json", result)
        print(f"Audited {product.name}", flush=True)
    result["brodmann"] = {}
    for plane in sorted((DERIVATIVES / "atlas" / "brodmann").glob("coronal_*.npz")):
        raw = loaded(plane)
        archives = {f"{h:g}": loaded(OUTPUT / "brodmann" / plane.stem / f"joint_{h:g}mm.npz") for h in SCALES}
        result["brodmann"][plane.stem] = endpoints(raw["X"], raw["nu_Anat"], archives, device)
        write_json(OUTPUT / "compression_audit.json", result)
        print(f"Audited Brodmann {plane.stem}", flush=True)


def graph():
    """Use the MTG graph's frame nodes and explicit directed coordinate edges."""
    records = json.loads((DERIVATIVES / "section_manifest.json").read_text())
    pilot_path = OUTPUT / "rigid_H20.33.034_L" / "pilot.json"
    pilot = json.loads(pilot_path.read_text())["stains"] if pilot_path.exists() else {}
    nodes = {"mni_icbm2009b_symmetric": "AHRAv2 Brodmann MNI RAS mm",
             "qnp_local_mm:H20.33.034_L": "H20.33.034 NeuN L crop mm, x right, y down, no physical section depth"}
    edges = []
    local = "qnp_local_mm:H20.33.034_L"
    provenance = []
    for record in records:
        source = record["public_section_identifier"]
        image = f"qnp_wsi_px:{source}"
        halo = f"qnp_halo_px:{source}"
        nodes[image] = "Aperio native level-0 xy pixels"
        if record["annotation_stats"]:
            nodes[halo] = record["annotation_coordinate_space"]
            edges.append({"from": halo, "to": image, "type": "HALO frame convention",
                          "matrix_3x3": record.get("halo_to_native_baseline_xy", np.eye(3).tolist()), "status": "verified"})
        provenance.append({"slide": source, "donor": record["donor"], "region": record["region"], "block": "A12",
                           "stain": record["stain"], "source_wsi": record["file"],
                           "baseline_pixel_size_um": record["mpp_baseline_um"], "scan_date": record["scan_date"],
                           "physical_cut_index": None, "center_spacing_um": None, "section_z_mm": None,
                           "cut_to_anatomical_axes": None, "protocol_thickness_um": 5})
        for crop in (c for c in record["crops"] if c["hemisphere"]):
            name = crop["id"]
            node = f"qnp_crop_mm:{name}"
            nodes[node] = "Native scan crop mm, x right, y down"
            edges.append({"from": image, "to": node, "type": "crop and physical spacing", "status": "verified",
                          "matrix_3x3": crop["baseline_to_crop_mm"]})
            stain = record["stain"]
            if not name.startswith("H20.33.034-") or crop["hemisphere"] != "L":
                continue
            if stain == "NEUN":
                edges.append({"from": node, "to": local, "type": "identity", "status": "reference", "matrix_3x3": np.eye(3).tolist()})
                continue
            if stain not in pilot:
                continue
            test = pilot[stain]
            for method in ("initial", "appearance", "halo_only"):
                if test[method] is None:
                    continue
                edges.append({"from": node, "to": local, "type": "2-D rigid, scale 1", "method": method,
                              "matrix_3x3": test[method]["pose"], "checks": test[method]["metrics"],
                              "status": "provisional_baseline" if method == "initial" else "diagnostic_candidate"})
    atlas = json.loads((DERIVATIVES / "atlas" / "brodmann" / "manifest.json").read_text())
    for plane in atlas["representative_planes"]:
        y = plane["y_mm"]
        frame = f"atlas_plane:brodmann_y{y:g}mm"
        nodes[frame] = "Coronal plane x,z mm, world x positive to anatomical R"
        edges.append({"from": frame, "to": "mni_icbm2009b_symmetric", "type": "coronal embedding",
                      "origin_mm": [0., y, 0.], "u_axis": [1., 0., 0.], "v_axis": [0., 0., 1.], "status": "illustrative"})
    write_json(OUTPUT / "transform_graph.json", {"nodes": nodes, "edges": edges})
    write_json(OUTPUT / "section_provenance.json", {"sections": provenance,
               "thickness_evidence": "SEA-AD diagnostic microtomy protocol, not a donor-specific measurement or sampling interval",
               "missing": ["physical section ledger", "intervening cuts and recuts", "cutting direction and block-face anatomy", "mounting orientation"]})
