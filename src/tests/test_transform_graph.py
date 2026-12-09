"""Transformation graph: spaces, direction, composition, sharing, section identity, selection safeguards."""

import copy
import json
import os
from pathlib import Path

import numpy as np
import pytest

from section_mapping import transform_graph as tg
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import to_world
from section_mapping.regional_records import regional_run_graph

PROJECT = Path(__file__).resolve().parents[2]
EXAMPLES = PROJECT / "configs" / "transform_graphs"
ARCHIVE = Path(os.environ.get("QNP_DLPFC_ARCHIVE", PROJECT / "results" / "review" / "qnp_dlpfc"))
POSE = Similarity2D(147.2, 1.38, True, (23.5, 21.9))
ANGLE = np.deg2rad(179.35)
SLIDE_TO_LOCAL = [[np.cos(ANGLE), -np.sin(ANGLE), 28.4], [np.sin(ANGLE), np.cos(ANGLE), 24.4], [0.0, 0.0, 1.0]]
EMBED = {"origin_mm": [-37.9, 20.5, 33.5], "u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, 0.0, 1.0]}


def chain(acceptance="unresolved"):
    """slide -> local -> plane -> MNI, with two competing local -> plane candidates."""
    other = Similarity2D(80.2, 1.0, False, (24.5, 9.7))
    return tg.normalize({
        "nodes": {"qnp_slide_mm:S-LFB": {}, "qnp_local_mm:S-NEUN": {}, "mni_plane_local_uv_mm:y=20.5": {},
                  "mni_icbm2009b_symmetric": {}},
        "edges": [
            {"id": "align:LFB", "from": "qnp_slide_mm:S-LFB", "to": "qnp_local_mm:S-NEUN", "kind": "affine_2d",
             "matrix_3x3": SLIDE_TO_LOCAL, "provenance": "computed", "acceptance": "accepted"},
            {"id": "cand:a", "from": "qnp_local_mm:S-NEUN", "to": "mni_plane_local_uv_mm:y=20.5", "kind": "similarity_2d",
             "pose": POSE.as_dict(), "provenance": "computed", "acceptance": acceptance},
            {"id": "cand:b", "from": "qnp_local_mm:S-NEUN", "to": "mni_plane_local_uv_mm:y=20.5", "kind": "similarity_2d",
             "pose": other.as_dict(), "provenance": "computed", "acceptance": "unresolved"},
            {"id": "embed", "from": "mni_plane_local_uv_mm:y=20.5", "to": "mni_icbm2009b_symmetric",
             "kind": "plane_embedding", **EMBED, "provenance": "computed", "acceptance": "accepted"}]})


def test_dimensions_units_and_kinds_are_checked():
    doc = chain()
    assert tg.validate(doc) == []
    assert doc["nodes"]["qnp_slide_mm:S-LFB"] == {"kind": "slide_2d", "dim": 2, "units": "mm"}
    bad = copy.deepcopy(doc)
    bad["edges"][3]["to"] = "qnp_local_mm:S-NEUN"
    assert any("maps 2-D to 3-D" in e for e in tg.validate(bad))
    bad = copy.deepcopy(doc)
    bad["nodes"]["qnp_local_mm:S-NEUN"]["dim"] = 3
    assert any("dimension 2" in e for e in tg.validate(bad))
    bad = copy.deepcopy(doc)
    bad["edges"][0]["units"] = ["px", "mm"]
    assert any("disagree" in e for e in tg.validate(bad))
    bad = copy.deepcopy(doc)
    bad["edges"][3]["invertible"] = True
    assert any("not globally invertible" in e for e in tg.validate(bad))
    bad = copy.deepcopy(doc)
    bad["edges"][1]["acceptance"] = "conditional"
    assert any("states its condition" in e for e in tg.validate(bad))


def test_similarity_follows_the_repository_convention():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2)) * 10
    for pose in (POSE, Similarity2D(-33.0, 0.8, False, (1.0, -2.0))):
        mapping, area = tg.edge_map({"id": "e", "kind": "similarity_2d", "pose": pose.as_dict()})
        np.testing.assert_allclose(mapping(X), pose.section_to_moving(X), atol=1e-12)
        assert area == pytest.approx(pose.scale ** 2)
        inverse, _ = tg.edge_map({"id": "e", "kind": "similarity_2d", "pose": pose.as_dict()}, inverse=True)
        np.testing.assert_allclose(inverse(pose.section_to_moving(X)), X, atol=1e-9)


def test_composition_direction_and_inverses():
    doc = chain(acceptance="accepted")
    X = np.random.default_rng(1).uniform(0, 30, size=(40, 2))
    result = tg.compose(doc, ["align:LFB", "cand:a", "embed"], X)
    M = np.asarray(SLIDE_TO_LOCAL)
    local = X @ M[:2, :2].T + M[:2, 2]
    expected = to_world(np.asarray(EMBED["origin_mm"]), np.asarray(EMBED["u_axis"]), np.asarray(EMBED["v_axis"]),
                        POSE.section_to_moving(local))
    np.testing.assert_allclose(result["points"], expected, atol=1e-12)
    assert result["established"] and result["units"] == "mm"
    assert result["area_factor"] == pytest.approx(POSE.scale ** 2)  # masses stay section areas
    back = tg.compose(doc, ["align:LFB", "cand:a", "~cand:a", "~align:LFB"], X)
    np.testing.assert_allclose(back["points"], X, atol=1e-9)
    with pytest.raises(ValueError, match="not globally invertible"):
        tg.select_path(doc, ["~embed"])
    with pytest.raises(ValueError, match="path breaks"):
        tg.select_path(doc, ["cand:a", "align:LFB"])
    with pytest.raises(ValueError, match="points must be N x 2"):
        tg.compose(doc, ["align:LFB"], np.zeros((3, 3)))


def test_candidate_selection_is_explicit_and_guarded():
    doc = chain()
    found = tg.paths(doc, "qnp_slide_mm:S-LFB", "mni_icbm2009b_symmetric")
    assert sorted(found) == [["align:LFB", "cand:a", "embed"], ["align:LFB", "cand:b", "embed"]]
    with pytest.raises(ValueError, match="no path is chosen automatically"):
        tg.select_path(doc, [])
    with pytest.raises(ValueError, match="cand:a: unresolved"):
        tg.compose(doc, ["align:LFB", "cand:a", "embed"], np.zeros((1, 2)))
    exploratory = tg.compose(doc, ["align:LFB", "cand:a", "embed"], np.zeros((1, 2)), purpose="exploratory")
    assert exploratory["acceptance"] == "unresolved" and not exploratory["established"]
    rejected = copy.deepcopy(doc)
    rejected["edges"][1]["acceptance"] = "rejected"
    assert tg.path_acceptance(rejected["edges"]) == "rejected"


def test_example_topologies_and_shared_dependencies():
    docs = {name: tg.load(EXAMPLES / f"{name}_H20.33.034_MTG.json")
            for name in ("independent", "anchor_first", "joint_specimen", "prospective_donor_mri")}
    for name, doc in docs.items():
        assert tg.validate(doc) == [], name
    independent = copy.deepcopy(docs["independent"])
    independent["requested"]["operations"]["locate"]["estimates"] = ["P_NEUN"]  # one pose for every stain
    assert any("independent topology shares no placement" in e for e in tg.validate(independent))
    anchor = copy.deepcopy(docs["anchor_first"])
    del anchor["requested"]["operations"]["transport"]["uses"]
    assert any("anchor-first needs" in e for e in tg.validate(anchor))
    joint = copy.deepcopy(docs["joint_specimen"])
    ops = joint["requested"]["operations"]
    joint["requested"]["parameters"]["y_shared"] = {"kind": "depth"}
    ops["joint"]["estimates"] = {"y_shared": ["NEUN", "LFB", "AT"]}
    ops["transport"]["uses"] = {"y_shared": ["ASYN", "GFAP", "I6"]}
    errors = tg.validate(joint)
    assert any("sharing an AP depth alone" in e for e in errors)
    joint = copy.deepcopy(docs["joint_specimen"])
    joint["requested"]["operations"]["stack"]["depends_on"] = []
    assert any("depends on the in-plane section alignment" in e for e in tg.validate(joint))
    cyclic = copy.deepcopy(docs["independent"])
    cyclic["requested"]["operations"]["prepare"]["depends_on"] = ["locate"]
    assert any("cycle" in e for e in tg.validate(cyclic))
    claimed = copy.deepcopy(docs["joint_specimen"])
    claimed["requested"]["operations"]["joint"]["status"] = "implemented"
    assert any("not implemented in this repository" in e for e in tg.validate(claimed))


def test_plan_reuses_workflow_stages_in_dependency_order():
    doc = tg.load(EXAMPLES / "anchor_first_H20.33.034_MTG.json")
    steps = tg.plan(doc, "/run", python="python")
    stages = [s["command"][s["command"].index("--stage") + 1] for s in steps if s["action"] == "run"]
    assert stages == ["prepare", "particles", "align", "locate", "compose", "qc", "graph"]
    assert {s["operation"]: s["action"] for s in steps}["transport"] == "covered by the previous command"
    prospective = tg.plan(tg.load(EXAMPLES / "joint_specimen_H20.33.034_MTG.json"), "/run", python="python")
    assert {s["operation"]: s["action"] for s in prospective}["joint"].startswith("prospective")
    archived = copy.deepcopy(doc)
    archived["requested"]["operations"] = {"locate": {"op": "localize_planes", "status": "implemented",
                                                      "import": "results/review/qnp_dlpfc/H20.33.034"}}
    (step,) = tg.plan(archived, "/run", python="python")
    assert step["command"][3:5] == ["import-run", "results/review/qnp_dlpfc/H20.33.034"]  # no stage is rerun


def duplex_acquisition():
    return {"sections": {"s1": {"block": "B", "space": "qnp_slide_mm:s1"}, "s2": {"block": "B", "space": "qnp_slide_mm:s2"},
                         "m": {"block": None, "space": "merfish_um:m"}},
            "blocks": {"B": {"membership": {"status": "inferred", "value": "one block", "source": "token"}}},
            "channels": {"AT8": {"section": "s1"}, "PHF": {"section": "s1"}, "NEUN": {"section": "s2"},
                         "MERFISH": {"section": "m"}},
            "relative_geometry": {"depth_mm": {"s1": {"status": "unknown"}, "s2": {"status": "bounded", "bounds": [0.0, 0.4]},
                                               "m": {"status": "unknown"}}}}


def requested_doc(acquisition, operations, parameters=None, topology="independent"):
    nodes = {"qnp_slide_mm:s1": {}, "qnp_slide_mm:s2": {}, "qnp_local_mm:s2": {},
             "merfish_um:m": {"kind": "slide_2d", "dim": 2, "units": "um"},
             "specimen_mm:B": {"kind": "specimen_3d", "dim": 3, "units": "mm", "status": "prospective"}}
    return tg.normalize({"nodes": nodes, "edges": [], "acquisition": acquisition,
                         "requested": {"topology": topology, "parameters": parameters or {}, "operations": operations}})


def test_physical_sections_are_not_measurement_channels():
    acquisition = duplex_acquisition()
    assert tg.physical_sections(acquisition, ["AT8", "PHF", "NEUN"]) == ["s1", "s2"]  # duplex: one plane
    stack = {"op": "embed_stack", "status": "prospective", "sections": ["AT8", "PHF", "s2"]}
    errors = tg.validate(requested_doc(acquisition, {"stack": stack}))
    assert any("'AT8' is not a physical section" in e for e in errors)
    acquisition["relative_geometry"]["depth_mm"]["PHF"] = {"status": "known", "value": 0.0}
    assert any("measurement channel of s1" in e for e in tg.validate(requested_doc(acquisition, {})))
    acquisition = duplex_acquisition()
    acquisition["combined_measures"] = {"duplex": {"channels": ["AT8", "PHF", "NEUN"], "mass_from": "AT8"}}
    acquisition["channels"]["AT8"]["measure"] = {"mass": "sampled_section_area_mm2", "unavailable": "zero"}
    errors = tg.validate(requested_doc(acquisition, {}))
    assert any("areas are not summed over stains" in e for e in errors)
    assert any("not measured zeros" in e for e in errors)
    acquisition["combined_measures"]["duplex"]["mass_from"] = "s1"
    acquisition["channels"]["AT8"]["measure"]["unavailable"] = "unobserved"
    assert tg.validate(requested_doc(acquisition, {})) == []


def test_unresolved_geometry_is_kept_unresolved():
    acquisition = duplex_acquisition()
    stack = {"op": "embed_stack", "status": "implemented", "sections": ["s1", "s2"]}
    assert any("bounded or unknown" in e for e in tg.validate(requested_doc(acquisition, {"stack": stack})))
    acquisition["relative_geometry"]["depth_mm"] = {"s1": {"status": "known", "value": 0.0},
                                                    "s2": {"status": "assumed", "value": 0.4}, "m": {"status": "unknown"}}
    assert tg.validate(requested_doc(acquisition, {"stack": stack})) == []
    acquisition["relative_geometry"]["depth_mm"]["s2"] = {"status": "bounded", "value": 0.4}
    assert any("bounds [low, high] and no value" in e for e in tg.validate(requested_doc(acquisition, {})))
    edge = {"id": "E", "kind": "stack_embedding", "depth_mm": {"status": "unknown"}}
    with pytest.raises(ValueError, match="not composable"):
        tg.edge_map(edge)
    mapping, _ = tg.edge_map({**edge, "depth_mm": {"status": "assumed", "value": 0.4}})
    np.testing.assert_array_equal(mapping(np.array([[1.0, 2.0]])), [[1.0, 2.0, 0.4]])


def test_shared_donor_does_not_imply_a_common_block():
    acquisition = duplex_acquisition()
    align = {"op": "align_sections_2d", "status": "implemented", "observations": ["NEUN", "MERFISH"]}
    assert any("common block" in e for e in tg.validate(requested_doc(acquisition, {"align": align})))
    align["observations"] = ["NEUN", "AT8", "PHF"]
    assert tg.validate(requested_doc(acquisition, {"align": align})) == []


def test_existing_graphs_are_normalized_with_their_terms():
    legacy = {"nodes": {"qnp_crop_mm:D-A12-GFAP_L": "crop", "qnp_crop_mm:D-A12-ASYN_L": "crop",
                        "brodmann_coronal_mni_y:-36.5": "plane", "mni_icbm2009b_symmetric": "MNI"},
              "edges": [{"from": "brodmann_coronal_mni_y:-36.5", "to": "mni_icbm2009b_symmetric", "type": "coronal embedding",
                         "origin_mm": [0, -36.5, 0], "u_axis": [1, 0, 0], "v_axis": [0, 0, 1]},
                        {"from": "qnp_crop_mm:D-A12-GFAP_L", "to": "brodmann_coronal_mni_y:-36.5", "type": "native xIV rigid inverse",
                         "status": "independent candidate"},
                        {"from": "qnp_crop_mm:D-A12-ASYN_L", "to": "mni_icbm2009b_symmetric", "reference": "GFAP",
                         "status": "provisional reference based", "matrix_to_reference_crop_mm": np.eye(3).tolist()},
                        {"from": "qnp_crop_mm:D-A12-GFAP_L", "to": "mni_icbm2009b_symmetric", "reference": "GFAP",
                         "status": "provisional reference based", "matrix_to_reference_crop_mm": np.eye(3).tolist()}]}
    doc = tg.normalize(legacy)
    assert tg.validate(doc) == []
    states = [(e["kind"], e["provenance"], e["acceptance"]) for e in doc["edges"]]
    assert states == [("plane_embedding", "computed", "accepted"), ("xiv_plane_flow", "computed", "unresolved"),
                      ("composite_record", "inherited", "conditional"), ("composite_record", "computed", "conditional")]
    with pytest.raises(NotImplementedError, match="not composed here"):
        tg.compose(doc, [doc["edges"][1]["id"]], np.zeros((1, 2)), purpose="exploratory")


def regional_run(root, consolidation):
    write = lambda path, value: (root / path).parent.mkdir(parents=True, exist_ok=True) or (root / path).write_text(json.dumps(value))
    write("resolved_job.json", {"adapter": "mtg", "donor": "D", "job_id": "D_X", "acquisition_region": "x"})
    write("alignment/transforms.json", {
        "reference_stain": "NEUN", "reference_slide": "D-A02-NEUN", "local_frame": "NEUN slide mm",
        "z_positions": "not assigned", "edges": {
            "LFB": {"slide": "D-A2-LFB", "structural": True, "score_fine": 0.08, "independent_checks": {},
                    "slide_mm_to_local_mm": SLIDE_TO_LOCAL},
            "GFAP": {"slide": "D-A2-GFAP", "structural": False, "score_fine": 0.3, "independent_checks": {},
                     "slide_mm_to_local_mm": np.eye(3).tolist()}}})
    row = {"theta_deg": POSE.theta_deg, "scale": POSE.scale, "flip": "True", "tau_x": POSE.tau[0], "tau_y": POSE.tau[1]}
    write("localization/report.json", {"final_level": "500um", "sections": {
        "NEUN": {"role": "anchor", "stacking_coordinate_y_mm": 20.5, "transform": row, "score": 0.16},
        "GFAP": {"role": "passenger", "stacking_coordinate_y_mm": 20.5, "transform": row}}})
    write("localization/passengers.json", {"host_anchor": "NEUN", "passengers": {"GFAP": {}}})
    write("anatomical_review/candidate_mappings.json", [
        {**row, "stain": "NEUN", "y_mm": 20.5, "label": "NeuN · image optimum", "plane_embedding": EMBED},
        {**row, "flip": "False", "stain": "NEUN", "y_mm": 20.5, "label": "NeuN · other fold", "plane_embedding": EMBED,
         "branch": "frontal_planes"}])
    write("reference_based/consolidation.json", consolidation)


def test_regional_import_keeps_candidates_and_decisions(tmp_path):
    regional_run(tmp_path, {"status": "withheld", "review": {"decision": "withhold", "reason": "two folds"}})
    doc = tg.check(tg.normalize(regional_run_graph(tmp_path)))
    edges = tg.edge_index(doc)
    assert doc["acquisition"]["blocks"]["A2"]["membership"]["status"] == "inferred"  # A02 and A2: one token
    geometry = doc["acquisition"]["relative_geometry"]
    assert all(v["status"] == "unknown" for v in geometry["depth_mm"].values())
    assert geometry["spacing_um"]["status"] == "unknown" and geometry["common_plane"]["status"] == "assumed"
    assert edges["align:GFAP"]["acceptance"] == "conditional"
    assert edges["align:GFAP"]["qc"]["consensus_status"] == "unreliable (not used)"
    same_depth = [e for e in doc["edges"] if e["kind"] == "similarity_2d"]
    assert len(same_depth) == 2  # the report pose and the image optimum are one edge; the other fold is kept
    assert all(e["acceptance"] == "unresolved" for e in same_depth)
    assert doc["decisions"][0]["decision"] == "withhold"
    path = ["align:NEUN", "candidate:report:NEUN:+20.5", "embed:mni_plane_local_uv_mm:y=20.5"]
    with pytest.raises(ValueError, match="not an established correspondence"):
        tg.select_path(doc, path)
    assert tg.compose(doc, path, np.zeros((1, 2)), purpose="exploratory")["established"] is False
    from map_qnp_region import write_graph

    write_graph(tmp_path)  # --stage graph: the same graph, written beside the run's records
    assert json.loads((tmp_path / "transform_graph.json").read_text())["edges"] == json.loads(json.dumps(doc["edges"]))


def test_regional_import_of_a_reviewed_reference(tmp_path):
    handoff = {"similarity_qnp_local_to_plane": POSE.as_dict(), "plane": EMBED,
               "stacking_handoff": {"stacking_coordinate_y_mm": 20.5, "selection": "explicit --candidate report"}}
    regional_run(tmp_path, {"status": "reference_based", "review": {"decision": "scan"}, "reference": "NEUN",
                            "registration_handoff": handoff,
                            "stains": {"NEUN": {"path": str(tmp_path / "reference_based/NEUN.npz")},
                                       "GFAP": {"path": str(tmp_path / "reference_based/GFAP.npz")}}})
    doc = tg.check(tg.normalize(regional_run_graph(tmp_path)))
    edges = tg.edge_index(doc)
    assert edges["reference:NEUN"]["acceptance"] == "accepted"
    assert (edges["mapped:NEUN"]["provenance"], edges["mapped:NEUN"]["acceptance"]) == ("computed", "accepted")
    assert (edges["mapped:GFAP"]["provenance"], edges["mapped:GFAP"]["acceptance"]) == ("inherited", "conditional")
    result = tg.compose(doc, ["align:NEUN", "reference:NEUN", "embed:mni_plane_local_uv_mm:y=20.5"], np.ones((2, 2)))
    assert result["established"]
    with pytest.raises(ValueError, match="align:GFAP: conditional"):
        tg.select_path(doc, ["align:GFAP", "reference:NEUN", "embed:mni_plane_local_uv_mm:y=20.5"])


def test_render_writes_readable_dot(tmp_path):
    out = tg.render(chain(), tmp_path / "graph.dot", title="t")
    text = out.read_text()
    assert text.startswith("digraph") and '"qnp_local_mm:S-NEUN"' in text
    assert text.count("similarity_2d · computed · unresolved") == 2  # both candidates drawn, none chosen


@pytest.mark.skipif(not ARCHIVE.is_dir(), reason="archived DLPFC review not present")
def test_archived_dlpfc_candidates_are_reproduced():
    for donor in ("H20.33.034", "H20.33.043"):
        doc = tg.check(tg.normalize(regional_run_graph(ARCHIVE / donor)))
        checked = 0
        for edge in (e for e in doc["edges"] if e["kind"] == "similarity_2d"):
            y = float(edge["to"].split("=")[1].rstrip("'"))
            for item in [edge, *edge.get("also", [])]:
                label, stain = item["candidate"], item["observation"]
                archive = ARCHIVE / donor / "anatomical_review" / f"{label.lower().replace(' ', '_')}_{stain}_{y:+.1f}.npz"
                if not archive.is_file():
                    continue
                with np.load(archive) as saved:
                    path = [f"align:{stain}", edge["id"], f"embed:{edge['to']}"]
                    mapped = tg.compose(doc, path, saved["source_qnp_xy_mm"], purpose="exploratory")
                    np.testing.assert_allclose(mapped["points"], saved["mapped_mni_xyz_mm"], rtol=0, atol=1e-9)
                    assert not mapped["established"]
                checked += 1
        assert checked >= 4
        assert doc["decisions"][0]["status"] == "withheld"
