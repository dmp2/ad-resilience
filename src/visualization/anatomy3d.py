"""3-D anatomical rendering shared by every reference: surfaces, cameras, textured sections, projection.

One implementation of each operation used by the population-atlas, Allen and donor-MRI figures:

``surface`` / ``label_surfaces``   marching-cubes label surfaces in world mm (optionally ipsilateral,
                                   smoothed or decimated);
``brain_envelope``                 smoothed whole-brain glass surface;
``textured_section``               native RGB on a sampled section → world map (exact for a
                                   similarity, piecewise linear for a nonlinear inverse);
``screenshot``                     off-screen parallel-projection render of mapped cases and meshes;
``fit_camera`` / ``pixels`` / ``aperture``  camera fitting and world → image projection, so that
                                   local windows can be linked between panels geometrically.

A *case* is ``{donor, roi, anchor, y, spacing, layers, ...}`` where ``layers[stain]`` is
``((rgb, tissue, px_rc, origin_xy), section_xy -> plane_xz)`` and optional
``world_maps[stain]`` replaces the plane embedding by a full section_xy -> world map (for
nonplanar transported surfaces).  Coordinates are world RAS mm of the case's reference.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from skimage.measure import find_contours, marching_cubes

BG = "#fafbfc"
INK = "#182b3c"
IMAGE_BORDER_COLOR = "#2a78d6"
IMAGE_BORDER_WIDTH = 3.
IMAGE_GRID_SIZE = 41


# --------------------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------------------

def embed(xz, y):
    """Coronal-plane (x, z) points at depth y → world (x, y, z)."""
    return np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])


def square_perimeter(limits, n=2):
    lo, hi = np.asarray(limits)
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]], lo])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return np.vstack([*(p + (q - p) * t for p, q in zip(corners[:-1], corners[1:])), lo])


def contour(mask, px, origin):
    """Closed tissue rings of a raster mask in section mm (x right, y down)."""
    rings = find_contours(np.pad(mask, 1), .5, positive_orientation="low")
    return [(ring[:, ::-1] - 1) * px[::-1] + origin for ring in rings if len(ring) >= 20]


# --------------------------------------------------------------------------------------
# surfaces
# --------------------------------------------------------------------------------------

def surface(mask, affine, *, step=1, smooth_iter=0, max_cells=None, crop=True):
    """Label surface in world mm, or None for an empty mask.

    ``crop`` meshes only the bounding box (same geometry, less memory); ``smooth_iter``
    applies Laplacian smoothing (relaxation 0.1); ``max_cells`` decimates larger meshes.
    """
    bounds = np.where(mask)
    if not len(bounds[0]):
        return None
    if crop:
        lo = [int(i.min()) for i in bounds]
        hi = [int(i.max()) + 1 for i in bounds]
        part = np.pad(mask[tuple(slice(a, b) for a, b in zip(lo, hi))], 1)
    else:
        lo, part = [0, 0, 0], np.pad(mask, 1)
    vertices, faces, _, _ = marching_cubes(part.astype(np.uint8), level=.5, step_size=step)
    vertices = vertices + np.asarray(lo) - 1
    vertices = vertices @ affine[:3, :3].T + affine[:3, 3]
    mesh = pv.PolyData(vertices, np.column_stack((np.full(len(faces), 3), faces)))
    if smooth_iter:
        mesh = mesh.smooth(n_iter=smooth_iter, relaxation_factor=0.1)
    if max_cells is not None and mesh.n_cells > max_cells:
        mesh = mesh.decimate(1 - max_cells / mesh.n_cells)
    return mesh


def label_surfaces(labels, affine, definitions, side=None, *, max_cells=100_000):
    """Complete (unclipped) label territories: {name: {render: (color, mesh, alpha), provenance}}.

    ``definitions``: (name, codes, color, alpha).  ``side`` L / R keeps one hemisphere (x < 0 / > 0).
    """
    territories = {}
    if side is None:
        hemisphere = True
    else:
        x = affine[0, 3] + affine[0, 0] * np.arange(labels.shape[0])
        hemisphere = (x < 0 if side == "L" else x > 0)[:, None, None]
    for name, codes, color, alpha in definitions:
        lut = np.zeros(int(labels.max()) + 1, dtype=bool)
        lut[list(codes)] = True
        mask = lut[labels] & hemisphere
        mesh = surface(mask, affine, max_cells=max_cells)
        if mesh is None:
            continue
        territories[name] = {
            "render": (color, mesh, alpha),
            "atlas_ids": list(codes), "side": side,
            "native_voxels": int(mask.sum()), "surface_bounds_mni_mm": list(mesh.bounds),
        }
    return territories


def brain_envelope(brodmann_path):
    """Whole-brain glass envelope from a label volume (4× downsampled, filled, smoothed)."""
    import nibabel as nib
    from scipy import ndimage as ndi

    full = nib.load(brodmann_path)
    grid = np.asanyarray(full.dataobj)[::4, ::4, ::4] > 0
    envelope = ndi.binary_fill_holes(ndi.binary_closing(grid, iterations=2))
    display_affine = full.affine.copy()
    display_affine[:3, :3] *= 4
    return surface(envelope, display_affine).smooth(n_iter=25, relaxation_factor=.18).decimate(.35)


def cutaway(meshes, *, plane_y=None, box=None):
    """Local cutaway of (color, mesh[, alpha]) surfaces: posterior to a coronal plane, or inside a box."""
    result = []
    for color, mesh, *alpha in meshes:
        cut = (mesh.clip(normal=(0, 1, 0), origin=(0, plane_y, 0), invert=True) if box is None
               else mesh.clip_box(box, invert=False))
        if cut.n_points if box is None else cut.n_cells:
            result.append((color, cut, *alpha))
    return result


# --------------------------------------------------------------------------------------
# cameras and projection
# --------------------------------------------------------------------------------------

def fit_camera(plot, points, direction, margin=1.12):
    """Fit unchanged world geometry in camera coordinates with a modest safety margin."""
    normal = np.asarray(direction, float) / np.linalg.norm(direction)
    right = np.cross(-normal, [0, 0, 1]); right /= np.linalg.norm(right)
    up = np.cross(right, -normal)
    projection = points @ np.stack([right, up], axis=1)
    middle = (projection.min(0) + projection.max(0)) / 2
    center = right * middle[0] + up * middle[1] + normal * np.mean(points @ normal)
    plot.camera_position = [center + normal * 200, center, up]
    plot.enable_parallel_projection()
    viewport = plot.renderer.GetViewport()
    aspect = (plot.window_size[0] * (viewport[2] - viewport[0]) /
              (plot.window_size[1] * (viewport[3] - viewport[1])))
    span = np.ptp(projection, axis=0)
    plot.camera.parallel_scale = .5 * max(span[1], span[0] / aspect) * margin
    plot.reset_camera_clipping_range()
    return dict(direction=normal.tolist(), focal_point_mm=center.tolist(),
                parallel_scale_mm=plot.camera.parallel_scale, margin_factor=margin)


def camera_basis(camera):
    normal = np.asarray(camera["direction"])
    right = np.cross(-normal, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return right, np.cross(right, -normal)


def pixels(view, xyz):
    """World points → pixel coordinates of a rendered view (image, span, camera)."""
    img, span, camera = view
    h, w = img.shape[:2]
    right, up = camera_basis(camera)
    delta = xyz - np.asarray(camera["focal_point_mm"])
    return np.column_stack([w / 2 + delta @ right * h / span, h / 2 - delta @ up * h / span])


def aperture(view):
    """World rectangle seen by a rendered view (for drawing it in another view)."""
    img, span, camera = view
    h, w = img.shape[:2]
    right, up = camera_basis(camera)
    half = np.array([w / h, 1.]) * span / 2
    return camera["focal_point_mm"] + square_perimeter((-half, half)) @ np.stack([right, up])


def render_pixels(plot):
    pixels_ = plot.screenshot(return_img=True)
    plot.close()
    return pixels_


def camera_axes(plot, *, label_size=18, viewport=(0., 0., .16, .19)):
    axes = pv.AxesAssemblySymmetric(x_label=("R", "L"), y_label=("A", "P"), z_label=("S", "I"),
                                    label_size=label_size, label_color=INK, label_position=1.12)
    plot.add_orientation_widget(axes, interactive=False, viewport=viewport)


# --------------------------------------------------------------------------------------
# textured sections
# --------------------------------------------------------------------------------------

def image_grid(shape):
    h, w = shape
    return np.meshgrid(np.linspace(-.5, w - .5, IMAGE_GRID_SIZE),
                       np.linspace(-.5, h - .5, IMAGE_GRID_SIZE))


def image_perimeter_index(shape):
    """Indices of the texture mesh boundary in crop order, without duplicate corners."""
    grid = np.arange(np.prod(shape)).reshape(shape)
    return np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))


def crop_perimeter(shape, px):
    c, r = image_grid(shape)
    edge = image_perimeter_index(c.shape)
    return np.column_stack((c.ravel()[edge] * px[1], r.ravel()[edge] * px[0]))


def add_section_outline(plot, points, color, line_width=1.6):
    """Draw a closed section perimeter with a display-only depth bias."""
    actor = plot.add_mesh(pv.lines_from_points(np.vstack([points, points[:1]])),
                          color=color, line_width=line_width, lighting=False)
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -12)


def draw_image_border(plot, xyz, color=IMAGE_BORDER_COLOR):
    add_section_outline(plot, xyz, color, line_width=IMAGE_BORDER_WIDTH)


def image_border_key():
    return plt.Line2D([], [], color=IMAGE_BORDER_COLOR, linewidth=IMAGE_BORDER_WIDTH, label="QNP image border")


def textured_section(plot, rgb, tissue, px, apply_map, y, *, border=True, name=None, world_map=None):
    h, w = tissue.shape
    rgba = np.dstack((rgb, tissue.astype(np.uint8) * 255))
    # The 2-D texture is attached to a sampled native inverse. Triangle interpolation
    # is exact for a similarity and approximates a nonlinear inverse between samples.
    cc, rr = image_grid(tissue.shape)
    xy = np.column_stack((cc.ravel() * px[1], rr.ravel() * px[0]))
    xyz = embed(apply_map(xy), y) if world_map is None else world_map(xy)
    q = np.arange(cc.size).reshape(cc.shape)
    corners = np.stack((q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]), axis=-1).reshape(-1, 4)
    mesh = pv.PolyData(xyz, np.column_stack((np.full(len(corners), 4), corners)))
    mesh.active_texture_coordinates = np.column_stack(((cc.ravel() + .5) / w, 1 - (rr.ravel() + .5) / h))
    texture = pv.numpy_to_texture(rgba)
    texture.interpolate = True
    plot.add_mesh(mesh, texture=texture, lighting=False, name=name)
    if border:
        draw_image_border(plot, xyz[image_perimeter_index(cc.shape)])
    return xyz


# --------------------------------------------------------------------------------------
# cases
# --------------------------------------------------------------------------------------

def section_depth(case, stain, order):
    return (order.index(stain) - order.index(case["anchor"])) * case["spacing"]


def paint(plot, case, stain, depth, *, name):
    raster, apply_map = case["layers"][stain]
    rgb, tissue, px, origin = raster
    world_map = case.get("world_maps", {}).get(stain)
    return textured_section(plot, rgb, tissue, px, lambda xy: apply_map(xy + origin),
                            case["y"] - depth, border=False, name=name,
                            world_map=None if world_map is None else lambda xy: world_map(xy + origin))


def _sample_discs(plot, xyz, masses):
    """Archived area samples as discs (area ∝ mass) colored by white fraction."""
    mass = masses.sum(axis=1)
    wm = masses[:, 1] / np.maximum(mass, 1e-12)
    rgb = np.column_stack((.74 + .16 * wm, .50 + .34 * wm, .58 + .27 * wm))
    particles = pv.PolyData(xyz)
    particles["RGB"] = rgb
    particles["radius"] = np.sqrt(mass / np.pi)
    discs = particles.glyph(orient=False, scale="radius",
                            geom=pv.Disc(inner=0, outer=1, normal=(0, 1, 0), c_res=12))
    plot.add_mesh(discs, scalars="RGB", rgb=True, lighting=False)


def screenshot(cases, brain=None, meshes=(), *, order, eye=(-1., 1.5, .56), expand=1, front=False,
               camera_points=None, return_camera=False, orient=False, window_size=(1120, 840),
               labels=None):
    """Render cases (textured sections or archived samples) with optional glass brain and meshes.

    ``front`` draws only each anchor; ``expand`` multiplies the stack depths (exploded stacks);
    ``labels`` (glass-brain views) places a label at each anchor, with optional offsets
    {label: [dx, dy, dz]}.  Returns (image, span_mm[, camera]).
    """
    plot = pv.Plotter(off_screen=True, window_size=window_size)
    plot.set_background(BG)
    if brain is not None or bool(meshes):
        plot.enable_depth_peeling(number_of_peels=12)
    if brain is not None:
        plot.add_mesh(brain, color="#a8a7a2", opacity=.12, smooth_shading=True)
    if brain is not None or orient:
        camera_axes(plot)
    for color, mesh, *opacity in meshes:
        alpha = opacity[0] if opacity else (.22 if brain is None else .16)
        plot.add_mesh(mesh, color=color, opacity=alpha, smooth_shading=True)
    bounds, anchors, names = [], [], []
    for case in cases:
        if case["layers"]:
            stains = [case["anchor"]] if front else case["layers"]
            for stain in stains:
                depth = section_depth(case, stain, order) * expand
                bounds.append(paint(plot, case, stain, depth, name=f"{case['donor']} {case['roi']} {stain}"))
                if stain == case["anchor"]:
                    anchors.append(case.get("anchor_xyz", bounds[-1]).mean(0))
        else:
            xyz = case["anchor_xyz"]
            bounds.append(xyz)
            anchors.append(xyz.mean(0))
            # These are the archived area samples. A separate archive panel preserves its RGB rendering.
            _sample_discs(plot, xyz, case["masses"])
        names.append(f'{case["donor"][-3:]} {case["roi"]}')
    if brain is not None:
        centers = np.asarray(anchors)
        annotation = centers.copy()
        for name, offset in (labels or {}).items():
            if name in names:
                # Keep adjacent labels readable without moving either section.
                i = names.index(name)
                annotation[i] += offset
                plot.add_lines(np.vstack((centers[i], annotation[i])), color=INK, width=1)
        plot.add_point_labels(annotation, names, text_color=INK, font_size=12, shape_color=BG,
                              shape_opacity=.82, margin=4, show_points=False, always_visible=True)
    focus = np.vstack(bounds) if brain is None else np.asarray(brain.points)
    if camera_points is not None:
        focus = camera_points
    camera = fit_camera(plot, focus, eye, margin=1.18 if brain is None else 1.09)
    span = 2 * plot.camera.parallel_scale
    image = render_pixels(plot)
    return (image, span, camera) if return_camera else (image, span)
