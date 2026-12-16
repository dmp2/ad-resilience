"""Reproducible visualization of SEA-AD spatial omics and QNP products.

``scene``        what is drawn, in which coordinate frame, and how it got there
                 (loaders over existing derivatives; no new statistics).
``style``        Matplotlib conventions shared by every static figure.
``neuroglancer`` an adapter that turns scene layers into Neuroglancer assets using
                 wsi_pipeline's writers/server plus neuroglancer's annotation writer.
``figures_*``    the three figure families (scale space, feature maps, correspondence),
                 mapping QC (``figures_mapping``) and multiscale anatomical QC of saved QNP
                 mappings in an atlas (``figures_anatomy``) or a donor MRI (``figures_native``).
``anatomy3d``    surfaces, cameras, projection, textured sections and cutaways shared by every reference.
``panels``       2-D panels: particles, scale bars, linked windows, native RGB/HALO, measurements.
``qnp_cases``    loads saved QNP placements and donor-native runs as renderable cases.
``cli``          ``python -m visualization.cli`` entry point (``anatomy --figure ...`` for QNP QC).

Run from the project root with
``PYTHONPATH=src:src/seaad:src/preprocess:src/config_setup:src/scripts`` in the
``wsi-pipeline`` conda env (it has neuroglancer, wsi_pipeline, h5py and tifffile); the
anatomical QC figures run in ``ad-resilience-xiv`` (pyvista, torch, ANTsPyX for donor MRI).
"""
